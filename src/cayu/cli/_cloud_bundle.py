"""`cayu cloud bundle [SOURCE] --output FILE [--revision COMMIT]`: the deploy's source bundle.

Writes the bundle `cayu cloud deploy SOURCE` would upload to a file and reports its SHA-256,
after the same checks, with no login and no network. The packing is the deploy's own
(`resolve_project`), so the two can't differ.

With ``--revision``, the project's files at that commit are read from Git's objects into a
temporary directory, which is then packed as the working tree would be. That neither reads nor
changes the working tree and the index. Files hold exactly what Git stores: no checkout or export
filter runs, so a Git LFS file is its pointer. As in a deploy, a submodule's files are left out.
Both are named in the result's ``warnings``. Whoever wrote the commit chose its paths and links,
so they are checked before anything is written, and nothing is written through a link.

A deploy check that imports the project always runs on the checkout, as a deploy's does. It counts
for a commit only when the checkout would give the same bundle, so with ``--revision`` anything
else is refused before the check runs any code. A check that only reads files reads the commit's.
Nothing else of the checkout has a say in what ``--revision`` packs.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import posixpath
import re
import subprocess
import tarfile
import tempfile
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_data import _publish_new
from cayu.cli._cloud_project import (
    ResolvedCloudProject,
    resolve_project,
    source_command_environment,
    source_path_uploaded,
)
from cayu.cli._cloud_release_sbom import _exists, _refuse_existing, _unwritable
from cayu.cli._git_location import GIT_LOCATION_VARIABLES
from cayu.cli._guarded_tree_publication import _is_unsafe_windows_component

_TEMPORARY_PREFIX = ".cayu-bundle-"
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_WINDOWS = os.name == "nt"
# How a Git LFS pointer file starts, and the size its specification keeps it under.
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\n"
_LFS_POINTER_BYTES = 1024
# Reading a commit never fetches what a partial clone lacks, and ignores replacement objects,
# which would give one commit different files on different machines.
_GIT_ENVIRONMENT = {
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_NO_REPLACE_OBJECTS": "1",
}


@dataclass(frozen=True)
class _CommittedFile:
    path: str
    mode: int
    blob: str

    @property
    def symlink(self) -> bool:
        return self.mode == 0o120000

    @property
    def executable(self) -> bool:
        return bool(self.mode & 0o111)


@dataclass(frozen=True)
class _PackedSource:
    project: ResolvedCloudProject
    # The commit packed; None: the working tree.
    commit: str | None = None
    warnings: tuple[str, ...] = ()


def add_bundle_parser(commands: argparse._SubParsersAction[Any]) -> None:
    bundle = commands.add_parser(
        "bundle",
        help="Write the source bundle a deploy would upload to a file.",
        description=(
            "Write exactly the source bundle `cayu cloud deploy` would upload to a new file "
            "and print its SHA-256, after the checks the deploy makes before uploading. It "
            "needs no login and contacts nothing."
        ),
    )
    bundle.add_argument(
        "source", nargs="?", default=".", help="The project's local directory (default .)."
    )
    bundle.add_argument(
        "--output",
        type=Path,
        required=True,
        metavar="FILE",
        help="The .tar.gz to write, which must not exist yet.",
    )
    bundle.set_defaults(_cloud_output_is_new=True)
    bundle.add_argument(
        "--revision",
        metavar="COMMIT",
        help=(
            "Pack what Git holds at this commit (or tag or branch) instead of the working tree. "
            "A deploy check that imports the project still runs on the working tree, which must "
            "then hold the same files unless --skip-deploy-check is given."
        ),
    )
    bundle.add_argument(
        "--manifest",
        "--manifest-path",
        dest="manifest",
        type=Path,
        help="The cayu-cloud.toml to check, relative to the source (default cayu-cloud.toml).",
    )
    bundle.add_argument(
        "--skip-deploy-check",
        action="store_true",
        help="Write the bundle without the local deploy check, so no project code runs.",
    )


def bundle_command(
    arguments: argparse.Namespace,
    *,
    deploy_check: Callable[[ResolvedCloudProject], dict[str, Any] | None],
) -> dict[str, Any]:
    """Pack, check (``deploy_check``, the deploy's own) and write the bundle."""

    named = Path(os.path.expanduser(arguments.source))
    if not named.is_dir():
        raise CloudApiError("source_invalid", f"Not a project directory: {named}")
    root = named.resolve()
    output = Path.cwd() / os.path.expanduser(arguments.output)
    if ".." in output.parts:
        # As the system reads it: `link/..` is above where the link leads.
        output = Path(os.path.realpath(output.parent)) / output.name
    _refuse_existing(output)
    with _without_git_location():
        if arguments.revision is None:
            source = _PackedSource(
                resolve_project(str(root), manifest_path=arguments.manifest, revision=None)
            )
            check = deploy_check(source.project)
        else:
            source, check = _checked_commit(arguments, named, root, deploy_check=deploy_check)
        project = source.project
        assert project.bundle is not None and project.root is not None
        warnings = [*source.warnings, *_next_deploy_warning(root, output)]
    answer = {
        "operation": "bundle",
        "result": {
            "application": project.manifest.application,
            "version": project.manifest.version,
            "manifest": project.manifest_path.relative_to(project.root).as_posix(),
            "output": str(output),
            "content_digest": project.content_digest,
            "size_bytes": len(project.bundle),
            **({} if source.commit is None else {"commit": source.commit}),
            **({} if check is None else {"deploy_check": check}),
            **({"warnings": warnings} if warnings else {}),
        },
    }
    # Last: once the file has its name, nothing here can fail and lose its digest.
    _write_new(output, project.bundle)
    return answer


def _checked_commit(
    arguments: argparse.Namespace,
    named: Path,
    root: Path,
    *,
    deploy_check: Callable[[ResolvedCloudProject], dict[str, Any] | None],
) -> tuple[_PackedSource, dict[str, Any] | None]:
    """The commit's bundle and its deploy check. ``root`` is the folder ``named`` leads to."""

    # Imported here, as `cloud.py` does: it loads what only the check needs.
    from cayu.cli._cloud_deploy_check import deploy_check_imports_project

    with contextlib.ExitStack() as stack:
        try:
            scratch = stack.enter_context(_scratch_directory())
            # Where the search for a project's settings above the snapshot ends: the folders the
            # temporary directory is in may be the checkout's own.
            (scratch / "pyproject.toml").write_text('[tool.cayu]\nfactory = "none:none"\n')
            snapshot = scratch / "source"
            snapshot.mkdir()
        except OSError as exc:
            raise CloudApiError(
                "source_unavailable",
                f"--revision needs a temporary directory: {exc.strerror or type(exc).__name__}.",
            ) from exc
        source = _packed_commit(
            named, root, snapshot, manifest=arguments.manifest, revision=arguments.revision
        )
        project, commit = source.project, source.commit
        assert commit is not None and project.root is not None
        web = project.manifest.web
        if arguments.skip_deploy_check or not deploy_check_imports_project(
            project.root,
            serves_web=web is not None,
            web_command=None if web is None else web.command,
        ):
            return source, deploy_check(project)
    # The snapshot is gone: it may have been inside the checkout, which is packed now.
    check = deploy_check(_same_checkout(root, project, commit=commit))
    # An edit during the check may be what it ran. A new file may be the check's own.
    _same_checkout(root, project, commit=commit, checked=True)
    return source, check


@contextlib.contextmanager
def _scratch_directory(parent: Path | None = None) -> Iterator[Path]:
    """A temporary directory that Git ignores with all it holds. It may be inside a project
    (``TMPDIR``, or the output's folder), where another run could pack it, or a later one what
    a killed run left."""

    with tempfile.TemporaryDirectory(
        prefix=_TEMPORARY_PREFIX, dir=parent, ignore_cleanup_errors=True
    ) as name:
        scratch = Path(name).resolve()
        (scratch / ".gitignore").write_text("*\n")
        yield scratch


@contextlib.contextmanager
def _without_git_location() -> Iterator[None]:
    """Without the variables that would point Git, here or in the shared packing code, at another
    repository than the one that holds the source folder."""

    kept = {name: os.environ.pop(name) for name in GIT_LOCATION_VARIABLES if name in os.environ}
    try:
        yield
    finally:
        os.environ.update(kept)


def _same_checkout(
    root: Path, committed: ResolvedCloudProject, *, commit: str, checked: bool = False
) -> ResolvedCloudProject:
    """The checkout, packed as a deploy packs it, if that gives the commit's bundle; refuse
    otherwise. ``checked``: the deploy check ran, so files only the checkout has don't matter."""

    assert committed.bundle is not None and committed.root is not None
    manifest = committed.manifest_path.relative_to(committed.root)
    try:
        project = resolve_project(str(root), manifest_path=manifest, revision=None)
    except CloudApiError as exc:
        raise _checkout_differs(commit, f"it can't be packed ({exc})") from exc
    assert project.bundle is not None
    if project.bundle == committed.bundle:
        return project
    ours, theirs = _bundled(project.bundle), _bundled(committed.bundle)
    differing = {
        "changed": [name for name in theirs if name in ours and ours[name] != theirs[name]],
        "missing": [name for name in theirs if name not in ours],
        "extra": [] if checked else [name for name in ours if name not in theirs],
    }
    if checked and not any(differing.values()):
        return project
    raise _checkout_differs(
        commit,
        "; ".join(
            f"{kind}: {', '.join(names[:5])}"
            + (f" and {len(names) - 5} more" if len(names) > 5 else "")
            for kind, names in differing.items()
            if names
        ),
    )


def _bundled(bundle: bytes) -> dict[str, tuple[object, ...]]:
    files: dict[str, tuple[object, ...]] = {}
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
        for member in archive:
            stream = archive.extractfile(member) if member.isreg() else None
            content = member.linkname if stream is None else stream.read()
            files[member.name.removeprefix("source/")] = (member.type, member.mode, content)
    return files


def _checkout_differs(commit: str, difference: str) -> CloudApiError:
    return CloudApiError(
        "deploy_check_not_on_commit",
        f"The deploy check runs on the checkout, which doesn't hold the files of commit {commit}: "
        f"{difference}. Nothing was written. Check the commit out (`git worktree add <dir> "
        f"{commit}`, then `uv sync` there) and bundle that folder, or pass --skip-deploy-check "
        "to write the bundle unchecked.",
    )


def _packed_commit(
    named: Path, root: Path, snapshot: Path, *, manifest: Path | None, revision: str
) -> _PackedSource:
    """The bundle of ``root`` at ``revision``, whose files are written to ``snapshot``."""

    commit = _resolved_commit(root, revision)
    repository = _repository(root)
    _walk(Path.cwd() / named, repository)
    committed, submodules = _committed_files(root, commit)
    selected = _manifest_in_commit(root, manifest, repository=repository, committed=committed)
    # What a deploy leaves out (a committed .env, say) isn't written here either.
    packed = [
        file for file in committed if file.path == selected or source_path_uploaded(Path(file.path))
    ]
    pointers = _write_snapshot(root, snapshot, packed, commit=commit)
    # A link on the way is followed as the commit has it, and `resolve_project` keeps it inside.
    if not (snapshot / selected).is_file():
        raise CloudApiError(
            "manifest_unavailable", f"Commit {commit} has no {selected} in the project directory."
        )
    project = resolve_project(
        str(snapshot),
        manifest_path=Path(selected),
        revision=None,
        files=tuple(Path(file.path) for file in packed),
    )
    warnings = []
    if submodules:
        warnings.append(
            "The bundle leaves out the files of these submodules, as a deploy does: "
            + ", ".join(submodules)
        )
    if pointers:
        warnings.append(
            "The commit holds Git LFS pointers, not the files' content, and so does the "
            "bundle, for: " + ", ".join(pointers)
        )
    return _PackedSource(project, commit=commit, warnings=tuple(warnings))


def _run_git(root: Path, *arguments: str, stdin: bytes = b"") -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=False,
            capture_output=True,
            env={**source_command_environment(), **_GIT_ENVIRONMENT},
            input=stdin,
        )
    except OSError as exc:
        raise CloudApiError(
            "source_git_failed", "--revision needs Git, which could not be run."
        ) from exc


def _git(root: Path, *arguments: str, stdin: bytes = b"") -> bytes | None:
    """Git's standard output, or None when it refuses."""

    completed = _run_git(root, *arguments, stdin=stdin)
    return completed.stdout if completed.returncode == 0 else None


def _resolved_commit(root: Path, revision: str) -> str:
    if _git(root, "rev-parse", "--git-dir") is None:
        raise CloudApiError(
            "source_invalid", f"--revision needs a Git repository Git can read at {root}."
        )
    # A name starting with "-" would be read as an option; Git allows no such ref.
    found = (
        None
        if not revision or revision.startswith("-") or "\0" in revision
        else _git(root, "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}")
    )
    commit = "" if found is None else found.decode(errors="replace").strip()
    if _COMMIT.fullmatch(commit) is None:
        raise CloudApiError(
            "source_revision_invalid",
            f"This repository holds no commit {revision!r}. Nothing is fetched here: fetch it "
            "with Git first if it exists elsewhere.",
        )
    return commit


def _committed_files(root: Path, commit: str) -> tuple[list[_CommittedFile], list[str]]:
    """The files of ``commit`` under ``root``, by path relative to it, and its submodules."""

    listing = _git(root, "ls-tree", "-r", "-z", commit)
    if listing is None:
        raise CloudApiError("source_git_failed", f"Git could not list the files of {commit}.")
    files: list[_CommittedFile] = []
    submodules: list[str] = []
    for record in listing.split(b"\0"):
        if not record:
            continue
        header, _, name = record.partition(b"\t")
        mode, kind, blob = header.decode().split()
        path = os.fsdecode(name)
        if kind == "commit":
            submodules.append(path)
            continue
        files.append(_CommittedFile(path=path, mode=int(mode, 8), blob=blob))
    _refuse_unsafe_paths([*(file.path for file in files), *submodules], commit)
    return files, submodules


def _refuse_unsafe_paths(paths: list[str], commit: str) -> None:
    """Refuse a tree Git wouldn't check out. A tree can be written by hand with any name, one
    twice, or a link that is also a folder, and would then write outside the snapshot or give
    it a Git configuration, which can run programs."""

    seen: set[str] = set()
    for path in paths:
        if path in seen or any(_is_unsafe_component(part) for part in path.split("/")):
            raise _unsafe(commit, path)
        seen.add(path)
    for path in paths:
        folder = path.rpartition("/")[0]
        while folder:
            if folder in seen:
                raise _unsafe(commit, path)
            folder = folder.rpartition("/")[0]


def _is_unsafe_component(part: str) -> bool:
    if part in {"", ".", ".."}:
        return True
    # `.git` as macOS and Windows would read it too: without invisible characters, whatever its
    # case, before a stream name and trailing dots and spaces, or by its short name.
    visible = "".join(item for item in part if unicodedata.category(item) != "Cf")
    if visible.partition(":")[0].rstrip(" .").casefold() in {".git", "git~1"}:
        return True
    return _WINDOWS and ("\\" in part or _is_unsafe_windows_component(part))


def _unsafe(commit: str, path: str) -> CloudApiError:
    return CloudApiError("source_invalid", f"Commit {commit} holds an unsafe path: {path!r}")


def _repository(root: Path) -> Path:
    """The top folder of the working tree ``root`` is in."""

    found = _git(root, "rev-parse", "--show-toplevel")
    if found is None:
        # A bare repository: it has no working tree, so no links of one either.
        return root
    repository = Path(os.fsdecode(found.removesuffix(b"\n"))).resolve()
    if not _within(root, repository):
        raise CloudApiError(
            "source_invalid",
            f"The Git repository at {root} keeps its working tree elsewhere, at {repository}. "
            "With --revision, name the project's folder there.",
        )
    return repository


def _within(path: Path, folder: Path) -> bool:
    return any(_same(parent, folder) for parent in (path, *path.parents))


def _same(path: Path, other: Path) -> bool:
    # Not by name: a file system may ignore case.
    try:
        return path.samefile(other)
    except OSError:
        return False


def _walk(path: Path, repository: Path, *, project: Path | None = None) -> str | None:
    """Follow the absolute ``path`` one name at a time, as the system does, and refuse a link
    inside ``repository``: it leads where the checkout has it, not where the commit does. A
    link anywhere else is followed.

    With ``project``, stop at that folder and return the rest of the path, which is for the
    commit to answer; None when the path doesn't lead into it."""

    current = Path(path.anchor)
    # The names still to follow, last first. A link, as a Path, comes after its target's names.
    rest: list[str | Path] = [*reversed(path.parts[1:])]
    following: set[Path] = set()
    while True:
        if project is not None and _same(current, project):
            below = [name for name in reversed(rest) if isinstance(name, str)]
            if below[:1] != [".."]:
                return "/".join(below)
        if not rest:
            return None
        name = rest.pop()
        if isinstance(name, Path):
            following.remove(name)
            continue
        if name == "..":
            current = current.parent
            continue
        found = current / name
        if not os.path.islink(found):
            current = found
            continue
        category = "source_invalid" if project is None else "manifest_invalid"
        if _within(current, repository):
            raise CloudApiError(
                category,
                f"{found} is a link in the repository, which the commit may point elsewhere. "
                f"With --revision, name what it leads to instead: {os.path.realpath(found)}",
            )
        if found in following:
            raise CloudApiError(category, f"{found} is a link that leads back to itself.")
        following.add(found)
        target = Path(os.readlink(found))
        rest.append(found)
        if target.is_absolute():
            current = Path(target.anchor)
            rest.extend(reversed(target.parts[1:]))
        else:
            rest.extend(reversed(target.parts))


def _manifest_in_commit(
    root: Path, manifest: Path | None, *, repository: Path, committed: list[_CommittedFile]
) -> str:
    selected = _walk(root / (manifest or "cayu-cloud.toml"), repository, project=root)
    if selected is not None:
        # `..` takes back the name before it, unless that is a link in the commit.
        names = selected.split("/")
        route = {posixpath.normpath("/".join(names[:end])) for end in range(1, len(names))}
        if route.isdisjoint(file.path for file in committed if file.symlink):
            selected = posixpath.normpath(selected)
    if selected is None or selected.split("/")[0] == "..":
        raise CloudApiError(
            "manifest_invalid", "Local manifest must be inside the project directory."
        )
    return selected


def _write_snapshot(
    root: Path, snapshot: Path, files: list[_CommittedFile], *, commit: str
) -> list[str]:
    """Write ``files`` as Git stores them, and return those that are Git LFS pointers."""

    names = "".join(f"{file.blob}\n" for file in files).encode()
    output = _git(root, "cat-file", "--batch", stdin=names) or b""
    contents: list[bytes] = []
    offset = 0
    for file in files:
        end = output.find(b"\n", offset)
        header = output[offset:end] if end >= 0 else b""
        found, _, described = header.decode(errors="replace").partition(" ")
        kind, _, size = described.partition(" ")
        if found != file.blob or kind != "blob":
            raise CloudApiError(
                "source_unavailable",
                f"This repository doesn't hold the content of {file.path} at that commit. "
                "Nothing is fetched here: a partial clone has to fetch it with Git first.",
            )
        start = end + 1
        offset = start + int(size) + 1
        contents.append(output[start : offset - 1])
    for file in files:
        if not Path(os.path.abspath(snapshot / file.path)).is_relative_to(snapshot):
            raise _unsafe(commit, file.path)
    # Every folder first and every link last, so nothing is ever written through a link.
    for file, content in [
        *((file, None) for file in files),
        *sorted(zip(files, contents, strict=True), key=lambda item: item[0].symlink),
    ]:
        path = snapshot / file.path
        try:
            if content is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                continue
            if file.symlink:
                os.symlink(os.fsdecode(content), path)
                continue
            # "x": two names one file system can't tell apart must not become one file.
            with path.open("xb") as stream:
                stream.write(content)
            path.chmod(0o755 if file.executable else 0o644)
        except (OSError, ValueError) as exc:
            # A ValueError is a link target no path can hold.
            raise CloudApiError(
                "source_unavailable",
                f"Could not write the commit's {file.path} to a temporary directory: "
                f"{getattr(exc, 'strerror', None) or type(exc).__name__}.",
            ) from exc
    return [
        file.path
        for file, content in zip(files, contents, strict=True)
        if not file.symlink
        and len(content) < _LFS_POINTER_BYTES
        and content.startswith(_LFS_POINTER)
    ]


def _write_new(output: Path, bundle: bytes) -> None:
    """Put the finished bundle at ``output`` in one step, only if the name is still free."""

    try:
        output.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise _unwritable(output, exc) from None
    try:
        with _scratch_directory(output.parent) as scratch:
            descriptor, temporary = tempfile.mkstemp(dir=scratch)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(bundle)
                stream.flush()
                os.fsync(stream.fileno())
            _publish_new(temporary, output)
    except FileExistsError:
        raise _exists(output) from None
    except OSError as exc:
        raise _unwritable(output, exc) from None


def _next_deploy_warning(root: Path, output: Path) -> list[str]:
    """A bundle never holds itself, since it is packed before it is written, but one written
    into the project where Git doesn't ignore it would be part of the next. Git is asked about
    that one path, and when it can't answer there is no warning."""

    try:
        written = (output.parent.resolve() / output.name).relative_to(root)
        if not source_path_uploaded(written):
            return []
        # "./": a name that starts with ":" isn't a pattern.
        ignored = _run_git(root, "check-ignore", "--quiet", "--", f"./{written}").returncode
    except (CloudApiError, OSError, ValueError):
        return []
    if ignored != 1:
        return []
    return [
        f"{output} is inside the project and Git doesn't ignore it, so the next deploy or bundle "
        "of the working tree would include it. Move it, or write to a folder a deploy leaves "
        "out, such as dist/."
    ]
