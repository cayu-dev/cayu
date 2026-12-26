"""Content identities shared by eval execution and publication."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from hashlib import file_digest, sha256
from pathlib import Path

from cayu._validation import canonical_durable_json_bytes
from cayu.evals.models import EvalTrialResult


def eval_trial_result_revision(result: EvalTrialResult) -> str:
    """Return the exact durable identity of one lossless trial result."""

    if type(result) is not EvalTrialResult:
        raise TypeError("result must be an exact EvalTrialResult.")
    document = result.model_dump(mode="json", round_trip=True, warnings="none")
    return sha256(canonical_durable_json_bytes(document, "eval trial result")).hexdigest()


def source_files_revision(root: str | Path, include: Iterable[str | Path]) -> str:
    """Return one ``sha256:`` revision of chosen files and directories under ``root``.

    Pass it where an eval states the revision of its code, such as a workflow target's
    ``implementation_revision``. Include every source that changes what is evaluated:
    the Agent's own packages and lockfile as well as the eval file.

    Each path in ``include`` is relative to ``root``, or absolute and inside it. A
    directory stands for every file below it, of any type, since prompts and other data
    change behavior too. ``__pycache__``, compiled ``.pyc`` and ``.pyo`` files, and
    hidden entries (a name that starts with a dot) are left out of a directory. A file
    named in ``include`` always counts.

    The revision covers each file's bytes and its path relative to ``root``, not its
    permissions or times, so equal sources give the same revision in any checkout. The
    order of ``include``, and a file named more than once, make no difference.

    Each path is followed as the system follows it, so the file that counts is the file
    the path names. Below ``root``, names must match the directory entry exactly, also on
    a file system that ignores case. The sources must not change during the call.

    A missing path raises ``FileNotFoundError``, and a path that goes through a file
    ``NotADirectoryError``. These raise ``ValueError``: a path outside ``root``; a
    symbolic link below ``root``, whose target could be outside it, also before a ``..``;
    anything else that is not a file or directory; a directory with no file to count,
    which version control would not reproduce; and an empty ``include``. ``root`` itself
    may be reached through a symbolic link.
    """

    if isinstance(include, str | bytes | os.PathLike):
        raise TypeError("include must be an iterable of paths, not one path.")
    if not os.path.isdir(root):
        raise NotADirectoryError(f"Source root is not a directory: {root}")
    base = Path(os.path.realpath(root))
    files: dict[bytes, Path] = {}
    for item in include:
        named = _path_below(base, item)
        found = False
        for path in _source_files(named):
            files[path.relative_to(base).as_posix().encode("utf-8")] = path
            found = True
        if not found:
            raise ValueError(f"Source directory has no files to include: {named}")
    if not files:
        raise ValueError("include must name at least one file or directory.")
    digest = sha256(b"cayu.source-files.v1\0")
    for name, path in sorted(files.items()):
        # A length before the name and a fixed-size digest after it keep the boundary
        # between names and contents unambiguous.
        digest.update(len(name).to_bytes(8, "big") + name)
        with path.open("rb") as handle:
            digest.update(file_digest(handle, "sha256").digest())
    return f"sha256:{digest.hexdigest()}"


def _path_below(base: Path, item: str | Path) -> Path:
    """Follow one included path as written to a link-free path spelled below ``base``."""

    text = os.fspath(item)
    if not text:
        raise FileNotFoundError("Source path is empty.")
    drive, tail = os.path.splitdrive(text)
    current = Path(drive + os.sep) if os.path.isabs(text) else base
    # Path would drop "." and a trailing separator, which name only directories.
    for part in tail.replace(os.altsep or os.sep, os.sep).split(os.sep):
        if not current.is_dir():
            raise NotADirectoryError(f"Source path goes through a file: {item}")
        if part in ("", "."):
            continue
        if part == "..":
            # ``current`` has no links, so its parent is the directory the system finds.
            current = current.parent
        elif current.is_relative_to(base):
            if part not in os.listdir(current):
                raise FileNotFoundError(f"Source path does not exist: {current / part}")
            current /= part
            _refuse_link(current)
        else:
            # Outside the root a link is followed: it may lead to the root.
            current = Path(os.path.realpath(current / part, strict=True))
            if current.samefile(base):
                current = base
    if not current.is_relative_to(base):
        raise ValueError(f"Source path is outside the root {base}: {item}")
    return current


def _source_files(path: Path) -> Iterator[Path]:
    if not path.is_dir():
        yield _regular_file(path)
        return
    for folder, directories, names in os.walk(path, onerror=_raise):
        directories[:] = [name for name in directories if not _left_out(name)]
        for name in directories:
            _refuse_link(Path(folder, name))
        for name in names:
            if not _left_out(name):
                yield _regular_file(Path(folder, name))


def _left_out(name: str) -> bool:
    return name.startswith(".") or name == "__pycache__" or name.endswith((".pyc", ".pyo"))


def _regular_file(path: Path) -> Path:
    _refuse_link(path)
    if not path.is_file():
        raise ValueError(f"Source path is not a regular file: {path}")
    return path


def _refuse_link(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Source path is a symbolic link: {path}")


def _raise(error: OSError) -> None:
    raise error


__all__ = ["eval_trial_result_revision", "source_files_revision"]
