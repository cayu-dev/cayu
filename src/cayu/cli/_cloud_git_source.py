"""Where a local deployment source came from in git, for `cayu cloud deploy`.

`read_git_source` reads, from the checkout alone and without fetching anything, the commit
checked out, the branch, the URL of the remote that branch pushes to, and whether the bundle
differs from that commit (`dirty`). It runs right after the bundle is built and compares the
bundle's own files, as Git would hash them, with the commit's tree, so it describes exactly what
is uploaded: a file the bundle holds that the commit doesn't (an untracked file, or a manifest
the deploy adds although Git ignores it) or holds with other content, and a file the commit has
under the project that the bundle would hold but doesn't (deleted), make it dirty. What the
bundle never holds (an untracked nested repository, a submodule's files, the paths every upload
leaves out) doesn't. The deploy sends it with the upload, and Cayu Cloud records it with the
Release as the client's statement: Cloud never checks it against the uploaded files.

A remote URL never carries a credential out of this machine. `public_remote_url` keeps only
the scheme, host, port and path of an `https`, `http`, `ssh` or `git` URL, and turns an
scp-like `user@host:path` into `ssh://host/path`; it drops any user name, password, query and
fragment, and gives no URL at all for a local path, another transport, or a URL it can't read
with certainty.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from cayu.cli._cloud_project import (
    UploadedFile,
    source_command_environment,
    source_path_uploaded,
)

# Cayu Cloud's bounds on a Release's git statement; keep them identical to Cloud.
MAX_BRANCH_LENGTH = 255
MAX_REMOTE_URL_LENGTH = 1024
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
# The transports a Release records, by the scheme Git accepts for each.
_SCHEMES = {
    "git": "git",
    "git+ssh": "ssh",
    "http": "http",
    "https": "https",
    "ssh": "ssh",
    "ssh+git": "ssh",
}
# `[user@]host:path`, Git's scp-like form: a host of a hostname's characters (or a bracketed
# IPv6 address) and a path that isn't `//...`. A user name is dropped; an `@` anywhere else
# could be part of a credential, so such a remote is left out.
_SCP_LIKE = re.compile(
    r"(?:[^@/:\s]+@)?(?P<host>[A-Za-z0-9][A-Za-z0-9._-]*|\[[0-9A-Fa-f:.]+\]):(?P<path>[^@]+)"
)
_GIT_TIMEOUT_SECONDS = 30
# A tree entry's mode for a symbolic link; a submodule's entry is a commit, not a blob.
_SYMLINK_MODE = b"120000"


def read_git_source(root: Path, uploaded: Mapping[str, UploadedFile]) -> dict[str, object] | None:
    """The git statement for the bundle of ``root`` whose files are ``uploaded`` (by path
    relative to ``root``), or None when ``root`` isn't in a git checkout with a commit, Git
    can't be run, or what it read can't be stated exactly. A fixed number of Git calls,
    however many files the project has."""

    if _git(root, "rev-parse", "--is-inside-work-tree") != "true":
        return None
    commit = _git(root, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    if commit is None or _COMMIT.fullmatch(commit) is None:
        return None
    object_format = _git(root, "rev-parse", "--show-object-format") or (
        "sha1" if len(commit) == 40 else "sha256"
    )
    # The commit's tree under `root`, paths relative to it; NUL-separated, so any name is safe.
    tree = _git_bytes(root, "ls-tree", "-r", "-z", commit)
    if object_format not in {"sha1", "sha256"} or tree is None:
        return None
    reference = _git(root, "symbolic-ref", "--quiet", "HEAD")
    branch = (
        reference.removeprefix("refs/heads/")
        if reference is not None and reference.startswith("refs/heads/")
        else None
    )
    if branch is not None and not _plain_text(branch, MAX_BRANCH_LENGTH):
        # A name Cloud can't record would read as a detached checkout: state nothing.
        return None
    return {
        "commit_sha": commit,
        "branch": branch,
        "remote_url": _push_remote_url(root, branch),
        "dirty": _bundle_differs(tree, uploaded, object_format),
    }


def _bundle_differs(tree: bytes, uploaded: Mapping[str, UploadedFile], object_format: str) -> bool:
    """Whether the bundle's files differ from the commit's tree (`git ls-tree -r -z`): a file
    of either is missing from the other, or holds other content or is another kind of file.
    The tree's submodules, and paths no upload holds, don't count."""

    committed: dict[str, tuple[bool, str]] = {}
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        header, _, name = entry.partition(b"\t")
        mode, kind, blob = [*header.split(b" "), b"", b""][:3]
        if kind == b"blob":
            committed[os.fsdecode(name)] = (mode == _SYMLINK_MODE, blob.decode())
    for path, file in uploaded.items():
        if committed.get(path) != (file.symlink, file.blob_ids[object_format]):
            return True
    return any(path not in uploaded and source_path_uploaded(Path(path)) for path in committed)


def public_remote_url(url: str) -> str | None:
    """``url`` without anything that could be a credential, or None (see the module's
    docstring)."""

    if not _plain_text(url, MAX_REMOTE_URL_LENGTH * 2):
        return None
    if "://" not in url:
        match = _SCP_LIKE.fullmatch(url)
        if match is None or len(match["host"]) == 1:
            # A local path, or `C:...` on Windows.
            return None
        path = match["path"].lstrip("/")
        return _bounded(f"ssh://{match['host']}/{path}") if path else None
    try:
        parsed = urlsplit(url)
        scheme = _SCHEMES.get(parsed.scheme.lower())
        host = parsed.netloc.rpartition("@")[2]
        # Read back without the user name: a port that isn't a number refuses the URL.
        bare = urlsplit(f"https://{host}")
        if bare.port is not None and bare.port <= 0:
            return None
    except ValueError:
        return None
    if scheme is None or not host or not bare.hostname or "@" in parsed.path:
        return None
    if parsed.path in {"", "/"}:
        return None
    return _bounded(f"{scheme}://{host}{parsed.path}")


def _push_remote_url(root: Path, branch: str | None) -> str | None:
    """The URL the checked-out branch pushes to, as `git push` picks its remote: the branch's
    `pushRemote`, then `remote.pushDefault`, then the branch's `remote`, then `origin`."""

    settings = _git_config(root)
    names = (
        *(() if branch is None else (f"branch.{branch}.pushremote",)),
        "remote.pushdefault",
        *(() if branch is None else (f"branch.{branch}.remote",)),
    )
    remote = next((settings[name] for name in names if settings.get(name)), "origin")
    if remote == ".":
        # The branch tracks another branch of this same repository.
        return None
    url = _git(root, "remote", "get-url", "--push", remote)
    return None if url is None else public_remote_url(url)


def _git_config(root: Path) -> dict[str, str]:
    """The remote settings `_push_remote_url` reads, by lowercase key (a branch keeps its
    case), the last value of each."""

    output = _git_output(
        root,
        "config",
        "-z",
        "--get-regexp",
        r"^(branch\..*\.(pushremote|remote)|remote\.pushdefault)$",
    )
    settings: dict[str, str] = {}
    for entry in (output or "").split("\0"):
        key, _, value = entry.partition("\n")
        if key:
            section, _, rest = key.partition(".")
            subsection, _, name = rest.rpartition(".")
            settings[
                ".".join(part for part in (section.lower(), subsection, name.lower()) if part)
            ] = value
    return settings


def _plain_text(value: str, limit: int) -> bool:
    return (
        0 < len(value) <= limit
        and value.isprintable()
        and not any(character.isspace() for character in value)
    )


def _bounded(url: str) -> str | None:
    return url if _plain_text(url, MAX_REMOTE_URL_LENGTH) else None


def _git(root: Path, *arguments: str) -> str | None:
    output = _git_output(root, *arguments)
    return None if output is None else output.strip("\n")


def _git_output(root: Path, *arguments: str) -> str | None:
    output = _git_bytes(root, *arguments)
    if output is None:
        return None
    try:
        return output.decode()
    except UnicodeDecodeError:
        return None


def _git_bytes(root: Path, *arguments: str) -> bytes | None:
    """Git's standard output, or None when it fails, times out or isn't installed."""

    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            env=source_command_environment(),
            stdin=subprocess.DEVNULL,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return completed.stdout
