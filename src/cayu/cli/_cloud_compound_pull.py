"""`cayu cloud compound changes pull`: put a change a Compound mission kept on a git branch.

A kept change lives in Cayu Cloud until someone takes it into the Agent's source. This command
reads the change the way `changes show` does (`GET /v1/compound/missions/{id}/changes/{id}`)
and records it in the local repository as one commit on a new branch, whose parent is the
commit checked out (`HEAD`). It writes git objects and that one branch, and nothing else: the
working tree, the index, `HEAD` and the current branch stay as they are, uncommitted work
included, and nothing from the change is checked out. So the pull is as safe as `git fetch`:
the branch holds a change nobody has reviewed in this repository, to review before checking
it out, merging or pushing it, as with any branch you didn't write. It never pushes, deploys
or changes anything in Cloud.

What Cloud answers is a unified diff per file (Python's `difflib`), relative to the source of
the Release the mission was evaluated against, which is the project directory `cayu cloud
deploy` uploaded. It carries no file contents, hashes or modes, and has no diff for a file that
isn't UTF-8 text or whose diff is larger than Cloud shows. So:

- A file without a diff is refused by name: the CLI can't reproduce it faithfully.
- The change is applied to the files as committed at `HEAD` (read from the commit, never from
  disk). `difflib` writes no "no newline at end of file" marker and splits lines the way
  `str.splitlines` does, so `git apply` can't read these diffs reliably. The CLI applies them
  itself, strictly: every hunk at its exact line, every context and removed line exactly as
  the commit has it, no fuzz, and a hunk with fewer than three trailing context lines only at
  the very end of the file (`difflib` keeps three wherever the file has them). A deleted file
  must be exactly what the diff removes. Where a missing final newline makes a diff readable
  more than one way, each reading is tried and only a single result is used.
- Each file is checked both ways: one that already holds the change's result is "present",
  and one that fits the diff both before and after the change (the line it adds is already
  there, in a run of equal lines, say) is refused rather than guessed at.
- A changed file keeps its mode (an executable stays executable); an added file is a regular
  file (100644). The diff can't add a link or change a mode.

Cloud's diff is over files as checked out, and a commit stores them as git stores them. The
two are the same bytes unless the repository's attributes or settings convert the file, so a
path is refused when `HEAD`'s attributes (read from the commit through a temporary index, with
the repository's own attribute settings) give it a filter, `ident` or a working-tree encoding,
or when its line endings would be converted: checked out with CRLF, or with a carriage return
in the file before or after the change. Every other file is stored exactly as the change has
it (`git hash-object --no-filters`), so no filter program runs on the change's content and
checking the commit out gives back the change's bytes.

Git does the writing: blobs, a tree built in a temporary index, the commit with
`git commit-tree` under the local git identity (refused when none is configured; git never
guesses one here), and last the branch, with `git update-ref` in the form that only creates a
branch, so an existing one is never moved. Every git command runs with hooks, the file
system monitor and automatic maintenance turned off, and with no terminal, pager or editor
(`_GIT_SETTINGS`). A refused or failed pull leaves at most objects no ref points to, which
git's own maintenance removes.

Paths are untrusted: absolute ones, `..`, `.git` parts, control characters, two paths that
differ only in case, a path that is both a file and a directory of the change, and any path
through a link, a submodule or a file in `HEAD`'s tree are refused. Hook scripts, git
configuration files and `.gitattributes` are ordinary files of the commit: nothing in the
pull runs them, and the developer reviews them with the rest of the change.

A change is pulled while Cloud's review state is `pending` (kept, nobody decided yet),
`approving` or `approved`: the commit lands on a branch of its own, so pulling an undecided
change is a way to review it locally. A `rejected` change was turned down by a person and is
refused. A change whose result `HEAD` already has makes no commit and no branch.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._output import terminal_safe

#: The review states a change is pulled in; `rejected` is refused.
PULLABLE_STATES = frozenset({"pending", "approving", "approved"})
_STATUSES = frozenset({"added", "modified", "deleted"})
_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@\n")
# Every character `str.splitlines` breaks a line at, which `difflib` diffs are split by.
_LINE_BREAKS = frozenset("\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
_REGULAR_MODES = frozenset({"100644", "100755"})
# The context lines Cloud's diffs keep around each change (`difflib.unified_diff`'s default).
_CONTEXT = 3
_NEW_FILE_MODE = "100644"
_LISTED = 20
_GIT_TIMEOUT_SECONDS = 120
# The attributes that make git store a file differently from how it is checked out.
_CONVERTING_ATTRIBUTES = ("filter", "ident", "working-tree-encoding", "text", "eol", "crlf")
_TRUE = frozenset({"true", "yes", "on", "1"})
# Variables that would point git at another repository, index or object store than the
# checkout this command was given.
_GIT_LOCATION_VARIABLES = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_WORK_TREE",
)
# Settings every git command here runs with: no hook (`update-ref` would run
# reference-transaction, and anything writing an index post-index-change), no file system
# monitor program, and no automatic maintenance.
_GIT_SETTINGS = (
    f"core.hooksPath={os.devnull}",
    "core.fsmonitor=",
    "gc.auto=0",
    "maintenance.auto=false",
)
_GIT_ENVIRONMENT = {
    "GIT_EDITOR": ":",
    "GIT_LITERAL_PATHSPECS": "1",
    "GIT_PAGER": "cat",
    "GIT_SEQUENCE_EDITOR": ":",
    "GIT_TERMINAL_PROMPT": "0",
    "PAGER": "cat",
}
_UNSUPPORTED = (
    "This Cayu Cloud's answer for the change has no diff the CLI can apply; it may be older "
    "than `cayu cloud compound changes pull`."
)
_NOTE = (
    "The branch holds a change nobody has reviewed in this repository: review it before "
    "checking it out, merging or pushing it, as with any branch you didn't write."
)


class ChangePullError(CloudApiError):
    """A pull the CLI refused or couldn't finish; no branch was made.

    ``details`` are the error's other fields: the paths that conflict, the Release the change
    was evaluated against, the change's state.
    """

    def __init__(
        self, category: str, message: str, *, details: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        super().__init__(category, message, **kwargs)
        self.details = details or {}


@dataclass(frozen=True)
class _Checkout:
    toplevel: Path
    # The project directory relative to the repository's top level, "" at the top.
    prefix: str
    head: str
    # A temporary index holding `HEAD`'s tree, which attributes are read from and the new
    # tree is built in.
    index: Mapping[str, str]

    def repository_path(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path


@dataclass(frozen=True)
class _Hunk:
    old_start: int
    old_length: int
    new_start: int
    new_length: int
    lines: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class _Entry:
    mode: str
    kind: str
    sha: str


@dataclass(frozen=True)
class _Planned:
    path: str
    mode: str
    # The new content, None for a deleted file.
    content: bytes | None


def pull_change(
    client: CloudApiClient,
    *,
    mission_id: str,
    change_id: str,
    path: Path,
    branch: str | None,
) -> dict[str, Any]:
    """Record the kept change as a commit on a new branch of the repository at ``path``;
    answer what was done. Only git objects and that branch are written."""

    toplevel, prefix, head = _locate(path)
    with tempfile.TemporaryDirectory(prefix="cayu-change-pull-") as scratch:
        checkout = _Checkout(
            toplevel=toplevel,
            prefix=prefix,
            head=head,
            index={"GIT_INDEX_FILE": os.path.join(scratch, "index")},
        )
        _require_identity(checkout)
        branch_name = _new_branch(checkout, branch or f"compound/{change_id[:12]}")
        review = _review(client, mission_id, change_id)
        release_id = _release_id(review)
        files = _diff_files(review)
        _git(checkout, "read-tree", checkout.head, environment=checkout.index)
        plan, present = _plan(checkout, files, release_id)
        summary: dict[str, Any] = {
            "mission_id": mission_id,
            "change_id": change_id,
            "state": review["state"],
            "evaluated_against_release_id": release_id,
            "project_directory": checkout.prefix or ".",
            "base_commit": checkout.head,
            "files": [
                {"path": checkout.repository_path(item["path"]), "status": item["status"]}
                for item in files
            ],
        }
        if present:
            return {
                **summary,
                "outcome": "already_present",
                "branch": None,
                "commit": None,
                "message": "The commit checked out already has this change; nothing was made.",
            }
        message = _commit_message(review, mission_id, change_id, release_id)
        tree = _write_tree(checkout, plan)
        sha = _git(checkout, "commit-tree", tree, "-p", checkout.head, "-F", "-", input=message)
        _create_branch(checkout, branch_name, sha)
    remote = _push_remote(checkout)
    return {
        **summary,
        "outcome": "committed",
        "branch": branch_name,
        "commit": sha,
        "commit_message": message,
        "note": _NOTE,
        "next": [
            f"git log -p -1 {branch_name}",
            f"git merge {branch_name}",
            f"git push {remote or '<remote>'} {branch_name}",
        ],
    }


# The repository ------------------------------------------------------------------------------


def _locate(path: Path) -> tuple[Path, str, str]:
    """The repository's top level, the project directory under it, and `HEAD`'s commit."""

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise ChangePullError("not_a_git_checkout", f"Not a directory: {root}")
    inside = _git_at(root, "rev-parse", "--is-inside-work-tree", check=False)
    if inside != "true":
        raise ChangePullError(
            "not_a_git_checkout",
            f"{root} isn't in a git checkout; run this in the checkout of the project "
            "`cayu cloud deploy` uploads, or name it with --path.",
        )
    toplevel = Path(_git_at(root, "rev-parse", "--show-toplevel")).resolve()
    head = _git_at(root, "rev-parse", "--verify", "--quiet", "HEAD^{commit}", check=False)
    if not head:
        raise ChangePullError(
            "not_a_git_checkout",
            f"The checkout at {toplevel} has no commit yet; commit its source first.",
        )
    prefix = root.relative_to(toplevel).as_posix()
    return toplevel, "" if prefix == "." else prefix, head


def _require_identity(checkout: _Checkout) -> None:
    """Refuse to commit without a configured git identity, which git would otherwise guess."""

    missing = []
    for role in ("author", "committer"):
        for field in ("name", "email"):
            if os.environ.get(f"GIT_{role.upper()}_{field.upper()}"):
                continue
            if field == "email" and os.environ.get("EMAIL"):
                continue
            if _config(checkout, f"{role}.{field}") or _config(checkout, f"user.{field}"):
                continue
            missing.append(f"{role}.{field}")
    if missing:
        raise ChangePullError(
            "git_identity_missing",
            "Git has no identity to commit the change as: set `git config user.name` and "
            "`git config user.email`.",
            details={"missing": missing},
        )


def _new_branch(checkout: _Checkout, name: str) -> str:
    checked = _git(checkout, "check-ref-format", "--branch", name, check=False)
    if checked != name:
        raise ChangePullError("invalid_input", f"{name!r} isn't a valid branch name.")
    if _branch_exists(checkout, name):
        raise _branch_exists_error(name)
    return name


def _create_branch(checkout: _Checkout, name: str, sha: str) -> None:
    """Point a new branch at ``sha``; git refuses (and nothing moves) if it exists by now."""

    try:
        # An empty old value means the branch must not exist yet.
        _git(
            checkout,
            "update-ref",
            "-m",
            "cayu cloud compound changes pull",
            f"refs/heads/{name}",
            sha,
            "",
        )
    except ChangePullError:
        if _branch_exists(checkout, name):
            raise _branch_exists_error(name) from None
        raise


def _branch_exists(checkout: _Checkout, name: str) -> bool:
    return bool(
        _git(checkout, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}", check=False)
    )


def _branch_exists_error(name: str) -> ChangePullError:
    return ChangePullError(
        "branch_exists",
        f"The branch {name} already exists; name another with --branch, or delete it first.",
        details={"branch": name},
    )


def _push_remote(checkout: _Checkout) -> str | None:
    remotes = _git(checkout, "remote").split()
    if "origin" in remotes:
        return "origin"
    return remotes[0] if remotes else None


def _config(checkout: _Checkout, name: str) -> str:
    return _git(checkout, "config", "--get", name, check=False)


# Cloud's answer ------------------------------------------------------------------------------


def review_rule_note(controls: Mapping[str, Any]) -> str:
    """Explain a human review rule once, even when several candidates mention it."""
    warnings = controls.get("warnings")
    if isinstance(warnings, list) and any(
        isinstance(warning, Mapping)
        and (
            warning.get("before_opaque_reason") == "human_reviewer"
            or warning.get("after_opaque_reason") == "human_reviewer"
        )
        for warning in warnings
    ):
        return (
            " The review rule is part of the Agent's code. Compound cannot prove this change "
            "preserved it. Check the changed files for which actions require approval and who "
            "can approve them."
        )
    return ""


def _review(client: CloudApiClient, mission_id: str, change_id: str) -> Mapping[str, Any]:
    path = f"/v1/compound/missions/{quote(mission_id, safe='')}/changes/{quote(change_id, safe='')}"
    try:
        review = client.request("GET", path)
    except CloudApiError as exc:
        if _route_missing(exc):
            raise ChangePullError(
                "change_not_found",
                f"Cayu Cloud found no change {change_id} on mission {mission_id}: "
                "`cayu cloud compound changes list` shows the mission's changes and their full "
                "ids. A Cayu Cloud older than Compound missions answers this way too.",
                status_code=exc.status_code,
            ) from exc
        raise
    diff = review.get("diff")
    if (
        not isinstance(review.get("state"), str)
        or not isinstance(diff, Mapping)
        or "files" not in diff
    ):
        raise ChangePullError("change_pull_unsupported", _UNSUPPORTED)
    for field, wanted in (("mission_id", mission_id), ("change_id", change_id)):
        if review.get(field, wanted) != wanted:
            raise ChangePullError(
                "api_response_invalid", "Cayu Cloud answered with another mission's change."
            )
    state = review["state"]
    if state == "rejected":
        reason = (review.get("review") or {}).get("reason")
        raise ChangePullError(
            "change_not_pullable",
            f"Change {change_id} was rejected"
            + (f" ({_line(reason, 200)})" if isinstance(reason, str) and reason else "")
            + "; a change a person turned down isn't pulled.",
            details={"state": state},
        )
    if state not in PULLABLE_STATES:
        raise ChangePullError(
            "change_not_pullable",
            f"Cayu Cloud says change {change_id} is {_line(state, 40)!r}, which this CLI "
            "doesn't pull; it pulls a change that is pending, approving or approved.",
            details={"state": state},
        )
    controls = review.get("control_review")
    if isinstance(controls, Mapping) and controls.get("status") == "unverified":
        note = review_rule_note(controls)
        if review.get("stage_refusal") == "unverified_repository_change":
            raise ChangePullError(
                "unverified_repository_change",
                "Cloud cannot approve unverified review rules for a repository-built Agent. "
                "Reject this change and request verifiable rules." + note,
            )
        if state == "approving":
            raise ChangePullError(
                "change_not_pullable",
                "Check the ongoing approval in the portal. Wait for it to finish before pulling "
                "this change because the Agent's mandatory review rules could not be verified."
                + note,
                details={"state": state},
            )
        if state != "approved" or diff.get("error") == "unverified_controls_consent_required":
            raise ChangePullError(
                "unverified_controls_consent_required",
                "Before pulling, use changes approve --acknowledge-unverified at a terminal or approve this change in the portal. "
                "The Agent's mandatory review rules could not be verified." + note,
            )
    if diff.get("files") is None:
        error = diff.get("error")
        raise ChangePullError(
            "change_diff_unavailable",
            "Cayu Cloud couldn't show this change's diff now"
            + (f" ({_line(error, 300)})" if isinstance(error, str) and error else "")
            + "; try again later.",
            details={"diff_error": error if isinstance(error, str) else None},
        )
    mismatched = diff.get("base_mismatch") or []
    if mismatched:
        listed = [str(item) for item in mismatched] if isinstance(mismatched, list) else []
        raise ChangePullError(
            "change_base_mismatch",
            f"Release {_release_id(review)}'s source differs from what the change started from "
            f"at {_listing(listed)}, so Cloud's diff isn't the change.",
            details={"paths": listed[:_LISTED]},
        )
    return review


def _release_id(review: Mapping[str, Any]) -> str | None:
    for container, field in (
        ("seed", "release_id"),
        ("currentness", "evaluated_against_release_id"),
    ):
        value = (review.get(container) or {}).get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _diff_files(review: Mapping[str, Any]) -> list[dict[str, str]]:
    raw = review["diff"]["files"]
    if not isinstance(raw, list):
        raise ChangePullError("change_pull_unsupported", _UNSUPPORTED)
    files: list[dict[str, str]] = []
    unsafe: list[str] = []
    without_diff: list[str] = []
    for item in raw:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("path"), str)
            or item.get("status") not in _STATUSES
            or not isinstance(item.get("diff"), (str, type(None)))
        ):
            raise ChangePullError("change_pull_unsupported", _UNSUPPORTED)
        path = item["path"]
        problem = _unsafe_path(path)
        if problem is not None:
            unsafe.append(f"{terminal_safe(repr(path))} ({problem})")
            continue
        if item["diff"] is None:
            without_diff.append(path)
            continue
        files.append({"path": path, "status": item["status"], "diff": item["diff"]})
    if unsafe:
        raise ChangePullError(
            "unsafe_change_path",
            f"The change names paths the CLI won't write: {_listing(unsafe)}. No branch was made.",
            details={"paths": unsafe[:_LISTED]},
        )
    if without_diff:
        raise ChangePullError(
            "change_not_reproducible",
            "Cayu Cloud shows no text diff for "
            f"{_listing(without_diff)}: a file that isn't UTF-8 text or whose diff is larger "
            "than Cloud shows. Its answer carries no file contents, so the CLI can't "
            "reproduce the change faithfully; no branch was made.",
            details={"paths": without_diff[:_LISTED]},
        )
    seen: dict[str, str] = {}
    for item in files:
        folded = item["path"].casefold()
        if folded in seen:
            raise ChangePullError(
                "unsafe_change_path",
                f"The change names {item['path']!r} and {seen[folded]!r}, the same path on a "
                "file system that ignores case.",
            )
        seen[folded] = item["path"]
    for item in files:
        parts = item["path"].casefold().split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            if parent in seen:
                raise ChangePullError(
                    "unsafe_change_path",
                    f"The change names {seen[parent]!r} as a file and as a directory of "
                    f"{item['path']!r}.",
                )
    return files


def _unsafe_path(path: str) -> str | None:
    """Why a path from Cloud mustn't be written, or None."""

    if not path or len(path) > 1024:
        return "empty or too long"
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in path) or any(
        character in _LINE_BREAKS for character in path
    ):
        return "a control character"
    if "\\" in path:
        return "a backslash"
    if path.startswith("/") or re.match(r"[A-Za-z]:", path):
        return "absolute"
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        return "an empty, '.' or '..' part"
    if any(part.rstrip(". ").casefold() in {".git", "git~1"} for part in parts):
        return "inside .git"
    return None


# Applying ------------------------------------------------------------------------------------


def _plan(
    checkout: _Checkout, files: Sequence[Mapping[str, str]], release_id: str | None
) -> tuple[list[_Planned], bool]:
    """What each file becomes, and whether `HEAD` already has every one of them.

    Refuses, naming the paths, when a file neither applies nor is already there, or when git
    would store it differently from how it is checked out."""

    paths = [checkout.repository_path(item["path"]) for item in files]
    entries = _tree_entries(checkout, paths)
    attributes = _attributes(checkout, paths)
    autocrlf = _config(checkout, "core.autocrlf").lower()
    core_eol = _config(checkout, "core.eol").lower()
    planned: list[_Planned] = []
    present: list[str] = []
    conflicts: list[dict[str, str]] = []
    converted: list[dict[str, str]] = []
    for item in files:
        path = checkout.repository_path(item["path"])
        outcome = _file_outcome(checkout, entries, item["path"], item["status"], item["diff"])
        if isinstance(outcome, _Planned):
            planned.append(outcome)
            entry = entries.get(path)
            base = None if entry is None else _blob(checkout, entry)
            problem = _conversion(
                attributes.get(path, {}), autocrlf, core_eol, base, outcome.content
            )
            if problem is not None:
                converted.append({"path": path, "reason": problem})
        elif outcome == "present":
            present.append(path)
        else:
            conflicts.append({"path": path, "reason": outcome})
    unsafe = [item for item in conflicts if item["reason"].startswith("unsafe: ")]
    if unsafe:
        raise ChangePullError(
            "unsafe_change_path",
            "The change would write through a link, a submodule or a file: "
            f"{_listing([_described(item) for item in unsafe])}. No branch was made.",
            details={"paths": unsafe[:_LISTED]},
        )
    if conflicts or (planned and present):
        listed = conflicts + [
            {"path": path, "reason": "already has the change's result"} for path in present
        ]
        evaluated = f"Release {release_id}" if release_id else "the evaluated Release"
        raise ChangePullError(
            "change_does_not_apply",
            "The change doesn't apply to the commit checked out, which isn't at the source it "
            f"was made against ({evaluated}): {_listing([_described(item) for item in listed])}"
            ". No branch was made.",
            details={"conflicts": listed[:_LISTED], "evaluated_against_release_id": release_id},
        )
    if converted:
        raise ChangePullError(
            "change_not_reproducible",
            "This repository's git attributes or settings store these files differently from "
            f"how they are checked out: {_listing([_described(item) for item in converted])}. "
            "Cloud's diff is over the checked-out files, so the CLI can't record the change "
            "exactly. No branch was made.",
            details={"paths": converted[:_LISTED]},
        )
    return planned, not planned


def _file_outcome(
    checkout: _Checkout, entries: Mapping[str, _Entry], name: str, status: str, diff: str
) -> _Planned | str:
    """The file's new state, "present" when `HEAD` has it already, or why it conflicts
    (prefixed "unsafe: " for a link, a submodule or a file on the way). ``name`` is the path
    in the Release's source, which Cloud's diff names."""

    path = checkout.repository_path(name)
    problem = _unsafe_location(entries, path)
    if problem is not None:
        return f"unsafe: {problem}"
    readings = _readings(name, diff)
    if readings is None:
        return "Cloud's diff for it can't be read"
    entry = entries.get(path)
    if entry is not None and entry.mode not in _REGULAR_MODES:
        return "is a directory here" if entry.kind == "tree" else "isn't a regular file here"
    current: str | None = None
    if entry is not None:
        try:
            current = _blob(checkout, entry).decode("utf-8")
        except UnicodeDecodeError:
            return "isn't UTF-8 text here"
    outcome, detail = _text_outcome(readings, current, status)
    if outcome == "apply":
        mode = _NEW_FILE_MODE if entry is None else entry.mode
        return _Planned(path, mode, None if detail is None else detail.encode())
    if outcome == "present":
        return "present"
    assert detail is not None
    return detail


def _text_outcome(
    readings: Sequence[Sequence[_Hunk]], current: str | None, status: str
) -> tuple[str, str | None]:
    """What a file whose text is ``current`` (None when absent) becomes under the diff.

    ``("apply", text)`` gives its new text (None for a deletion), ``("present", None)`` says
    it already holds the change's result, and ``("conflict", reason)`` says why neither fits.
    The result is checked first and both are checked always: a file that fits the diff both
    before and after the change (the line it adds is already there, say) is a conflict, never
    a guess.
    """

    if current is None:
        if status == "deleted":
            return "present", None
        if status == "modified":
            return "conflict", "isn't in this checkout"
        new = _single(readings, [], reverse=False)
        if new is None:
            return "conflict", "Cloud's diff for it can't be applied"
        return "apply", new
    lines = current.splitlines(keepends=True)
    # A deleted file must be exactly what the diff removes, and an existing file an added one
    # is already "present" as only when it is exactly what the diff adds.
    forward = None if status == "added" else _single(readings, lines, reverse=False)
    backward = None if status == "deleted" else _single(readings, lines, reverse=True)
    if status == "deleted" and forward != "":
        forward = None
    if status == "added" and backward != "":
        backward = None
    if forward is not None and backward is not None:
        return "conflict", "fits the change both before and after it, so it may already hold it"
    if backward is not None:
        return "present", None
    if forward is not None:
        return "apply", None if status == "deleted" else forward
    if status == "added":
        return "conflict", "already exists with other content"
    if status == "deleted":
        return "conflict", "has content the change didn't start from"
    return "conflict", "differs from what the change started from"


def _unsafe_location(entries: Mapping[str, _Entry], path: str) -> str | None:
    """Why ``path`` mustn't be written in `HEAD`'s tree: a parent that is a link, a submodule
    or a file there, or the path itself a link or a submodule."""

    parts = path.split("/")
    for depth in range(1, len(parts)):
        parent = "/".join(parts[:depth])
        entry = entries.get(parent)
        if entry is not None and entry.kind != "tree":
            return f"{parent} is a link, a submodule or a file in HEAD"
    entry = entries.get(path)
    if entry is not None and entry.mode == "120000":
        return f"{path} is a link in HEAD"
    if entry is not None and entry.mode == "160000":
        return f"{path} is a submodule"
    return None


def _tree_entries(checkout: _Checkout, paths: Sequence[str]) -> dict[str, _Entry]:
    """``HEAD``'s entries for every path and each of its parent directories."""

    wanted: set[str] = set()
    for path in paths:
        parts = path.split("/")
        wanted.update("/".join(parts[:depth]) for depth in range(1, len(parts) + 1))
    entries: dict[str, _Entry] = {}
    ordered = sorted(wanted)
    for start in range(0, len(ordered), 200):
        listed = _git(
            checkout,
            "ls-tree",
            "-z",
            "--full-tree",
            checkout.head,
            "--",
            *ordered[start : start + 200],
            strip=False,
        )
        for record in listed.split("\0"):
            if not record:
                continue
            header, _, name = record.partition("\t")
            mode, kind, sha = header.split(" ")
            if name in wanted:
                entries[name] = _Entry(mode=mode, kind=kind, sha=sha)
    return entries


def _blob(checkout: _Checkout, entry: _Entry) -> bytes:
    """A file's content as `HEAD` stores it."""

    return _git_bytes(checkout, "cat-file", "blob", entry.sha)


def _attributes(checkout: _Checkout, paths: Sequence[str]) -> dict[str, dict[str, str]]:
    """The attributes that convert each path, from `HEAD`'s `.gitattributes` (the temporary
    index holds its tree) and the repository's own attribute settings, never the disk's."""

    found: dict[str, dict[str, str]] = {}
    for start in range(0, len(paths), 200):
        answer = _git(
            checkout,
            "check-attr",
            "-z",
            "--cached",
            *_CONVERTING_ATTRIBUTES,
            "--",
            *paths[start : start + 200],
            environment=checkout.index,
            strip=False,
        ).split("\0")
        for path, attribute, value in zip(answer[0::3], answer[1::3], answer[2::3], strict=False):
            if value != "unspecified":
                found.setdefault(path, {})[attribute] = value
    return found


def _conversion(
    attributes: Mapping[str, str],
    autocrlf: str,
    core_eol: str,
    before: bytes | None,
    after: bytes | None,
) -> str | None:
    """Why git would store a file differently from how it is checked out, or None.

    Conservative: a filter, `ident` or a working-tree encoding always counts, and so does
    line-ending conversion when it would write CRLF or the file has a carriage return."""

    if attributes.get("filter", "unset") != "unset":
        return "its attributes run it through a filter program"
    if attributes.get("ident", "unset") != "unset":
        return "its attributes expand $Id$ in it"
    if attributes.get("working-tree-encoding", "unset") != "unset":
        return "its attributes re-encode it"
    text, eol, crlf = attributes.get("text"), attributes.get("eol"), attributes.get("crlf")
    if text == "unset" or crlf == "unset":
        return None
    autocrlf = "true" if autocrlf in _TRUE else autocrlf
    converts = (
        text in {"set", "auto"}
        or eol is not None
        or crlf is not None
        or autocrlf in {"true", "input"}
    )
    if not converts:
        return None
    if eol == "crlf" or (eol is None and (autocrlf == "true" or core_eol == "crlf")):
        return "this repository checks it out with CRLF line endings"
    if any(content is not None and b"\r" in content for content in (before, after)):
        return "this repository converts its line endings"
    return None


def _readings(path: str, diff: str) -> list[list[_Hunk]] | None:
    """Every reading of ``difflib``'s unified diff of ``path`` whose line counts agree with
    its hunk headers, or None when it has none.

    ``difflib`` writes a line without a final newline as is, so a removed last line that had
    none runs into the added line after it ("-old+new"). That is the only way a diff's counts
    come out short, by one added line, in its last hunk; each place the run-in line could be
    split is a reading, and applying them shows which fits the checkout.
    """

    if diff == "":
        return [[]]
    items = diff.splitlines(keepends=True)
    if items[:2] != [f"--- a/{path}\n", f"+++ b/{path}\n"]:
        return None
    hunks: list[tuple[tuple[int, int, int, int], list[str]]] = []
    for item in items[2:]:
        match = _HUNK.fullmatch(item)
        if match is not None:
            old_start, old_length, new_start, new_length = match.groups()
            header = (
                int(old_start),
                1 if old_length is None else int(old_length),
                int(new_start),
                1 if new_length is None else int(new_length),
            )
            hunks.append((header, []))
        elif hunks and item[:1] in {" ", "-", "+"}:
            hunks[-1][1].append(item)
        else:
            return None
    if not hunks:
        return None
    short = [index for index, (header, lines) in enumerate(hunks) if _counts(lines) != header[1::2]]
    if not short:
        return [[_hunk(header, lines) for header, lines in hunks]]
    last = len(hunks) - 1
    header, lines = hunks[last]
    old_count, new_count = _counts(lines)
    if short != [last] or (old_count, new_count + 1) != header[1::2]:
        return None
    removed = [index for index, line in enumerate(lines) if line.startswith("-")]
    if not removed:
        return None
    at = removed[-1]
    run_in = lines[at]
    readings = []
    for split in range(2, len(run_in)):
        if run_in[split] == "+":
            separated = [*lines[:at], run_in[:split], run_in[split:], *lines[at + 1 :]]
            readings.append(
                [_hunk(head, body) for head, body in hunks[:last]] + [_hunk(header, separated)]
            )
    return readings or None


def _counts(lines: Sequence[str]) -> tuple[int, int]:
    old = sum(1 for line in lines if line[0] in " -")
    new = sum(1 for line in lines if line[0] in " +")
    return old, new


def _hunk(header: tuple[int, int, int, int], lines: Sequence[str]) -> _Hunk:
    return _Hunk(*header, lines=tuple((line[0], line[1:]) for line in lines))


def _single(readings: Sequence[Sequence[_Hunk]], lines: list[str], *, reverse: bool) -> str | None:
    """The one result of applying the diff (backwards with ``reverse``) to ``lines``, or None
    when no reading applies or readings disagree."""

    results = {
        result for hunks in readings if (result := _apply(hunks, lines, reverse)) is not None
    }
    return results.pop() if len(results) == 1 else None


def _apply(hunks: Sequence[_Hunk], lines: list[str], reverse: bool) -> str | None:
    """``lines`` with every hunk applied at exactly its line, or None when anything the diff
    says about the file doesn't hold.

    A hunk's header pins where it starts. Its context pins how the file goes on: ``difflib``
    keeps `_CONTEXT` lines of context on each side of a change wherever the file has them, so
    a hunk with fewer leading context lines starts the file, and one with fewer trailing
    context lines ends it. Without that last check a change that appends a line would apply
    again to a file that already ends with it.
    """

    add = "-" if reverse else "+"
    output: list[str] = []
    index = 0
    for hunk in hunks:
        start, length, target, target_length = (
            (hunk.new_start, hunk.new_length, hunk.old_start, hunk.old_length)
            if reverse
            else (hunk.old_start, hunk.old_length, hunk.new_start, hunk.new_length)
        )
        begin = start - 1 if length else start
        if begin < index or begin > len(lines):
            return None
        kinds = [kind for kind, _ in hunk.lines]
        leading = next((at for at, kind in enumerate(kinds) if kind != " "), len(kinds))
        trailing = next((at for at, kind in enumerate(reversed(kinds)) if kind != " "), len(kinds))
        if leading < _CONTEXT and begin != 0:
            return None
        if trailing < _CONTEXT and begin + length != len(lines):
            return None
        output.extend(lines[index:begin])
        index = begin
        if len(output) != (target - 1 if target_length else target):
            return None
        for kind, text in hunk.lines:
            if kind == add:
                output.append(text)
                continue
            if index >= len(lines) or lines[index] != text:
                return None
            index += 1
            if kind == " ":
                output.append(text)
    output.extend(lines[index:])
    return "".join(output)


# Writing -------------------------------------------------------------------------------------


def _write_tree(checkout: _Checkout, plan: Sequence[_Planned]) -> str:
    """The tree of ``HEAD`` with ``plan`` applied, built in the temporary index. Blobs are
    stored exactly as the change has them, through no filter."""

    null = "0" * len(checkout.head)
    records = []
    for item in plan:
        if item.content is None:
            records.append(f"0 {null}\t{item.path}")
            continue
        blob = _git(checkout, "hash-object", "-w", "--no-filters", "--stdin", input=item.content)
        records.append(f"{item.mode} {blob}\t{item.path}")
    _git(
        checkout,
        "update-index",
        "-z",
        "--index-info",
        input="".join(f"{record}\0" for record in records),
        environment=checkout.index,
    )
    return _git(checkout, "write-tree", environment=checkout.index)


def _commit_message(
    review: Mapping[str, Any], mission_id: str, change_id: str, release_id: str | None
) -> str:
    lines = [
        f"Apply Compound change {_line(change_id[:12], 12)} from mission {_line(mission_id, 40)}"
    ]
    brief = ((review.get("why") or {}).get("brief")) or {}
    title = brief.get("title") if isinstance(brief, Mapping) else None
    body = []
    if isinstance(title, str) and title.strip():
        body.extend([_line(title, 200), ""])
    body.append(f"Mission: {_line(mission_id, 128)}")
    body.append(f"Change: {_line(change_id, 128)}")
    if release_id:
        body.append(f"Evaluated against Release: {_line(release_id, 128)}")
    body.append(f"Review: {_line(str(review.get('state')), 40)}")
    receipts = [
        item
        for item in review.get("receipts") or []
        if isinstance(item, Mapping) and isinstance(item.get("receipt_id"), str)
    ]
    if receipts:
        body.append("Receipts acceptance rests on:")
        body.extend(
            f"- {_line(item['receipt_id'], 128)} ({_line(str(item.get('fingerprint')), 64)})"
            for item in receipts
        )
    return "\n".join([*lines, "", *body]) + "\n"


# Git -----------------------------------------------------------------------------------------


def _git(
    checkout: _Checkout,
    *arguments: str,
    input: str | bytes | None = None,
    environment: Mapping[str, str] | None = None,
    check: bool = True,
    strip: bool = True,
) -> str:
    return _git_at(
        checkout.toplevel,
        *arguments,
        input=input,
        environment=environment,
        check=check,
        strip=strip,
    )


def _git_bytes(checkout: _Checkout, *arguments: str) -> bytes:
    return _run_git(checkout.toplevel, arguments, input=None, environment=None, check=True)


def _git_at(
    directory: Path,
    *arguments: str,
    input: str | bytes | None = None,
    environment: Mapping[str, str] | None = None,
    check: bool = True,
    strip: bool = True,
) -> str:
    """Run git in ``directory`` and answer its output; a failure raises ``git_failed`` unless
    ``check`` is False, when it answers ""."""

    output = _run_git(directory, arguments, input=input, environment=environment, check=check)
    text = output.decode("utf-8", errors="surrogateescape")
    return text.strip() if strip else text


def _run_git(
    directory: Path,
    arguments: Sequence[str],
    *,
    input: str | bytes | None,
    environment: Mapping[str, str] | None,
    check: bool,
) -> bytes:
    """Run one git command, the only way this module runs git: with `_GIT_SETTINGS`, and no
    terminal, pager or editor."""

    env = {key: value for key, value in os.environ.items() if key not in _GIT_LOCATION_VARIABLES}
    env.update({**_GIT_ENVIRONMENT, **(environment or {})})
    settings = [part for name in _GIT_SETTINGS for part in ("-c", name)]
    data = input.encode() if isinstance(input, str) else input
    try:
        completed = subprocess.run(
            ["git", *settings, *arguments],
            cwd=directory,
            input=data,
            stdin=subprocess.DEVNULL if data is None else None,
            capture_output=True,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ChangePullError("git_unavailable", "Git isn't installed or isn't on PATH.") from exc
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ChangePullError("git_failed", f"git {arguments[0]} didn't finish.") from exc
    if completed.returncode != 0:
        if not check:
            return b""
        said = completed.stderr.decode(errors="replace").strip().splitlines()
        raise ChangePullError(
            "git_failed",
            f"git {arguments[0]} failed"
            + (f": {terminal_safe(said[-1])}" if said else "")
            + ". No branch was made.",
        )
    return completed.stdout


# Text ----------------------------------------------------------------------------------------


def _line(value: object, limit: int) -> str:
    """``value`` as one line of at most ``limit`` characters, without control characters."""

    text = "".join(
        " " if ord(character) < 0x20 or ord(character) == 0x7F else character
        for character in str(value)
    )
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _listing(items: Sequence[str]) -> str:
    shown = ", ".join(terminal_safe(item) for item in items[:_LISTED])
    more = len(items) - _LISTED
    return shown + (f" and {more} more" if more > 0 else "")


def _described(item: Mapping[str, str]) -> str:
    reason = item["reason"].removeprefix("unsafe: ")
    return f"{item['path']} ({reason})"
