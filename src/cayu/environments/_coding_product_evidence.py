"""Coding-product evidence a coding binding takes from its own guest workspace.

Shared by the Docker and the brokered-sandbox coding bindings, so both prove
the same things about one admitted product run: that the tree copied in is the
admitted source revision, that the ephemeral Git baseline in the guest was not
changed behind the tools, and that the final Git status, summary and diff cover
every byte-level change of the workspace. ``label`` names the binding in errors.
"""

from __future__ import annotations

from typing import Any, cast

from cayu._coding_product_authority import (
    CODING_PRODUCT_FINAL_GIT_MAX_CHANGES,
    CodingProductSourceCopyAuthority,
    is_final_git_result_envelope,
)
from cayu._validation import copy_durable_json_object, thaw_json_value
from cayu.environments._ephemeral_git import (
    GIT_ENV_REMOVE,
    EphemeralGitBaseline,
    ephemeral_git_baseline,
    git_filter_configuration_is_safe,
)
from cayu.environments.coding_toolchains import _fingerprint
from cayu.runners.base import ExecCommand, Runner
from cayu.workspaces.base import _is_sync_bind_seal_path, matches_list_pattern
from cayu.workspaces.revisions import (
    WorkspaceRevisionDeltaStatus,
    WorkspaceRevisionObservation,
    WorkspaceRevisionObservationStatus,
    compare_workspace_revisions,
    observe_deterministic_workspace,
)
from cayu.workspaces.runner import RunnerWorkspace

_GIT_HASH_PATH_CHUNK_BYTES = 24 * 1024
_GIT_HASH_PATH_CHUNK_COUNT = 512
_GIT_HASH_OUTPUT_BYTES = 64 * 1024
#: The observer both the bind-time and the final observation of a product workspace use.
CODING_PRODUCT_SOURCE_OBSERVER = "cayu-coding-product-source"


async def observe_admitted_copy_in(
    workspace: RunnerWorkspace,
    authority: CodingProductSourceCopyAuthority,
    *,
    source_workspace_id: str,
    label: str,
) -> WorkspaceRevisionObservation:
    """Observe the tree just copied in and require the admitted source revision."""

    if source_workspace_id != authority.source_workspace_id:
        raise RuntimeError(f"{label} source workspace conflicts with product authority.")
    copied = await observe_deterministic_workspace(
        workspace,
        observer=CODING_PRODUCT_SOURCE_OBSERVER,
        limits=authority.observation_limits,
    )
    if (
        copied.status is not WorkspaceRevisionObservationStatus.SUPPORTED
        or copied.path_scope != "complete"
        or copied.revision != authority.baseline_revision
    ):
        raise RuntimeError(f"{label} copy-in conflicts with the admitted source revision.")
    return copied


async def git_transformed_baseline_paths(
    runner: Runner, copied: WorkspaceRevisionObservation, *, label: str
) -> frozenset[str]:
    """The copied paths whose bytes Git's filters would change; raise when that is unknown."""

    transformed = await git_paths_with_transformed_bytes(
        runner,
        paths=observable_file_paths(copied),
    )
    if transformed is None:
        raise RuntimeError(f"{label} could not bind raw source bytes to its Git baseline.")
    return transformed


async def capture_final_git_evidence(
    *,
    runner: Runner,
    workspace: RunnerWorkspace,
    session_id: str,
    source: CodingProductSourceCopyAuthority,
    workspace_baseline: WorkspaceRevisionObservation | None,
    git: EphemeralGitBaseline | None,
    transformed_baseline_paths: frozenset[str],
    label: str,
) -> dict[str, object]:
    """Capture the final Git status, summary and diff of one admitted product workspace.

    The caller is the coding binding that owns ``runner`` and ``workspace`` and
    verified at bind that the copied tree is ``source.baseline_revision``. The
    result is what the runtime seals into the finalization receipt. It raises
    when the guest's ephemeral Git authority or its files changed outside the
    tools, and marks the diff incomplete when Git does not represent every
    byte-level path change.
    """

    # Import lazily because the public tools package also imports environment
    # adapters while the module graph is being initialized.
    from cayu.tools.base import ToolContext
    from cayu.tools.git import (
        MAX_GIT_CHANGES_RESULT_BYTES,
        GitChangesTool,
    )

    before_identity = await ephemeral_git_baseline(runner)
    if before_identity != git:
        raise RuntimeError(f"{label} ephemeral Git authority changed during execution.")
    before = await observe_deterministic_workspace(
        workspace,
        observer=CODING_PRODUCT_SOURCE_OBSERVER,
        limits=source.observation_limits,
    )
    if (
        before.status is not WorkspaceRevisionObservationStatus.SUPPORTED
        or before.path_scope != "complete"
        or before.revision is None
    ):
        raise RuntimeError(f"{label} could not observe its final workspace revision.")
    context = ToolContext(
        session_id=session_id,
        environment_name="coding",
        workspace=workspace,
        runner=runner,
    )
    captured: dict[str, dict[str, object]] = {}
    tool = GitChangesTool()
    for mode in ("status", "summary", "diff"):
        result = await tool.run(
            context,
            {
                "mode": mode,
                "scope": "all",
                "limit": CODING_PRODUCT_FINAL_GIT_MAX_CHANGES,
                "max_result_bytes": MAX_GIT_CHANGES_RESULT_BYTES,
            },
        )
        structured = thaw_json_value(result.structured)
        if result.is_error or not is_final_git_result_envelope(structured, mode=mode):
            detail = (
                structured.get("error")
                if type(structured) is dict and type(structured.get("error")) is str
                else "invalid_result_shape"
            )
            raise RuntimeError(f"{label} final Git {mode} evidence is incomplete ({detail}).")
        assert type(structured) is dict
        captured[mode] = {
            "structured": copy_durable_json_object(
                structured,
                f"final_git_{mode}",
            ),
            **({"content": result.content} if mode == "diff" else {}),
        }
    if not _final_git_evidence_covers_workspace_delta(
        baseline=workspace_baseline,
        final=before,
        status=captured["status"]["structured"],
        summary=captured["summary"]["structured"],
        diff=captured["diff"]["structured"],
    ) or not await _git_diff_preserves_workspace_bytes(
        runner,
        baseline=workspace_baseline,
        final=before,
        transformed_baseline_paths=transformed_baseline_paths,
    ):
        _mark_final_git_diff_incomplete(captured["diff"]["structured"], label=label)
    after = await observe_deterministic_workspace(
        workspace,
        observer=CODING_PRODUCT_SOURCE_OBSERVER,
        limits=source.observation_limits,
    )
    after_identity = await ephemeral_git_baseline(runner)
    if after != before or after_identity != git:
        raise RuntimeError(f"{label} workspace changed during final Git capture.")
    return {
        "request_fingerprint": source.request_fingerprint,
        "source_workspace_id": source.source_workspace_id,
        "baseline_revision": source.baseline_revision,
        "workspace_revision": before.revision,
        **captured,
    }


def _final_git_evidence_covers_workspace_delta(
    *,
    baseline: WorkspaceRevisionObservation | None,
    final: WorkspaceRevisionObservation,
    status: object,
    summary: object,
    diff: object,
) -> bool:
    """Require Git evidence to cover every byte-level workspace path change."""

    if baseline is None:
        return False
    delta = compare_workspace_revisions(baseline, final)
    if delta.status not in {
        WorkspaceRevisionDeltaStatus.CHANGED,
        WorkspaceRevisionDeltaStatus.NO_CHANGE,
    }:
        return False
    status_entries = _final_git_change_identities(status)
    summary_entries = _final_git_change_identities(summary)
    diff_entries = _final_git_change_identities(diff)
    if (
        status_entries is None
        or status_entries != summary_entries
        or status_entries != diff_entries
    ):
        return False
    workspace_paths = {
        path
        for change in delta.paths
        for path in (change.path, change.renamed_from)
        if path is not None
    }
    git_paths = {
        path
        for path, _index, _worktree, original_path in status_entries
        for path in (path, original_path)
        if path is not None
    }
    if workspace_paths != git_paths or type(summary) is not dict:
        return False
    summary = cast("dict[str, Any]", summary)
    changes = summary.get("changes")
    if type(changes) is not list:
        return False
    return all(
        type(change) is dict
        and (
            change.get("count_kind") == "untracked"
            if change.get("index") == "?"
            else change.get("count_kind") in {"text", "binary"}
        )
        for change in changes
    )


def _final_git_change_identities(
    structured: object,
) -> tuple[tuple[str, str, str, str | None], ...] | None:
    if type(structured) is not dict:
        return None
    structured = cast("dict[str, Any]", structured)
    changes = structured.get("changes")
    if type(changes) is not list:
        return None
    entries: list[tuple[str, str, str, str | None]] = []
    for change in changes:
        if type(change) is not dict:
            return None
        path = change.get("path")
        index = change.get("index")
        worktree = change.get("worktree")
        original_path = change.get("original_path")
        if (
            type(path) is not str
            or not path
            or type(index) is not str
            or len(index) != 1
            or type(worktree) is not str
            or len(worktree) != 1
            or (original_path is not None and type(original_path) is not str)
            or original_path == ""
        ):
            return None
        entries.append((path, index, worktree, original_path))
    return tuple(entries)


async def _git_diff_preserves_workspace_bytes(
    runner: Runner,
    *,
    baseline: WorkspaceRevisionObservation | None,
    final: WorkspaceRevisionObservation,
    transformed_baseline_paths: frozenset[str],
) -> bool:
    """Require Git's real pre/post images to equal the copied raw source bytes."""

    if baseline is None:
        return False
    delta = compare_workspace_revisions(baseline, final)
    if delta.status not in {
        WorkspaceRevisionDeltaStatus.CHANGED,
        WorkspaceRevisionDeltaStatus.NO_CHANGE,
    }:
        return False
    changed_paths = {
        path
        for change in delta.paths
        for path in (change.path, change.renamed_from)
        if path is not None
    }
    if not changed_paths:
        return True
    if changed_paths.intersection(transformed_baseline_paths):
        return False
    final_paths = tuple(sorted(changed_paths.intersection(observable_file_paths(final))))
    transformed_final_paths = await git_paths_with_transformed_bytes(
        runner,
        paths=final_paths,
    )
    return transformed_final_paths == frozenset()


def observable_file_paths(observation: WorkspaceRevisionObservation) -> tuple[str, ...]:
    return tuple(
        sorted(
            entry.path
            for entry in observation.paths
            if entry.kind in {"file", "symlink"} and entry.content_sha256 is not None
        )
    )


def _git_hash_path_chunks(paths: tuple[str, ...]) -> tuple[tuple[str, ...], ...]:
    chunks: list[tuple[str, ...]] = []
    current: list[str] = []
    current_bytes = 0
    for path in paths:
        path_bytes = len(path.encode("utf-8")) + 1
        if current and (
            len(current) >= _GIT_HASH_PATH_CHUNK_COUNT
            or current_bytes + path_bytes > _GIT_HASH_PATH_CHUNK_BYTES
        ):
            chunks.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(path)
        current_bytes += path_bytes
    if current:
        chunks.append(tuple(current))
    return tuple(chunks)


async def git_paths_with_transformed_bytes(
    runner: Runner,
    *,
    paths: tuple[str, ...],
) -> frozenset[str] | None:
    if not paths:
        return frozenset()
    if not await git_filter_configuration_is_safe(runner):
        return None
    transformed: set[str] = set()
    for chunk in _git_hash_path_chunks(paths):
        raw = await _git_hash_paths(runner, paths=chunk, filtered=False)
        filtered = await _git_hash_paths(runner, paths=chunk, filtered=True)
        if raw is None or filtered is None:
            return None
        transformed.update(
            path
            for path, raw_object, filtered_object in zip(
                chunk,
                raw,
                filtered,
                strict=True,
            )
            if raw_object != filtered_object
        )
    return frozenset(transformed)


async def _git_hash_paths(
    runner: Runner,
    *,
    paths: tuple[str, ...],
    filtered: bool,
) -> tuple[str, ...] | None:
    result = await runner.exec_system(
        ExecCommand.process(
            "git",
            "hash-object",
            "--filters" if filtered else "--no-filters",
            "--",
            *paths,
        ),
        env={
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_CONFIG_COUNT": "0",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        },
        env_remove=GIT_ENV_REMOVE,
        timeout_s=60,
        output_limit_bytes=_GIT_HASH_OUTPUT_BYTES,
    )
    if (
        result.exit_code != 0
        or result.timed_out
        or result.cancelled
        or result.stdout_truncated
        or result.stderr_truncated
    ):
        return None
    object_ids = tuple(result.stdout.splitlines())
    if len(object_ids) != len(paths) or any(
        len(value) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in value)
        for value in object_ids
    ):
        return None
    return object_ids


def _mark_final_git_diff_incomplete(structured: object, *, label: str) -> None:
    if type(structured) is not dict:
        raise RuntimeError(f"{label} final Git diff evidence lost its trusted shape.")
    structured = cast("dict[str, Any]", structured)
    reasons = structured.get("truncation_reasons")
    if type(reasons) is not list:
        raise RuntimeError(f"{label} final Git diff evidence lost its trusted shape.")
    reason = "workspace_delta_unrepresented"
    if reason not in reasons:
        reasons.append(reason)
    structured["truncated"] = True
    if not is_final_git_result_envelope(structured, mode="diff"):
        raise RuntimeError(f"{label} final Git diff evidence lost its trusted shape.")


async def require_no_publishable_ignored_paths(
    runner: Runner, workspace: RunnerWorkspace, *, label: str
) -> None:
    """Refuse copy-back when Git would hide a path in the published source scope."""

    result = await runner.exec_system(
        ExecCommand.process(
            "git",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            "-z",
            "--",
        ),
        env={
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        },
        env_remove=GIT_ENV_REMOVE,
        timeout_s=60,
        output_limit_bytes=1024 * 1024,
    )
    if (
        result.exit_code != 0
        or result.timed_out
        or result.cancelled
        or result.stdout_truncated
        or result.stderr_truncated
    ):
        raise RuntimeError(f"{label} could not prove that publication excludes Git-ignored paths.")
    excluded = {name.rstrip(" .").casefold() for name in workspace.excluded_directory_names}
    ignored_paths = tuple(path for path in result.stdout.split("\0") if path)
    publishable_ignored_paths = tuple(
        path
        for path in ignored_paths
        if not (
            _is_sync_bind_seal_path(path.rstrip("/"))
            or any(
                part.rstrip(" .").casefold() in excluded
                for part in path.rstrip("/").replace("\\", "/").split("/")
                if part
            )
            or _path_matches_projection_pattern(
                path,
                workspace.excluded_path_patterns,
            )
        )
    )
    if publishable_ignored_paths:
        # Count and fingerprint only: the paths are repository content.
        fingerprint = _fingerprint(
            {"paths": sorted(publishable_ignored_paths)}, "ignored_source_paths"
        )
        count = len(publishable_ignored_paths)
        raise RuntimeError(
            f"{label} refused publication because Git would omit a source path: "
            f"{count} Git-ignored {'path is' if count == 1 else 'paths are'} outside the "
            f"workspace's source exclusions (paths fingerprint {fingerprint}). Exclude "
            "them from the source workspace (excluded_directory_names or "
            "excluded_path_patterns) or stop ignoring them."
        )


def _path_matches_projection_pattern(path: str, patterns: tuple[str, ...]) -> bool:
    normalized_parts = tuple(
        part.rstrip(" .").casefold()
        for part in path.rstrip("/").replace("\\", "/").split("/")
        if part
    )
    return any(
        matches_list_pattern("/".join(normalized_parts[:end]), pattern.casefold())
        for pattern in patterns
        for end in range(1, len(normalized_parts) + 1)
    )
