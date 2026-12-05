"""Settling a rerun, branch update or merge call a restart left unknown, by asking GitHub.

None of these writes leaves a marker, so each reconciler reads the state the call's own
arguments name, which the runtime hands it only when they are exactly what the call ran with:

- ``github_merge_pull``: the pull request is merged, by the login the tool writes as, at the
  head the call named.
- ``github_update_branch``: the pull request's head has a merge commit whose first parent is the
  head the call named, written by the login the tool writes as.
- ``github_rerun_failed_jobs``: the workflow run has an attempt the login the tool writes as
  started at or after the call's dispatch time.

A receipt repeating the tool's answer is checked against the same state. Each reads, never
writes, and stops itself when the runtime's wait for it ends (``WriteLookupIncomplete``). GitHub
can't prove a write never happened, so a lookup that finds nothing leaves the call unknown.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from typing import Any

from cayu.connectors.github._errors import GitHubNotFound
from cayu.connectors.github._reconciler import LOOKUP_TIMEOUT_SECONDS, _settled, _unknown
from cayu.connectors.github.client import GitHubClient, _checked_repository
from cayu.connectors.github.toolkit import _SHA, MERGE_PULL, RERUN_FAILED_JOBS, UPDATE_BRANCH
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    MAX_RECONCILER_TIMEOUT_SECONDS,
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)

#: A rerun's first attempt is the run itself, never a rerun.
_FIRST_RERUN_ATTEMPT = 2


class WriteLookupIncomplete(RuntimeError):
    """A lookup whose wait ran out, or whose comparison GitHub cut short, before it could
    answer. The call stays unknown; ask again, or submit a receipt."""


_Found = dict[str, Any] | ToolEffectReconciliationResult
_Read = Callable[[str], Awaitable[Any]]
_Lookup = Callable[[_Read, str, dict[str, Any], ToolEffectReconciliationContext], Awaitable[_Found]]


class _Kind:
    """One write tool: its receipt schema, the tool's answer and how to look a call up."""

    def __init__(
        self,
        schema: str,
        fields: dict[str, Any],
        target: Callable[[Mapping[str, Any]], dict[str, Any] | None],
        lookup: _Lookup,
        receipt_id: Callable[[Mapping[str, Any]], str],
    ) -> None:
        self.schema = schema
        self.result_schema = {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }
        self.target = target
        self.lookup = lookup
        self.receipt_id = receipt_id


def write_reconciler(
    tool: str, gh: GitHubClient | None, repositories: Sequence[str] | None
) -> ToolEffectReconciliationRegistration:
    """The reconciler of the GitHub write ``tool`` calling through ``gh``, for a call in
    ``repositories`` (``owner/name``; any when None, as the tool itself allows)."""

    kind = _KINDS[tool]
    return ToolEffectReconciliationRegistration(
        reconciler=WriteReconciler(kind, gh, repositories),
        spec=ToolEffectReconcilerSpec(
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"cayu.connectors.github.{tool}",
                behavior_version="1",
                implementation_version="1",
            ),
            receipt_schema=kind.schema,
            receipt_schema_version=1,
            supports_lookup=True,
            # The same wait as the comment lookup's: the longest the runtime gives, which the
            # client's rate-limit waits may use.
            timeout_seconds=MAX_RECONCILER_TIMEOUT_SECONDS,
            result_schema=kind.result_schema,
        ),
    )


class WriteReconciler:
    """Whether GitHub shows the effect a rerun, branch update or merge call made. Never
    writes."""

    def __init__(
        self, kind: _Kind, gh: GitHubClient | None, repositories: Sequence[str] | None
    ) -> None:
        self._kind = kind
        self._gh = None if gh is None else gh.read_only_view()
        self._allowed = (
            None if repositories is None else {name.lower(): name for name in repositories}
        )

    async def reconcile(
        self,
        *,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
    ) -> ToolEffectReconciliationResult:
        if self._gh is None:
            return _unknown("unsupported")
        asked = None if context.arguments is None else self._target(context.arguments)
        if receipt is None:
            # Without the call's own arguments nothing says where to look.
            if asked is None:
                return _unknown("unsupported")
            target = asked
        else:
            target = self._target(receipt.structured or {})
            if target is None or (asked is not None and not _agrees(asked, target)):
                return _unknown("conflict")
            if asked is not None:
                target |= {name: value for name, value in asked.items() if value is not None}
        try:
            # The wait bounds a GitHub call in flight; each read also checks it first, since an
            # answer that arrives at once never lets the timeout fire.
            async with asyncio.timeout(LOOKUP_TIMEOUT_SECONDS) as wait:
                gh = self._gh

                async def read(path: str) -> Any:
                    deadline = wait.when()
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        raise TimeoutError
                    return await gh.get(path)

                found = await self._kind.lookup(read, await gh.login(), target, context)
        except TimeoutError:
            raise WriteLookupIncomplete(
                f"The lookup's wait of {LOOKUP_TIMEOUT_SECONDS:g} seconds ran out before GitHub "
                "answered. Look it up again, or submit a receipt."
            ) from None
        if isinstance(found, ToolEffectReconciliationResult):
            # A receipt the state doesn't bear out conflicts; a lookup stays unknown as found.
            return _unknown("conflict") if receipt is not None else found
        if receipt is not None and not _agrees(self._target(found) or {}, target):
            return _unknown("conflict")
        return _settled(
            context,
            schema=self._kind.schema,
            receipt_id=self._kind.receipt_id(found),
            structured=found,
        )

    def _target(self, named: Mapping[str, Any]) -> dict[str, Any] | None:
        """The repository and what the call named in it, when the tool could have acted
        there."""

        repository = named.get("repository")
        try:
            repository = _checked_repository(repository) if isinstance(repository, str) else None
        except ValueError:
            return None
        if repository is None:
            return None
        if self._allowed is not None:
            repository = self._allowed.get(repository.lower())
            if repository is None:
                return None
        target = self._kind.target(named)
        return None if target is None else {"repository": repository, **target}


def _agrees(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two targets name the same thing wherever both name it."""

    return all(
        one[name] == other[name]
        if name != "repository"
        else str(one[name]).lower() == str(other[name]).lower()
        for name in one.keys() & other.keys()
        if one[name] is not None and other[name] is not None
    )


def _positive(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _sha(value: Any) -> str | None:
    return value if isinstance(value, str) and _SHA.fullmatch(value) else None


def _login(user: Any) -> str | None:
    login = user.get("login") if isinstance(user, dict) else None
    return login if isinstance(login, str) else None


def _when(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _pull_target(named: Mapping[str, Any]) -> dict[str, Any] | None:
    number = _positive(named.get("number"))
    if number is None:
        return None
    # A receipt of a merge names the merge commit, not the head.
    return {"number": number, "head_sha": _sha(named.get("head_sha")), "sha": named.get("sha")}


async def _merged(
    read: _Read, login: str, target: dict[str, Any], context: ToolEffectReconciliationContext
) -> _Found:
    """The merge answer when the pull is merged by ``login`` at the head the call named."""

    repository, number = target["repository"], target["number"]
    try:
        pull = await read(f"/repos/{repository}/pulls/{number}")
    except GitHubNotFound:
        return _unknown("conflict")
    if not isinstance(pull, dict) or pull.get("merged") is not True:
        # Still open, or closed unmerged: the merge isn't there.
        return _unknown("not_found")
    head = pull.get("head")
    merged_at_head = head.get("sha") if isinstance(head, dict) else None
    if _login(pull.get("merged_by")) != login or (
        target["head_sha"] is not None and merged_at_head != target["head_sha"]
    ):
        # Merged, but by someone else or at another head: not this call's merge.
        return _unknown("conflict")
    return {
        "repository": repository,
        "number": number,
        "merged": True,
        "sha": pull.get("merge_commit_sha"),
    }


async def _updated(
    read: _Read, login: str, target: dict[str, Any], context: ToolEffectReconciliationContext
) -> _Found:
    """The update answer when the pull's head has a merge commit on the head the call named,
    by ``login``, as GitHub writes the base into the branch."""

    repository, number, before = target["repository"], target["number"], target["head_sha"]
    if before is None:
        return _unknown("conflict")
    try:
        pull = await read(f"/repos/{repository}/pulls/{number}")
    except GitHubNotFound:
        return _unknown("conflict")
    head = pull.get("head") if isinstance(pull, dict) else None
    now = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(now, str) or now == before:
        # GitHub merges the base in shortly after it accepts the update: ask again later.
        return ToolEffectReconciliationResult(
            outcome="not_found", observation="outcome_unknown", retryable=True
        )
    try:
        compared = await read(f"/repos/{repository}/compare/{before}...{now}")
    except GitHubNotFound:
        # The head the call named is gone from the branch, as after a force push.
        return _unknown("not_found")
    commits = compared.get("commits") if isinstance(compared, dict) else None
    commits = commits if isinstance(commits, list) else []
    for commit in commits:
        parents = commit.get("parents") if isinstance(commit, dict) else None
        if (
            isinstance(parents, list)
            and len(parents) == 2
            and isinstance(parents[0], dict)
            and parents[0].get("sha") == before
            and _login(commit.get("author")) == login
        ):
            return {
                "repository": repository,
                "number": number,
                "head_sha": before,
                "accepted": True,
            }
    total = compared.get("total_commits") if isinstance(compared, dict) else None
    if type(total) is int and total > len(commits):
        raise WriteLookupIncomplete(
            f"GitHub listed {len(commits)} of the {total} commits since {before}, and the merge "
            "may be among the rest. Submit a receipt, or check the branch by hand."
        )
    return _unknown("not_found")


def _run_target(named: Mapping[str, Any]) -> dict[str, Any] | None:
    run_id = _positive(named.get("run_id"))
    if run_id is None:
        return None
    return {"run_id": run_id, "head_sha": _sha(named.get("head_sha"))}


async def _rerun(
    read: _Read, login: str, target: dict[str, Any], context: ToolEffectReconciliationContext
) -> _Found:
    """The rerun answer when an attempt of the run was started by ``login`` at or after the
    call's dispatch time.

    Nothing GitHub keeps names the call, so the time tells this call's attempt from an earlier
    one. The two clocks may differ, but GitHub refuses to rerun a run that hasn't finished, so
    an earlier rerun by the same login ended before this call could rerun it: mistaking it for
    this one would take GitHub's clock running ahead of ours by that attempt's whole run.
    Without a dispatch time nothing tells them apart, and the lookup is ``unsupported``. The
    runtime records the dispatch time from the next minor release on, so until then every
    rerun lookup is ``unsupported``.
    """

    dispatched_at = context.dispatched_at
    if dispatched_at is None:
        return _unknown("unsupported")
    repository, run_id = target["repository"], target["run_id"]
    run_path = f"/repos/{repository}/actions/runs/{run_id}"
    try:
        run = await read(run_path)
    except GitHubNotFound:
        return _unknown("conflict")
    ran_on = run.get("head_sha") if isinstance(run, dict) else None
    if target["head_sha"] is not None and ran_on != target["head_sha"]:
        # The tool refuses a run of another commit before rerunning anything.
        return _unknown("conflict")
    latest = _positive(run.get("run_attempt") if isinstance(run, dict) else None) or 1
    for attempt in range(latest, _FIRST_RERUN_ATTEMPT - 1, -1):
        seen = await read(f"{run_path}/attempts/{attempt}")
        started = _when(seen.get("run_started_at") if isinstance(seen, dict) else None)
        # GitHub gives whole seconds; ours has microseconds, so compare at GitHub's precision
        # or an attempt started in the same second as the dispatch would read as earlier.
        if started is None or started < dispatched_at.replace(microsecond=0):
            break
        if _login(seen.get("triggering_actor")) == login:
            return {
                "repository": repository,
                "run_id": run_id,
                "head_sha": target["head_sha"],
                "rerun": True,
            }
    return _unknown("not_found")


_KINDS: dict[str, _Kind] = {
    MERGE_PULL: _Kind(
        "cayu.github.merge_pull",
        {
            "repository": {"type": "string"},
            "number": {"type": "integer"},
            "merged": {"const": True},
            "sha": {"type": ["string", "null"]},
        },
        _pull_target,
        _merged,
        lambda found: f"{found['repository']}/pulls/{found['number']}/merge",
    ),
    UPDATE_BRANCH: _Kind(
        "cayu.github.update_branch",
        {
            "repository": {"type": "string"},
            "number": {"type": "integer"},
            "head_sha": {"type": "string"},
            "accepted": {"const": True},
        },
        _pull_target,
        _updated,
        lambda found: f"{found['repository']}/pulls/{found['number']}/update/{found['head_sha']}",
    ),
    RERUN_FAILED_JOBS: _Kind(
        "cayu.github.rerun_failed_jobs",
        {
            "repository": {"type": "string"},
            "run_id": {"type": "integer"},
            "head_sha": {"type": ["string", "null"]},
            "rerun": {"const": True},
        },
        _run_target,
        _rerun,
        lambda found: f"{found['repository']}/actions/runs/{found['run_id']}/rerun",
    ),
}
