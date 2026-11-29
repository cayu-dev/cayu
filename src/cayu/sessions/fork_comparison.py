"""Compare the forks of one source session, side by side, from durable records.

`compare_session_forks` reads the session store: the source session, its direct forks
(child sessions whose `session.forked` event names it as `source_session_id`), and each
fork's own events. Given a task store, it also reads the verifier decisions of the
verified tasks each session ran. It needs no live workspace or provider, so it answers the
same in any process. It reports each fork's facts and never ranks them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from cayu.budgets.pricing import PriceBook
from cayu.events import EventType
from cayu.sessions._rollup import RollupGroup, _session_group, session_facts
from cayu.sessions.event_queries import EventOrder, EventQuery
from cayu.sessions.queries import SessionOrder, SessionQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
from cayu.tasks.contracts import CompletionVerdict
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.store import TaskStore
from cayu.workspaces.revisions import WorkspaceForkLineage, WorkspacePathRevisionDelta

#: The most forks one comparison reports.
MAX_COMPARED_FORKS = 200
#: The most child sessions read while looking for forks; past it the result is incomplete.
MAX_SCANNED_CHILDREN = 2000
#: The most workspace mutation windows read per fork; past it the delta is incomplete.
MAX_WORKSPACE_WINDOWS = 2000
#: The most changed paths listed per fork.
MAX_LISTED_PATHS = 100
#: The most verified tasks read per session; past it the verification is truncated.
MAX_VERIFIED_TASKS = 20

_PAGE = 200
_COMPLETE_DELTAS = frozenset({"changed", "no_change"})
_CONFIG = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ForkWorkspaceDelta(BaseModel):
    """The workspace paths a fork's own tool calls were recorded changing.

    Built from the fork's `workspace.mutation.recorded` events. ``status`` is
    ``recorded`` when every window recorded a complete delta, ``none_recorded`` when the
    fork has no workspace mutation evidence (it changed nothing through a mutating tool,
    or its workspace isn't observed), and ``incomplete`` when some window's evidence was
    unsupported, failed, partial or truncated, kept its paths in a manifest artifact this
    store-only read doesn't open, or there were more windows than are read.
    ``paths`` gives each path's last recorded change, path-ordered, up to
    `MAX_LISTED_PATHS`; ``total_paths`` counts the distinct paths recorded.
    ``exclusive_attribution`` is true only when every window attributed its change to the
    fork's tool alone; otherwise another writer, such as a sibling fork sharing the
    workspace, may account for some of it.
    """

    model_config = _CONFIG

    status: Literal["recorded", "none_recorded", "incomplete"]
    windows: StrictInt = Field(ge=0)
    incomplete_windows: StrictInt = Field(ge=0)
    exclusive_attribution: StrictBool
    paths: tuple[WorkspacePathRevisionDelta, ...] = ()
    total_paths: StrictInt = Field(ge=0)
    truncated: StrictBool = False


class ForkTaskVerification(BaseModel):
    """The verifier's decision on the latest work attempt of one verified task."""

    model_config = _CONFIG

    task_id: str
    attempt_id: str
    decision_id: str
    verdict: CompletionVerdict
    verifier_id: str
    decided_at: datetime


class ForkVerification(BaseModel):
    """The verifier decisions recorded for the verified tasks a session ran.

    Read from the task store: the session's tasks with a work contract, oldest first, up
    to `MAX_VERIFIED_TASKS` (``truncated`` when there were more), and for each the
    decision on its latest attempt's proposal. ``status`` is ``recorded`` when at least
    one task has a decision, ``none_recorded`` when none has, and ``unavailable`` when no
    task store was given or it doesn't keep verified work. ``undecided_tasks`` counts the
    tasks read whose latest attempt has no decision yet.
    """

    model_config = _CONFIG

    status: Literal["recorded", "none_recorded", "unavailable"]
    decisions: tuple[ForkTaskVerification, ...] = ()
    undecided_tasks: StrictInt = Field(default=0, ge=0)
    truncated: StrictBool = False


_UNAVAILABLE = ForkVerification(status="unavailable")


class SessionForkRow(BaseModel):
    """One fork's facts, as its session record and its own events hold them.

    ``transcript_cursor`` is the fork point (``None`` for a whole-transcript fork) and
    ``workspace_lineage`` the relationship its fork record states (``None`` when the
    record states none). ``activity`` sums the fork's own model calls, usage, cost, tool
    calls and time as `cayu session rollup` does; a fork's events start at the fork, so
    nothing of the source is counted. A fork that never ran keeps the source's status and
    has no model calls. ``verification`` holds the verifier decisions of the verified
    tasks the fork ran.
    """

    model_config = _CONFIG

    session_id: str
    status: SessionStatus
    failure_code: str | None = None
    agent_name: str
    provider_name: str
    model: str
    environment_name: str | None = None
    created_at: datetime
    transcript_cursor: StrictInt | None = None
    copy_checkpoint: StrictBool | None = None
    workspace_lineage: WorkspaceForkLineage | None = None
    activity: RollupGroup
    workspace_delta: ForkWorkspaceDelta
    verification: ForkVerification = _UNAVAILABLE


class SessionForkComparison(BaseModel):
    """A source session and its direct forks, oldest fork first (creation time, then id).

    ``complete`` is false when more forks or children exist than were read.
    ``source_verification`` is the source's own verification, read as each fork's is.
    """

    model_config = _CONFIG

    source_session_id: str
    source_status: SessionStatus
    source_verification: ForkVerification = _UNAVAILABLE
    forks: tuple[SessionForkRow, ...]
    complete: StrictBool

    def with_session_ids(self, project: Callable[[str], str]) -> SessionForkComparison:
        """The same comparison with every session id passed through ``project``."""

        return self.model_copy(
            update={
                "source_session_id": project(self.source_session_id),
                "forks": tuple(
                    row.model_copy(update={"session_id": project(row.session_id)})
                    for row in self.forks
                ),
            }
        )


async def compare_session_forks(
    store: SessionStore,
    source_session_id: str,
    *,
    pricing: PriceBook | None = None,
    limit: int = 50,
    task_store: TaskStore | None = None,
) -> SessionForkComparison:
    """Compare up to ``limit`` direct forks of ``source_session_id``.

    Forks of forks are not included; compare them from their own source. ``pricing``
    prices each model call on its own date; without it ``activity.cost`` is empty.
    ``task_store`` supplies verifier decisions; without it each ``verification`` is
    ``unavailable``. Raises `KeyError` when the source session does not exist.
    """

    if type(limit) is not int or not 1 <= limit <= MAX_COMPARED_FORKS:
        raise ValueError(f"limit must be between 1 and {MAX_COMPARED_FORKS}.")
    source = await store.load(source_session_id)
    if source is None:
        raise KeyError(f"Session not found: {source_session_id}")
    forks, complete = await _direct_forks(store, source.id, limit)
    rows = [
        await _fork_row(store, session, record, pricing, task_store) for session, record in forks
    ]
    return SessionForkComparison(
        source_session_id=source.id,
        source_status=source.status,
        source_verification=await _verification(task_store, source.id),
        forks=tuple(rows),
        complete=complete,
    )


async def _direct_forks(
    store: SessionStore, source_id: str, limit: int
) -> tuple[list[tuple[Session, Mapping[str, Any]]], bool]:
    found: list[tuple[Session, Mapping[str, Any]]] = []
    cursor: str | None = None
    scanned = 0
    complete = True
    while complete:
        page = await store.list_sessions(
            SessionQuery(
                parent_session_id=source_id,
                cursor=cursor,
                limit=_PAGE,
                order_by=SessionOrder.CREATED_AT_ASC,
            )
        )
        for child in page.sessions:
            if scanned >= MAX_SCANNED_CHILDREN or len(found) > limit:
                complete = False
                break
            scanned += 1
            forked = await store.query_events(
                EventQuery(session_id=child.id, event_types=(EventType.SESSION_FORKED,), limit=1)
            )
            if forked and forked[0].event.payload.get("source_session_id") == source_id:
                found.append((child, forked[0].event.payload))
        cursor = page.next_cursor
        if cursor is None:
            break
    found.sort(key=lambda item: (item[0].created_at, item[0].id))
    return found[:limit], complete and len(found) <= limit


async def _fork_row(
    store: SessionStore,
    session: Session,
    record: Mapping[str, Any],
    pricing: PriceBook | None,
    task_store: TaskStore | None,
) -> SessionForkRow:
    facts = await session_facts(store, session.id, pricing=pricing)
    cursor = record.get("transcript_cursor")
    copy_checkpoint = record.get("copy_checkpoint")
    return SessionForkRow(
        session_id=session.id,
        status=session.status,
        failure_code=await _failure_code(store, session),
        agent_name=session.agent_name,
        provider_name=session.provider_name,
        model=session.model,
        environment_name=session.environment_name,
        created_at=session.created_at,
        transcript_cursor=cursor if type(cursor) is int else None,
        copy_checkpoint=copy_checkpoint if type(copy_checkpoint) is bool else None,
        workspace_lineage=_lineage(record.get("workspace_lineage")),
        activity=_session_group(session.agent_name, session, facts),
        workspace_delta=await _workspace_delta(store, session.id),
        verification=await _verification(task_store, session.id),
    )


async def _verification(task_store: TaskStore | None, session_id: str) -> ForkVerification:
    if task_store is None or task_store.supports_verified_work_contracts is not True:
        return _UNAVAILABLE
    tasks = await task_store.list_tasks(
        TaskQuery(
            session_id=session_id,
            has_work_contract=True,
            order_by=TaskOrder.CREATED_AT_ASC,
            limit=MAX_VERIFIED_TASKS + 1,
        )
    )
    read = tasks[:MAX_VERIFIED_TASKS]
    decisions: list[ForkTaskVerification] = []
    try:
        for task in read:
            admission = await task_store.load_latest_work_attempt_admission(task.id)
            if admission is None:
                continue
            proposal = await task_store.load_completion_proposal_for_attempt(admission.attempt_id)
            if proposal is None:
                continue
            decision = await task_store.load_completion_decision_for_proposal(proposal.proposal_id)
            if decision is None:
                continue
            decisions.append(
                ForkTaskVerification(
                    task_id=task.id,
                    attempt_id=decision.attempt_id,
                    decision_id=decision.decision_id,
                    verdict=decision.verdict,
                    verifier_id=decision.verifier.verifier_id,
                    decided_at=decision.decided_at,
                )
            )
    except NotImplementedError:
        return _UNAVAILABLE
    return ForkVerification(
        status="recorded" if decisions else "none_recorded",
        decisions=tuple(decisions),
        undecided_tasks=len(read) - len(decisions),
        truncated=len(tasks) > MAX_VERIFIED_TASKS,
    )


async def _failure_code(store: SessionStore, session: Session) -> str | None:
    if session.status is not SessionStatus.FAILED:
        return None
    failed = await store.query_events(
        EventQuery(
            session_id=session.id,
            event_types=(EventType.SESSION_FAILED,),
            order_by=EventOrder.SEQUENCE_DESC,
            limit=1,
        )
    )
    code = failed[0].event.payload.get("failure_code") if failed else None
    return code if type(code) is str else None


def _lineage(value: object) -> WorkspaceForkLineage | None:
    try:
        return None if value is None else WorkspaceForkLineage.model_validate(value)
    except ValidationError:
        return None


async def _workspace_delta(store: SessionStore, session_id: str) -> ForkWorkspaceDelta:
    payloads: list[Mapping[str, Any]] = []
    after: int | None = None
    more = False
    while len(payloads) <= MAX_WORKSPACE_WINDOWS:
        page = await store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=(EventType.WORKSPACE_MUTATION_RECORDED,),
                after_sequence=after,
                limit=min(_PAGE, MAX_WORKSPACE_WINDOWS - len(payloads) + 1),
            )
        )
        payloads.extend(record.event.payload for record in page)
        if len(page) < _PAGE:
            break
        after = page[-1].sequence
    if len(payloads) > MAX_WORKSPACE_WINDOWS:
        payloads, more = payloads[:MAX_WORKSPACE_WINDOWS], True
    return workspace_delta_from_payloads(payloads, more_windows=more)


def workspace_delta_from_payloads(
    payloads: list[Mapping[str, Any]], *, more_windows: bool = False
) -> ForkWorkspaceDelta:
    """Merge `workspace.mutation.recorded` payloads, oldest first, into one delta."""

    changes: dict[str, WorkspacePathRevisionDelta] = {}
    incomplete = 0
    exclusive = True
    for payload in payloads:
        attribution = payload.get("attribution")
        if not isinstance(attribution, Mapping) or (
            attribution.get("confidence") != "exclusive_tool"
        ):
            exclusive = False
        try:
            paths = [
                WorkspacePathRevisionDelta.model_validate(item)
                for item in payload.get("paths") or ()
            ]
        except (TypeError, ValidationError):
            paths = []
            incomplete += 1
        else:
            # A window whose paths went to a manifest artifact lists fewer inline than it
            # counted; this read has only the session store, so it can't list the rest.
            total = payload.get("total_paths")
            if (
                payload.get("status") not in _COMPLETE_DELTAS
                or payload.get("manifest_artifact_id") is not None
                or (type(total) is int and total > len(paths))
            ):
                incomplete += 1
        for change in paths:
            changes[change.path] = change
    if not payloads:
        status = "none_recorded"
    elif incomplete or more_windows:
        status = "incomplete"
    else:
        status = "recorded"
    listed = tuple(changes[path] for path in sorted(changes)[:MAX_LISTED_PATHS])
    return ForkWorkspaceDelta(
        status=status,
        windows=len(payloads),
        incomplete_windows=incomplete,
        exclusive_attribution=bool(payloads) and exclusive,
        paths=listed,
        total_paths=len(changes),
        truncated=len(changes) > len(listed),
    )
