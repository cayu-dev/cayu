"""Reusable standing-agent registration, enqueueing, and worker handler.

Maps ``(scope, agent_name, thread_key)`` to one stable canonical session and
concurrency key. Thread order is the already-elected prefix followed by the
earliest visible unstarted task across the retained scoped thread.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import asdict, astuple, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    require_durable_clean_nonblank,
)
from cayu.resource_access import (
    _runtime_owned_store_access,
    current_binding,
    current_execution_labels,
)
from cayu.runtime._delivery_outcome import _CompletedDeliveryProof
from cayu.runtime._first_delivery import _FirstDeliveryPin
from cayu.runtime._settled_delivery import _SettledDeliveryPin
from cayu.sessions.invocation import SessionInvocationBinding
from cayu.sessions.records import SessionStatus
from cayu.standing_deployment import (
    StandingDeployment,
    _EnrollmentUnavailable,
    _load_session_no_write,
    _PredecessorMoved,
    _prepare_deployment,
    _publish_enrollment,
    _verified_answer,
)
from cayu.tasks._managed_delivery import (
    _delivery_step_name,
    _managed_delivery_task_input,
    _ManagedDeliveryScope,
    _ManagedDeliveryStatus,
    _run_managed_text_delivery,
)
from cayu.tasks.creation import TaskCreate
from cayu.tasks.operations import TaskCreationOperation
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.steps import TaskSteps
from cayu.tasks.types import TaskCreationDefaults, TaskTypeSpec
from cayu.tasks.worker import (
    TaskDeferred,
    TaskHandler,
    _task_store_unavailable,
    complete_managed_task,
    fail_managed_task,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.tasks.steps import TaskStepStore
    from cayu.tasks.store import TaskStore

__all__ = [
    "StandingAgent",
    "StandingDeliveryError",
    "StandingDeployment",
    "StandingEventOutcome",
    "StandingEventStatus",
    "StandingInputError",
    "StandingScope",
    "StandingSessionConflictError",
    "register_standing_agent",
    "register_standing_deployment",
    "standing_concurrency_key",
    "standing_event_key",
    "standing_session_id",
    "standing_task_id",
]

_LOGGER = logging.getLogger(__name__)
_EVENT_SCHEMA = "cayu.standing-agent-event.v1"
_PIN_SCHEMA = "cayu.standing-pin.v1"
_RESULT_SCHEMA = "cayu.standing-event-result.v1"
_PIN_FIELDS = ("event_key", "session_id", "agent_name", "intent_sha256")
_PIN_FIRST_KEYS = frozenset({"schema", "kind", *_PIN_FIELDS})
_PIN_SETTLED_KEYS = _PIN_FIRST_KEYS | {"session_instance_id", "expected_run_epoch", "previous"}
_EVENT_PROPS: dict[str, Any] = {
    "schema": {"const": _EVENT_SCHEMA},
    "agent_name": {"type": "string", "minLength": 1},
    "thread_key": {"type": "string", "minLength": 1},
    "thread_digest": {"type": "string", "pattern": "^[0-9a-f]{32}$"},
    "event_id": {"type": "string", "minLength": 1},
    "event_key": {"type": "string", "minLength": 1},
    "session_id": {"type": "string", "minLength": 1},
    "text": {"type": "string"},
    "intent_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
}


class StandingDeliveryError(RuntimeError):
    """Standing-agent delivery ownership, ordering, or state error."""


class StandingInputError(ValueError):
    """Invalid standing scope, event payload, or tampered task input."""


class StandingSessionConflictError(StandingDeliveryError):
    """Target session already exists, disappeared, or drifted from predecessor."""


class StandingEventStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    ADMITTED = "admitted"
    DEFERRED = "deferred"
    SUPERSEDED = "superseded"
    UNKNOWN = "unknown"


def _clean(value: object, name: str) -> str:
    if type(value) is not str:
        raise StandingInputError(f"{name} must be a string.")
    try:
        return require_durable_clean_nonblank(value, name)
    except (TypeError, ValueError) as exc:
        raise StandingInputError(f"{name} must be a clean nonblank string.") from exc


def _digest(tag: str, *parts: object) -> str:
    return sha256(canonical_durable_json_bytes([tag, *parts], tag)).hexdigest()


@dataclass(frozen=True, slots=True)
class StandingScope:
    """Explicit store, caller, and access namespaces; no implicit defaults."""

    task_store_namespace: str
    session_store_namespace: str
    caller_scope: str
    access_scope: str

    def __post_init__(self) -> None:
        for name, val in zip(self.__slots__, astuple(self), strict=True):
            _clean(val, name)

    def _json_parts(self) -> list[str]:
        return list(astuple(self))


@dataclass(frozen=True, slots=True)
class StandingEventOutcome:
    """Content-free outcome safe for task results, logs, and callbacks."""

    status: StandingEventStatus
    agent_name: str
    thread_key: str
    event_id: str
    session_id: str
    elected: bool
    kind: str | None = None
    session_instance_id: str | None = None
    interaction_id: str | None = None
    admitted_run_epoch: int | None = None
    released_run_epoch: int | None = None
    completion_event_id: str | None = None
    reason: str | None = None

    def to_result_dict(self) -> dict[str, Any]:
        return {"schema": _RESULT_SCHEMA, **asdict(self), "status": self.status.value}


def _shash(tag: str, scope: object, agent: object, *extra: str) -> str:
    if type(scope) is not StandingScope:
        raise StandingInputError("scope must be an exact StandingScope.")
    return _digest(tag, scope._json_parts(), _clean(agent, "agent_name"), *extra)


def standing_session_id(scope: StandingScope, agent_name: str, thread_key: str) -> str:
    t = _clean(thread_key, "thread_key")
    return f"standing-{_shash('cayu.standing.session.v1', scope, agent_name, t)[:32]}"


def standing_concurrency_key(scope: StandingScope, agent_name: str, thread_key: str) -> str:
    p = _shash("cayu.standing.scope.v1", scope, agent_name)[:16]
    t = _shash("cayu.standing.thread.v1", scope, agent_name, _clean(thread_key, "thread_key"))[:32]
    return f"standing-{p}-{t}"


def standing_task_id(scope: StandingScope, agent_name: str, event_id: str) -> str:
    e = _clean(event_id, "event_id")
    return f"standing-ev-{_shash('cayu.standing.task.v1', scope, agent_name, e)[:32]}"


def standing_event_key(scope: StandingScope, agent_name: str, event_id: str) -> str:
    e = _clean(event_id, "event_id")
    return f"standing-key-{_shash('cayu.standing.event.v1', scope, agent_name, e)[:32]}"


def _event_payload(
    scope: StandingScope, agent: str, thread_key: object, event_id: object, text: object
) -> dict[str, Any]:
    thread, ev_id = _clean(thread_key, "thread_key"), _clean(event_id, "event_id")
    if type(text) is not str:
        raise StandingInputError("text must be a string.")
    return {
        "schema": _EVENT_SCHEMA,
        "agent_name": agent,
        "thread_key": thread,
        "thread_digest": _shash("cayu.standing.thread.v1", scope, agent, thread)[:32],
        "event_id": ev_id,
        "event_key": standing_event_key(scope, agent, ev_id),
        "session_id": standing_session_id(scope, agent, thread),
        "text": text,
        "intent_sha256": _shash("cayu.standing.intent.v1", scope, agent, thread, ev_id, text),
    }


def _inst_epoch(inst: object, epoch: object) -> tuple[str, int] | None:
    if (
        type(inst) is not str
        or type(epoch) is not int
        or not 1 <= epoch <= MAX_DURABLE_JSON_INTEGER
    ):
        return None
    try:
        SessionInvocationBinding.validate_session_instance_id(inst)
    except (TypeError, ValueError):
        return None
    return inst, epoch


def _proof(record: Any, sid: str) -> _CompletedDeliveryProof | None:
    if type(record) is not dict or record.get("session_id") != sid:
        return None
    pair = _inst_epoch(record.get("session_instance_id"), record.get("released_run_epoch"))
    admitted = record.get("admitted_run_epoch")
    interaction, completion = record.get("interaction_id"), record.get("completion_event_id")
    if (
        pair is None
        or type(interaction) is not str
        or not interaction
        or type(completion) is not str
        or not completion
    ):
        return None
    proof = _CompletedDeliveryProof(sid, pair[0], interaction, admitted, pair[1], completion)
    return proof if proof.valid_epochs() else None


def _pin_from_record(rec: Any, ev: dict[str, Any]) -> _FirstDeliveryPin | _SettledDeliveryPin:
    if (
        type(rec) is not dict
        or rec.get("schema") != _PIN_SCHEMA
        or any(rec.get(k) != ev[k] for k in _PIN_FIELDS)
    ):
        raise StandingDeliveryError("Frozen standing pin record is corrupted or mismatched.")
    kind, sid, agent, text = rec.get("kind"), ev["session_id"], ev["agent_name"], ev["text"]
    if kind == "first" and set(rec) == _PIN_FIRST_KEYS:
        return _FirstDeliveryPin(session_id=sid, agent_name=agent, text=text)
    if kind == "settled" and set(rec) == _PIN_SETTLED_KEYS:
        pair = _inst_epoch(rec.get("session_instance_id"), rec.get("expected_run_epoch"))
        previous = _proof(rec.get("previous"), sid)
        if (
            pair is not None
            and previous is not None
            and pair[0] == previous.session_instance_id
            and pair[1] >= previous.released_run_epoch
        ):
            return _SettledDeliveryPin(
                session_id=sid,
                session_instance_id=pair[0],
                expected_run_epoch=pair[1],
                agent_name=agent,
                text=text,
            )
    raise StandingDeliveryError("Frozen standing pin record has invalid kind or target.")


def _validate_live(
    live: Task,
    claimed: Task,
    wid: str,
    scope: StandingScope,
    agent: str,
    task_type: str,
    now: datetime,
) -> dict[str, Any]:
    if current_binding() != live.invocation.resource_access:
        raise ResourceAccessDenied()
    expired = live.lease_expires_at is None or live.lease_expires_at <= now
    live_claim = (live.id, live.status, live.worker_id, live.claim_generation)
    want_claim = (claimed.id, TaskStatus.CLAIMED, wid, claimed.claim_generation)
    if (
        live_claim != want_claim
        or live.claim_generation < 1
        or expired
        or live.status_reason == "cancellation_requested"
    ):
        raise StandingDeliveryError("Standing handler lost its exact live task claim.")
    if not live.restartable or any(
        (
            live.session_id,
            live.parent_task_id,
            live.interrupted_handoff_id,
            live.retry_series,
            live.schedule,
            live.work_contract,
        )
    ):
        raise StandingInputError(
            "Standing events require unattached, unscheduled restartable root tasks."
        )
    if (live.type, live.assigned_agent_name, live.input) != (task_type, agent, claimed.input):
        raise StandingInputError("Standing task metadata drifted from declared contract.")
    raw = live.input
    if type(raw) is not dict or raw.get("schema") != _EVENT_SCHEMA:
        raise StandingInputError("Standing task input has invalid schema.")
    ev = _event_payload(scope, agent, raw.get("thread_key"), raw.get("event_id"), raw.get("text"))
    tid = standing_task_id(scope, agent, ev["event_id"])
    ckey = standing_concurrency_key(scope, agent, ev["thread_key"])
    if raw != ev or live.id != tid or live.concurrency_key != ckey:
        raise StandingInputError("Standing task identifiers conflict with scoped input.")
    return ev


async def _lease_now(task_store: TaskStore) -> datetime:
    return await task_store.lease_clock() if task_store.supports_lease_clock else datetime.now(UTC)


async def _scan_thread_order(
    store: TaskStore,
    step_store: TaskStepStore,
    live: Task,
    scope: StandingScope,
    managed_scope: _ManagedDeliveryScope,
    agent: str,
    task_type: str,
    sid: str,
) -> tuple[str | None, _CompletedDeliveryProof | None]:
    target, binding, offset, seen_live = (live.created_at, live.id), current_binding(), 0, False
    highest: _CompletedDeliveryProof | None = None
    pending_blocker, proof_blk = None, None
    while True:
        query = TaskQuery(type=task_type, order_by=TaskOrder.CREATED_AT_ASC, offset=offset)
        page = await store.list_tasks(query)
        for other in page:
            if other.id == live.id:
                seen_live = True
                continue
            # Once blocked, only prove the live row still exists in this scan.
            if pending_blocker or other.concurrency_key != live.concurrency_key:
                continue
            if other.status is TaskStatus.COMPLETED:
                res = other.result
                ok = type(res) is dict and (
                    res.get("schema"),
                    res.get("status"),
                    res.get("session_id"),
                ) == (_RESULT_SCHEMA, StandingEventStatus.COMPLETED.value, sid)
                proof = _proof(res, sid) if ok else None
                if proof is None:
                    proof_blk = proof_blk or "unresolved_predecessor_proof"
                elif (
                    highest is not None and highest.session_instance_id != proof.session_instance_id
                ):
                    raise StandingSessionConflictError("Inconsistent standing session instances.")
                elif highest is None or proof.released_run_epoch > highest.released_run_epoch:
                    highest = proof
                elif proof.released_run_epoch == highest.released_run_epoch and proof != highest:
                    proof_blk = proof_blk or "unresolved_predecessor_proof"
                continue
            raw = other.input if type(other.input) is dict else {}
            ev_id, ev_key = raw.get("event_id"), raw.get("event_key")
            try:
                want_key = standing_event_key(scope, agent, ev_id) if type(ev_id) is str else None
            except StandingInputError:
                want_key = None
            if type(ev_key) is not str or ev_key != want_key:
                pending_blocker = "ambiguous_thread_event"
                continue
            step = _delivery_step_name(
                scope=managed_scope, binding=binding, task=other, event_key=ev_key
            )
            if await TaskSteps(step_store, other.id).claim(step) is not None:
                pending_blocker = f"elected_event_{other.status.value}"
            elif (other.created_at, other.id) < target:
                pending_blocker = f"earlier_event_{other.status.value}"
        if seen_live and pending_blocker:
            return pending_blocker, None
        if len(page) < query.limit:
            break
        offset += len(page)
    if not seen_live:
        raise StandingDeliveryError("Claimed standing task disappeared from order scan.")
    if blk := (pending_blocker or proof_blk):
        return blk, None
    return None, highest


@dataclass(slots=True)
class _PinEvidence:
    """Evidence from the same saved generation as the returned delivery pin."""

    previous: _CompletedDeliveryProof | None = None
    replay: bool = False


def _pin_step(live: Task, ev: dict[str, Any], scope: StandingScope, generation: int) -> str:
    b = current_binding()
    bkey = None if b is None else [b.authority, b.subject, b.admitted_json]
    sh = _digest(
        "cayu.standing.pin-step.v1",
        scope._json_parts(),
        bkey,
        live.id,
        live.invocation.root_invocation_id,
        ev["event_key"],
    )
    return f"cayu:standing:pin:{sh[:32]}:g{generation}"


async def _elected_pin(
    step_store: TaskStepStore,
    live: Task,
    ev: dict[str, Any],
    scope: StandingScope,
    managed_scope: _ManagedDeliveryScope,
) -> _FirstDeliveryPin | _SettledDeliveryPin | None:
    steps = TaskSteps(step_store, live.id)
    delivery_step = _delivery_step_name(
        scope=managed_scope, binding=current_binding(), task=live, event_key=ev["event_key"]
    )
    if (claim := await steps.claim(delivery_step)) is not None:
        data = claim.data
        gen = data.get("generation") if type(data) is dict else None
        if (
            type(data) is not dict
            or type(gen) is not int
            or gen < 1
            or (saved := await steps.load(key := _pin_step(live, ev, scope, gen))) is None
            or saved.task_id != live.id
            or saved.step != key
            or type(saved.result) is not dict
            or saved.result.get("kind") != data.get("kind")
        ):
            raise StandingDeliveryError("Elected standing pin record is missing or mismatched.")
        pin = _pin_from_record(saved.result, ev)
        if data.get("intent") != pin.intent_sha256:
            raise StandingDeliveryError("Elected standing pin record is missing or mismatched.")
        return pin
    return None


async def _prepare_pin(
    app: CayuApp,
    task_store: TaskStore,
    step_store: TaskStepStore,
    live: Task,
    worker_id: str,
    ev: dict[str, Any],
    scope: StandingScope,
    managed_scope: _ManagedDeliveryScope,
    task_type: str,
    *,
    evidence: _PinEvidence | None = None,
) -> tuple[_FirstDeliveryPin | _SettledDeliveryPin | None, str | None]:
    if (pin := await _elected_pin(step_store, live, ev, scope, managed_scope)) is not None:
        if evidence is not None:
            evidence.replay = True
        return pin, None
    reason, pred = await _scan_thread_order(
        task_store,
        step_store,
        live,
        scope,
        managed_scope,
        ev["agent_name"],
        task_type,
        ev["session_id"],
    )
    if reason is not None:
        return None, reason
    snapshot = await _load_session_no_write(app, ev["session_id"])
    session, checkpoint = snapshot if snapshot is not None else (None, None)
    rec: dict[str, Any] = {"schema": _PIN_SCHEMA, **{k: ev[k] for k in _PIN_FIELDS}}
    if pred is None:
        if session is not None:
            raise StandingSessionConflictError("Canonical standing session already exists.")
        rec["kind"] = "first"
    else:
        pred_inst, pred_epoch = pred.session_instance_id, pred.released_run_epoch
        if (
            session is None
            or session.instance_id != pred_inst
            or session.agent_name != ev["agent_name"]
        ):
            raise StandingSessionConflictError(
                "Standing session missing or drifted from predecessor."
            )
        if session.status is not SessionStatus.COMPLETED:
            return None, f"session_{session.status.value}"
        async with _runtime_owned_store_access():
            pending = await app.session_store.query_pending_actions_for_sessions([ev["session_id"]])
        if pending.actions or pending.issues:
            return None, "session_pending_action"
        if session.run_epoch < pred_epoch:
            raise StandingSessionConflictError(
                "Standing session epoch regressed behind predecessor."
            )
        if pred_epoch != pred.admitted_run_epoch + 1:
            origin = pred.original_admission(checkpoint)
            if origin is None or not await _verified_answer(
                app, session, checkpoint, pred, origin.active_profile
            ):
                return None, "unresolved_predecessor_proof"
        rec |= {
            "kind": "settled",
            "previous": asdict(pred),
            "session_instance_id": session.instance_id,
            "expected_run_epoch": session.run_epoch,
        }
    refreshed = await task_store.load_task(live.id)
    if refreshed is None:
        raise StandingDeliveryError("Standing task disappeared before pin freeze.")
    _validate_live(
        refreshed, live, worker_id, scope, ev["agent_name"], task_type, await _lease_now(task_store)
    )
    saved = await TaskSteps(step_store, live.id).save(
        _pin_step(live, ev, scope, live.claim_generation), rec
    )
    pin = _pin_from_record(saved.result, ev)
    if evidence is not None and isinstance(pin, _SettledDeliveryPin):
        evidence.previous = _proof(saved.result["previous"], pin.session_id)
    return pin, None


def _outcome(
    status: StandingEventStatus, ev: dict[str, Any], delivery: Any = None, reason: str | None = None
) -> StandingEventOutcome:
    c = None if delivery is None else delivery.completion
    terminal = c or getattr(delivery, "failure", None)
    return StandingEventOutcome(
        status=status,
        agent_name=ev["agent_name"],
        thread_key=ev["thread_key"],
        event_id=ev["event_id"],
        session_id=ev["session_id"],
        elected=bool(delivery and delivery.elected),
        kind=None if delivery is None else delivery.kind.value,
        session_instance_id=None if terminal is None else terminal.session_instance_id,
        interaction_id=c.interaction_id if c else getattr(delivery, "interaction_id", None),
        admitted_run_epoch=(
            c.admitted_run_epoch if c else getattr(delivery, "admitted_run_epoch", None)
        ),
        released_run_epoch=None if terminal is None else terminal.released_run_epoch,
        completion_event_id=None if c is None else c.completion_event_id,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class StandingAgent:
    """Registered standing-agent contract, enqueue helper, and worker handler."""

    agent_name: str
    scope: StandingScope
    task_type: TaskTypeSpec
    defer_seconds: float
    query: TaskQuery
    handler: TaskHandler

    def session_id(self, thread_key: str) -> str:
        return standing_session_id(self.scope, self.agent_name, thread_key)

    def concurrency_key(self, thread_key: str) -> str:
        return standing_concurrency_key(self.scope, self.agent_name, thread_key)

    def task_id(self, event_id: str) -> str:
        return standing_task_id(self.scope, self.agent_name, event_id)

    def event_key(self, event_id: str) -> str:
        return standing_event_key(self.scope, self.agent_name, event_id)

    def task_input(self, *, thread_key: str, event_id: str, text: str) -> dict[str, Any]:
        return _event_payload(self.scope, self.agent_name, thread_key, event_id, text)

    def build_operation(
        self, *, thread_key: str, event_id: str, text: str
    ) -> tuple[TaskCreate, TaskCreationOperation]:
        payload = self.task_input(thread_key=thread_key, event_id=event_id, text=text)
        tid = self.task_id(payload["event_id"])
        req = TaskCreate(
            task_id=tid,
            type=self.task_type.name,
            assigned_agent_name=self.agent_name,
            input=payload,
        )
        return req, TaskCreationOperation(operation_id=f"op-{tid}", declaration=self.task_type)

    async def enqueue(self, app: CayuApp, *, thread_key: str, event_id: str, text: str) -> Task:
        req, op = self.build_operation(thread_key=thread_key, event_id=event_id, text=text)
        return await app.create_task_operation(req, op)


def register_standing_deployment(
    app: CayuApp,
    agent_name: str,
    *,
    scope: StandingScope,
    deployment: StandingDeployment,
) -> None:
    """Install the host's reviewed build before registering any handlers for this scope.

    Configure each worker from thread creation onward. Never infer approval from
    task input or from the worker's local catalogue.
    """
    name = _clean(agent_name, "agent_name")
    if type(scope) is not StandingScope:
        raise StandingInputError("scope must be an exact StandingScope.")
    if type(deployment) is not StandingDeployment:
        raise StandingInputError("Expected a host deployment.")
    app.get_agent(name)
    registry = app._agent_registry
    key = (name, scope)
    if key in registry.standing_defaults or key in registry.standing_registrations:
        raise StandingInputError("Install a deployment once, before registering standing handlers.")
    registry.standing_defaults[key] = deployment


def register_standing_agent(
    app: CayuApp,
    agent_name: str,
    *,
    scope: StandingScope,
    defer_seconds: float,
    deployment: StandingDeployment | Literal["strict"] | None = None,
    task_type_name: str | None = None,
    max_restarts: int | None = None,
    on_outcome: Callable[[StandingEventOutcome], Awaitable[None] | None] | None = None,
    context: CollaborationAccessContext | None = None,
) -> StandingAgent:
    """Register a standing-agent task type and return its enqueue/handler surface.

    Omit ``deployment`` or pass None to inherit the scoped host deployment,
    falling back to native admission if none is installed. Use ``"strict"``
    to refuse tool drift before election. An explicit deployment applies only
    to this handler. Keep the same approval and lease through native commit.

    ``on_outcome`` is a repeatable best-effort observer (deduplicate by
    ``(event_id, status, completion_event_id)``); sync/async exceptions are
    logged without event content and never alter durable disposition. Choose
    ``defer_seconds`` longer than one worker cycle to avoid starving other
    threads. Terminal failed/cancelled predecessors intentionally hold later
    same-thread events until reconciled or moved to a new thread key; retain
    completed history for active threads and use consistent host clocks. To
    distinguish waits (``USER_INPUT``, ``TOOL_APPROVAL``, ``WAKE``,
    ``MANUAL_RECOVERY``), query
    ``app.session_store.query_pending_actions_for_sessions([outcome.session_id])``
    under caller access, checking ``pending.issues`` and ``action.session.id``.
    """
    if (
        deployment is not None
        and type(deployment) is not StandingDeployment
        and not (type(deployment) is str and deployment == "strict")
    ):
        raise StandingInputError("Expected a host deployment or 'strict'.")
    clean_agent = _clean(agent_name, "agent_name")
    if type(scope) is not StandingScope:
        raise StandingInputError("scope must be an exact StandingScope.")
    if context is not None:
        raise StandingInputError("Standing agent registration does not accept participant context.")
    try:
        TaskDeferred(delay_seconds=defer_seconds)
    except (TypeError, ValueError) as exc:
        raise StandingInputError("defer_seconds must be a valid positive finite duration.") from exc
    app.get_agent(clean_agent)
    key = (clean_agent, scope)
    registry = app._agent_registry
    default = registry.standing_defaults.get(key)
    if deployment is None:
        deployment = default
    elif isinstance(deployment, StandingDeployment):
        prior = registry.standing_registrations.get(key)
        if (default is not None and default is not deployment) or (
            prior is not None and prior is not deployment
        ):
            raise StandingInputError("Conflicting standing deployment.")
    # Strict controls fresh admission. A replay can still publish the winner's
    # existing stage through the host registry without granting another turn.
    publication = deployment if isinstance(deployment, StandingDeployment) else default

    tname = (
        f"cayu.standing.{_shash('cayu.standing.type.v1', scope, clean_agent)[:16]}"
        if task_type_name is None
        else _clean(task_type_name, "task_type_name")
    )
    prefix = f"standing-{_shash('cayu.standing.scope.v1', scope, clean_agent)[:16]}-"
    spec = app.register_task_type(
        TaskTypeSpec(
            name=tname,
            description=f"Standing ordered event stream for agent {clean_agent}.",
            agent_name=clean_agent,
            input_schema={
                "type": "object",
                "additionalProperties": False,
                "required": list(_EVENT_PROPS),
                "properties": _EVENT_PROPS,
            },
            creation=TaskCreationDefaults(
                concurrency_key=prefix,
                concurrency_key_input="thread_digest",
                restartable=True,
                max_restarts=max_restarts,
            ),
        )
    )
    # Membership closes default installation. A strict or native handler
    # neither selects nor replaces a sibling's explicit deployment.
    if registry.standing_registrations.get(key) is None:
        registry.standing_registrations[key] = publication
    delay = float(defer_seconds)
    managed_scope = _ManagedDeliveryScope(*astuple(scope))

    async def handler(app_: CayuApp, task: Task, worker_id: str) -> TaskDeferred | None:
        if app_ is not app:
            raise StandingDeliveryError("Standing handler requires its registered application.")
        task_store, step_store = app_.task_store, app_.task_step_store
        if task_store is None or step_store is None:
            raise StandingDeliveryError("Standing handler requires task_store and task_step_store.")
        if (live := await task_store.load_task(task.id)) is None:
            raise StandingDeliveryError("Standing task disappeared before execution.")
        ev = _validate_live(
            live, task, worker_id, scope, clean_agent, spec.name, await _lease_now(task_store)
        )
        evidence = _PinEvidence()
        pin, defer_reason = await _prepare_pin(
            app_,
            task_store,
            step_store,
            live,
            worker_id,
            ev,
            scope,
            managed_scope,
            spec.name,
            evidence=evidence,
        )
        if pin is None:
            out = _outcome(StandingEventStatus.DEFERRED, ev, reason=defer_reason)
        else:
            d_in = _managed_delivery_task_input(
                event_key=ev["event_key"], pin=pin, scope=managed_scope
            )
            async with AsyncExitStack() as stack:
                approval = None
                if not evidence.replay:
                    labels = dict(live.invocation.access_labels)
                    if current_binding() is not None and current_execution_labels() != labels:
                        raise ResourceAccessDenied()
                    try:
                        approval = await stack.enter_async_context(
                            _prepare_deployment(
                                app_,
                                deployment,
                                scope=astuple(scope),
                                event_key=ev["event_key"],
                                pin=pin,
                                previous=evidence.previous,
                                labels=labels,
                            )
                        )
                    except _PredecessorMoved:
                        # Never rescan, refreeze or elect on a different predecessor.
                        if await _elected_pin(step_store, live, ev, scope, managed_scope) != pin:
                            raise
                        evidence.replay = True
                delivery = await _run_managed_text_delivery(
                    app_,
                    task_store,
                    live,
                    worker_id,
                    scope=managed_scope,
                    delivery_input=d_in,
                    approval=approval,
                    replay_only=evidence.replay,
                    standing_turn=not evidence.replay and isinstance(pin, _SettledDeliveryPin),
                )
            if delivery.status is _ManagedDeliveryStatus.COMPLETED:
                if delivery.completion is None:
                    raise StandingDeliveryError(
                        "Completed delivery missing exact completion proof."
                    )
                claim = delivery.step_claim
                if claim is None or type(claim.data) is not dict:
                    raise StandingDeliveryError("Missing winning delivery claim.")
                try:
                    await _publish_enrollment(
                        app_,
                        publication,
                        scope=astuple(scope),
                        event_key=ev["event_key"],
                        pin=pin,
                        proof=delivery.completion,
                        stage=claim.data.get("stage"),
                    )
                except _EnrollmentUnavailable:
                    return TaskDeferred(delay_seconds=delay)
                out = _outcome(StandingEventStatus.COMPLETED, ev, delivery)
            elif delivery.status is _ManagedDeliveryStatus.FAILED:
                out = _outcome(StandingEventStatus.FAILED, ev, delivery, "interaction_failed")
            elif delivery.status is _ManagedDeliveryStatus.ADMITTED:
                out = _outcome(
                    StandingEventStatus.ADMITTED, ev, delivery, "admitted_completion_unproved"
                )
            else:
                st = (
                    StandingEventStatus.SUPERSEDED
                    if delivery.status is _ManagedDeliveryStatus.SUPERSEDED
                    else StandingEventStatus.UNKNOWN
                )
                out = _outcome(st, ev, delivery, f"standing_delivery_{st.value}")
        if on_outcome is not None:
            try:
                if inspect.isawaitable(res := on_outcome(out)):
                    await res
            except Exception as exc:
                _LOGGER.warning(
                    "Standing outcome observer failed (%s) for agent=%s task_id=%s status=%s",
                    type(exc).__name__,
                    clean_agent,
                    live.id,
                    out.status.value,
                )
        if out.status is StandingEventStatus.COMPLETED:
            result = out.to_result_dict()
            try:
                await complete_managed_task(task_store, live, worker_id, result)
            except Exception as exc:
                if not _task_store_unavailable(exc):
                    raise
                # Only a live claim can defer. Replay reads the saved election.
                return TaskDeferred(delay_seconds=delay)
            return None
        if out.status in {StandingEventStatus.DEFERRED, StandingEventStatus.ADMITTED}:
            return TaskDeferred(delay_seconds=delay)
        await fail_managed_task(task_store, live, worker_id, out.to_result_dict())
        return None

    return StandingAgent(clean_agent, scope, spec, delay, TaskQuery._standing(spec.name), handler)
