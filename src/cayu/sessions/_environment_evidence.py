"""Which sandboxes a session was given, what became of each, and what came back from them.

Read from the session's durable events alone: no checkpoint, no provider call. Every fact
is one an event proves. Where no event proves one, the answer is ``unknown``, never a guess
that the sandbox is gone or that the work came back.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from cayu.events import Event, EventType
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore

AllocationDisposal = Literal["disposed", "never_created", "unknown"]
AllocationDisposalProof = Literal["finalized", "reaped", "attested"]
CopyBackOutcome = Literal["published", "not_published", "unknown"]
Settlement = Literal["completed", "failed", "unknown"]

_FACTORY_ENDS = (EventType.ENVIRONMENT_FACTORY_COMPLETED, EventType.ENVIRONMENT_FACTORY_FAILED)
_BIND: dict[EventType, Settlement] = {
    EventType.ENVIRONMENT_BINDING_STARTED: "unknown",
    EventType.ENVIRONMENT_BINDING_COMPLETED: "completed",
    EventType.ENVIRONMENT_BINDING_FAILED: "failed",
}
_FINALIZATION: dict[EventType, Settlement] = {
    EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED: "unknown",
    EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED: "completed",
    EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED: "failed",
}
_EVENT_TYPES = (
    EventType.SESSION_STARTED,
    EventType.ENVIRONMENT_FACTORY_STARTED,
    *_FACTORY_ENDS,
    EventType.ENVIRONMENT_ALLOCATION,
    EventType.ENVIRONMENT_LIFECYCLE_TRANSITION,
    *_BIND,
    *_FINALIZATION,
)
_PAGE_SIZE = 1000
#: Kept while reading: an earlier finalization of this bind doesn't rule out a write.
_MAY_HAVE_WRITTEN = "may_have_written"


class _Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EnvironmentAllocationEvidence(_Evidence):
    """One sandbox that a session asked a provider for.

    ``allocation_id`` is ``None`` for a factory's start that no event ties to a named
    allocation: the factory doesn't name them, or the start may have made a sandbox before
    one was recorded. ``disposal`` is ``unknown`` without an ending in this session, also
    when another session owns the sandbox and holds its record.
    ``resource_id`` and ``resource_name`` are the provider's own, when the adapter named them.
    """

    environment_name: str | None
    allocation_id: str | None
    factory_type: str | None = None
    provider: str | None = None
    adapter_generation: str | None = None
    resource_id: str | None = None
    resource_name: str | None = None
    prepared_at: datetime | None = None
    acknowledged_at: datetime | None = None
    disposal: AllocationDisposal = "unknown"
    disposal_proof: AllocationDisposalProof | None = None
    ended_at: datetime | None = None


class EnvironmentBindingEvidence(_Evidence):
    """One bind of a workspace to a session's environment, and what it copied back.

    An environment that is bound again after a bind settled has another item, with the same
    ``binding_generation_id`` if its registration is the same. ``bind`` and ``finalization``
    are ``unknown`` while no event says how they ended.

    ``copy_back`` is ``published`` when the finalization recorded what it wrote to the source,
    with the counts; ``not_published`` when its policy proves that no write was started; and
    ``unknown`` otherwise. That policy is ``never``, or ``on_success`` for a finalization that
    completed for a failed or interrupted ``outcome``, unless an earlier attempt may have
    written. ``outcome`` is the session's own where a finalization failed before the copy ended,
    also when a completed turn's work was being copied.
    ``allocation_action`` is what the runtime asked the finalization to do with the sandbox
    instead of releasing it, not whether that happened.
    """

    environment_name: str | None
    binding_generation_id: str
    binding_type: str | None = None
    bind: Settlement = "unknown"
    outcome: str | None = None
    finalization: Settlement = "unknown"
    copy_back: CopyBackOutcome = "unknown"
    copied_files: int | None = None
    copied_bytes: int | None = None
    deleted_files: int | None = None
    allocation_action: str | None = None
    started_at: datetime | None = None
    finalized_at: datetime | None = None


class SessionEnvironmentEvidence(_Evidence):
    """A session's allocations and bindings, in the order they began.

    ``session_start_stored`` says whether the session's first event is still there. Pruning
    removes the oldest events first, so without it earlier items may be missing.
    """

    session_id: str
    session_start_stored: bool
    allocations: tuple[EnvironmentAllocationEvidence, ...]
    bindings: tuple[EnvironmentBindingEvidence, ...]


async def environment_evidence(
    session_store: SessionStore, *, session_ids: Iterable[str]
) -> tuple[SessionEnvironmentEvidence, ...]:
    """What each session's events prove about its sandboxes, in the order asked for.

    Raises ``KeyError`` for a session that doesn't exist. The provider's ids and names are
    in the result, so a view for people outside the operators' trust leaves them out.
    """

    if isinstance(session_ids, str):
        raise TypeError("session_ids must be a sequence of session ids.")
    evidence = []
    for session_id in dict.fromkeys(session_ids):
        if await session_store.load_state(session_id) is None:
            raise KeyError(f"Session not found: {session_id}")
        evidence.append(_evidence(session_id, await _events(session_store, session_id)))
    return tuple(evidence)


async def _events(session_store: SessionStore, session_id: str) -> list[EventRecord]:
    records: list[EventRecord] = []
    while True:
        page = await session_store.query_events(
            EventQuery(
                session_id=session_id,
                event_types=_EVENT_TYPES,
                after_sequence=records[-1].sequence if records else None,
                limit=_PAGE_SIZE,
            )
        )
        records.extend(page)
        if len(page) < _PAGE_SIZE:
            return records


def _evidence(session_id: str, records: Iterable[EventRecord]) -> SessionEnvironmentEvidence:
    return evidence_from_events(session_id, (record.event for record in records))


def evidence_from_events(session_id: str, events: Iterable[Event]) -> SessionEnvironmentEvidence:
    """The same for events that were read already. Those of other types may be among them."""

    start_stored = False
    allocations: list[dict[str, Any]] = []
    bindings: list[dict[str, Any]] = []
    # Each environment's start of a factory that nothing has answered for yet.
    starts: dict[str | None, dict[str, Any]] = {}

    for event in events:
        if event.type not in _EVENT_TYPES:
            continue
        payload = event.payload
        kind, environment = EventType(event.type), event.environment_name
        if kind is EventType.SESSION_STARTED:
            start_stored = True
        elif kind is EventType.ENVIRONMENT_FACTORY_STARTED:
            start = {
                "environment_name": environment,
                "allocation_id": None,
                "factory_type": _text(payload, "factory_type"),
            }
            # A factory that names its allocations records one before it asks for a sandbox.
            # So while a named one is open here, a start that names none made none.
            if not any(item["allocation_id"] for item in _open(allocations, environment)):
                allocations.append(start)
            starts[environment] = start
        elif kind is EventType.ENVIRONMENT_LIFECYCLE_TRANSITION:
            start = starts.get(environment)
            if (
                start is not None
                and payload.get("phase") == "reconnected"
                and any(item is not start for item in _open(allocations, environment))
            ):
                allocations = [item for item in allocations if item is not start]
        elif kind in _FACTORY_ENDS or kind is EventType.ENVIRONMENT_ALLOCATION:
            allocation_id = _text(payload, "allocation_id")
            if allocation_id is not None:
                allocation = next(
                    (item for item in allocations if item["allocation_id"] == allocation_id), None
                )
                # A start may first end the allocation before its own.
                ending = payload.get("phase") in ("disposed", "never_created")
                start = None if ending else starts.pop(environment, None)
                if allocation is None:
                    allocation = start or {"environment_name": environment}
                    allocation["allocation_id"] = allocation_id
                    if not any(item is allocation for item in allocations):
                        allocations.append(allocation)
                elif start is not None:
                    allocations = [item for item in allocations if item is not start]
                if kind is EventType.ENVIRONMENT_ALLOCATION:
                    _add_step(allocation, event.timestamp, payload)
            if kind in _FACTORY_ENDS:
                starts.pop(environment, None)
        elif (kind in _BIND or kind in _FINALIZATION) and (
            generation := _text(payload, "binding_generation_id")
        ):
            binding = next(
                (
                    item
                    for item in reversed(bindings)
                    if item["binding_generation_id"] == generation
                ),
                None,
            )
            if binding is None or (
                kind is EventType.ENVIRONMENT_BINDING_STARTED
                and (binding.get("bind") == "failed" or binding.get("finalized_at") is not None)
            ):
                binding = {"environment_name": environment, "binding_generation_id": generation}
                bindings.append(binding)
            _add_binding(binding, kind, event.timestamp, payload)

    return SessionEnvironmentEvidence(
        session_id=session_id,
        session_start_stored=start_stored,
        allocations=tuple(EnvironmentAllocationEvidence(**item) for item in allocations),
        bindings=tuple(
            EnvironmentBindingEvidence(
                **{name: value for name, value in item.items() if name != _MAY_HAVE_WRITTEN}
            )
            for item in bindings
        ),
    )


def _open(allocations: list[dict[str, Any]], environment: str | None) -> list[dict[str, Any]]:
    return [
        item
        for item in allocations
        if item["environment_name"] == environment and "disposal" not in item
    ]


def _add_step(allocation: dict[str, Any], at: datetime, payload: Mapping[str, Any]) -> None:
    for name in ("provider", "adapter_generation", "resource_id", "resource_name"):
        if (value := _text(payload, name)) is not None:
            allocation[name] = value
    phase = payload.get("phase")
    if phase in ("prepared", "acknowledged"):
        allocation[f"{phase}_at"] = at
    elif phase in ("disposed", "never_created"):
        allocation |= {"disposal": phase, "ended_at": at, "disposal_proof": payload.get("proof")}


def _add_binding(
    binding: dict[str, Any], kind: EventType, at: datetime, payload: Mapping[str, Any]
) -> None:
    if (binding_type := _text(payload, "binding_type")) is not None:
        binding["binding_type"] = binding_type
    if kind is EventType.ENVIRONMENT_BINDING_STARTED:
        binding.setdefault("started_at", at)
    if kind in _BIND:
        binding["bind"] = _BIND[kind]
        return
    # A finalization that is tried again replaces what the attempt before it said, but it
    # can't take back what that attempt may have written.
    if (
        "finalization" in binding
        and (
            kind is EventType.ENVIRONMENT_BINDING_FINALIZE_STARTED
            or binding["finalized_at"] is not None
        )
        and binding["copy_back"] != "not_published"
    ):
        binding[_MAY_HAVE_WRITTEN] = True
    finalization = _FINALIZATION[kind]
    outcome, receipt = _text(payload, "outcome"), payload.get("source_publication_receipt")
    counts = receipt if finalization == "completed" and isinstance(receipt, dict) else {}
    policy = _sync_back(payload.get("bound_metadata"))
    # ``never`` rules out a write however the finalization goes. ``on_success`` does only once
    # it completed: until then the event has the session's outcome, not the one copied for.
    starts_no_write = _MAY_HAVE_WRITTEN not in binding and (
        policy == "never"
        or (
            policy == "on_success"
            and finalization == "completed"
            and outcome in ("failed", "interrupted")
        )
    )
    binding |= {
        "outcome": outcome,
        "finalization": finalization,
        "allocation_action": _text(payload, "factory_allocation_action"),
        "finalized_at": None if finalization == "unknown" else at,
        "copy_back": "published" if counts else "not_published" if starts_no_write else "unknown",
        **{name: counts.get(name) for name in ("copied_files", "copied_bytes", "deleted_files")},
    }


def _sync_back(metadata: Any) -> Any:
    """The copy-back policy that a ``SyncBinding`` recorded when it was bound."""

    sync = metadata.get("sync_binding") if isinstance(metadata, dict) else None
    return sync.get("sync_back") if isinstance(sync, dict) else None


def _text(payload: Mapping[str, Any], name: str) -> str | None:
    value = payload.get(name)
    return value if isinstance(value, str) and value else None
