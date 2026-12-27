"""What a person deciding an approval is shown about its kind and its cause.

The runtime records it when it pauses for approval, from values the application
chose (the tool's declared effect, the taint policy's labels) and from its own
durable record (which calls' results added a label), never from the call's
arguments or the policy's free-form metadata.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from cayu.approvals.authorization_grants import is_mandatory_approval
from cayu.approvals.tools import ApprovalContext, ApprovalPolicyKind, ApprovalTaintSource
from cayu.events import Event, EventType
from cayu.runtime._session_queries import query_all_event_records
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.store import SessionStore
from cayu.tools.base import ToolEffect
from cayu.tools.policy import (
    APPROVAL_FLOOR_POLICY,
    POLICY_NAME_METADATA_KEY,
    TAINT_AWARE_POLICY,
    TaintAwareToolPolicy,
    ToolPolicyResult,
    _matched_taint_labels,
)

# The events after which a source tool's labels are active (as ``prior_taint_labels`` reads them).
# A queued message names the tool whose results would have brought its content in, if any.
TAINT_SOURCE_EVENT_TYPES = (
    EventType.TOOL_CALL_COMPLETED,
    EventType.TOOL_CALL_FAILED,
    EventType.SESSION_MESSAGE_QUEUED,
)


def brings_taint(event: Event) -> bool:
    """Whether a source tool's event adds its labels: always, unless its result says otherwise.

    A failed call counts too, since an error can carry outside text.
    """

    result = event.payload.get("result")
    return not (isinstance(result, Mapping) and result.get("no_outside_content") is True)


async def approval_context(
    *,
    session_store: SessionStore,
    session_id: str,
    tool_name: str,
    tool_effect: ToolEffect,
    policy_result: ToolPolicyResult,
    taint_policy: TaintAwareToolPolicy | None,
    active_taint_labels: Iterable[str],
    same_round_sources: Iterable[str],
    source_names: Callable[[str], Iterable[str]],
) -> ApprovalContext:
    """The context of the approval ``policy_result`` asks for on ``tool_name``.

    ``same_round_sources`` names the earlier calls in the same round whose labels
    the gating call was authorized with, in order. ``source_names`` gives the names
    whose labels a call of a tool brings.
    """

    matched: set[str] = set()
    if (
        taint_policy is not None
        and policy_result.metadata.get(POLICY_NAME_METADATA_KEY) == TAINT_AWARE_POLICY
    ):
        matched = _matched_taint_labels(
            set(active_taint_labels), taint_policy.protected_labels_for_tool(tool_name)
        )
    sources = (
        await _taint_sources(
            session_store,
            session_id=session_id,
            taint_policy=taint_policy,
            labels=matched,
            same_round_sources=same_round_sources,
            source_names=source_names,
        )
        if matched and taint_policy is not None
        else []
    )
    return ApprovalContext(
        tool_effect=tool_effect.value,
        policy=_policy_kind(policy_result.metadata, taint_matched=bool(matched)),
        matched_taint_labels=sorted(matched),
        taint_sources=sources,
    )


def _policy_kind(metadata: Mapping[str, Any], *, taint_matched: bool) -> ApprovalPolicyKind | None:
    # A mandatory control asks whatever the policy beneath it decided, so it names the gate.
    if is_mandatory_approval(metadata):
        return "mandatory_control"
    if taint_matched:
        return "taint_aware"
    if metadata.get(POLICY_NAME_METADATA_KEY) == APPROVAL_FLOOR_POLICY:
        return "approval_floor"
    return None


async def _taint_sources(
    session_store: SessionStore,
    *,
    session_id: str,
    taint_policy: TaintAwareToolPolicy,
    labels: set[str],
    same_round_sources: Iterable[str],
    source_names: Callable[[str], Iterable[str]],
) -> list[ApprovalTaintSource]:
    """The earliest call that added each label: at most one source per matched label."""

    records = []
    for event_type in TAINT_SOURCE_EVENT_TYPES:
        records.extend(
            await query_all_event_records(
                session_store,
                EventQuery(session_id=session_id, event_type=event_type, limit=5000),
            )
        )
    remaining = set(labels)
    sources: list[ApprovalTaintSource] = []
    candidates = [
        *(
            (record.event.tool_name, record.sequence)
            for record in sorted(records, key=_sequence)
            if brings_taint(record.event)
        ),
        *((name, None) for name in same_round_sources),
    ]
    for name, sequence in candidates:
        if not remaining:
            break
        if name is None:
            continue
        added = remaining.intersection(
            label
            for source in source_names(name)
            for label in taint_policy.labels_for_source_tool(source)
        )
        if added:
            sources.append(
                ApprovalTaintSource(
                    tool_name=name, event_sequence=sequence, taint_labels=sorted(added)
                )
            )
            remaining -= added
    return sources


def _sequence(record: Any) -> int:
    return record.sequence
