"""Content-free incarnation identities and immutable ancestry for reporting."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from hashlib import sha256
from typing import TYPE_CHECKING, Any, TypedDict

from cayu._validation import canonical_durable_json_bytes
from cayu.session_metadata import (
    AGENT_KNOWLEDGE_SCOPE_METADATA_KEY,
    ATTENTION_HANDOFF_METADATA_KEY,
    EVAL_TRIAL_METADATA_KEY,
    ISOLATED_WORKSPACE_METADATA_KEY,
    RUN_LINEAGE_METADATA_KEY,
    TASK_METADATA_KEY,
)

if TYPE_CHECKING:
    from cayu.sessions.records import Session

_EVAL_TRIAL: ContextVar[bool] = ContextVar("cayu_eval_trial", default=False)


class RunLineageMetadata(TypedDict):
    is_root: bool
    root_run_id: str | None
    parent_run_id: str | None
    parent_session_id: str | None


def validated_run_lineage_metadata(metadata: dict[str, Any]) -> RunLineageMetadata | None:
    """Validate the closed runtime record before treating any part as protocol."""

    from cayu.sessions.records import _require_bounded_session_id

    if RUN_LINEAGE_METADATA_KEY not in metadata:
        return None
    raw = metadata[RUN_LINEAGE_METADATA_KEY]
    if (
        type(raw) is not dict
        or set(raw) != {"is_root", "root_run_id", "parent_run_id", "parent_session_id"}
        or type(raw["is_root"]) is not bool
    ):
        raise ValueError("Invalid runtime run-lineage metadata.")
    root, parent, parent_session = (
        raw["root_run_id"],
        raw["parent_run_id"],
        raw["parent_session_id"],
    )
    for identity in (root, parent):
        if identity is not None and (
            type(identity) is not str
            or len(identity) != 68
            or not identity.startswith("run_")
            or any(char not in "0123456789abcdef" for char in identity[4:])
        ):
            raise ValueError("Invalid runtime run-lineage identity.")
    if raw["is_root"]:
        if root is not None or parent is not None or parent_session is not None:
            raise ValueError("A root run cannot retain parent lineage.")
    else:
        if parent is None or type(parent_session) is not str:
            raise ValueError("A child run requires retained parent lineage.")
        _require_bounded_session_id(parent_session, "run-lineage parent session")
    return {
        "is_root": raw["is_root"],
        "root_run_id": root,
        "parent_run_id": parent,
        "parent_session_id": parent_session,
    }


def session_run_id(session: Session) -> str:
    """Name an incarnation without exposing its private instance UUID."""

    return incarnation_run_id(session.id, session.instance_id)


def incarnation_run_id(session_id: str, instance_id: str) -> str:
    """``session_run_id`` of the session incarnation with these identities."""

    return (
        "run_"
        + sha256(
            canonical_durable_json_bytes([session_id, instance_id], "run identity")
        ).hexdigest()
    )


def session_run_lineage(session: Session) -> tuple[str | None, str | None]:
    """Return original root and parent run identities, never reusable session IDs.

    Older rows have no retained proof of their ancestors' incarnations, or
    whether a missing parent was deleted. Their links stay unknown.
    """

    marker = session.metadata.get(RUN_LINEAGE_METADATA_KEY)
    if isinstance(marker, dict):
        if marker.get("is_root") is True:
            return session_run_id(session), None
        return marker["root_run_id"], marker["parent_run_id"]
    return None, None


@asynccontextmanager
async def eval_trial_scope() -> AsyncIterator[None]:
    """Mark every session created inside the scope as an eval trial; the eval runner's own."""

    token = _EVAL_TRIAL.set(True)
    try:
        yield
    finally:
        _EVAL_TRIAL.reset(token)


def in_eval_trial_scope() -> bool:
    """Whether the caller runs inside the eval runner's trial scope (``eval_trial_scope``)."""

    return _EVAL_TRIAL.get()


def is_eval_trial(session: Session) -> bool:
    """Whether the session is an eval trial or was created under one, as a child or fork."""

    return session.metadata.get(EVAL_TRIAL_METADATA_KEY) is True


def attention_withheld(session: Session) -> bool:
    """Whether the session, or a session it was created under, opted out or is an eval.

    A fork controller's fork is withheld too: its gates wait for its controller.
    """

    from cayu.sessions.fork_overlays import carries_fork_overlay

    return (
        session.metadata.get(ATTENTION_HANDOFF_METADATA_KEY) is False
        or is_eval_trial(session)
        or carries_fork_overlay(session.metadata)
    )


_NO_SUPPLIED_SCOPE = object()


def run_marks_for_creation(
    parent: Session | None, *, supplied_agent_knowledge_scope: Any = _NO_SUPPLIED_SCOPE
) -> dict[str, Any]:
    """The runtime marks a new session takes from its parent and the eval runner.

    They are copied at the creation boundary so that deleting or replacing an
    ancestor later can never change them.
    """

    marks: dict[str, Any] = agent_knowledge_mark_for_creation(
        parent, supplied=supplied_agent_knowledge_scope
    )
    if _EVAL_TRIAL.get() or (parent is not None and is_eval_trial(parent)):
        marks[EVAL_TRIAL_METADATA_KEY] = True
    if parent is not None and parent.metadata.get(ATTENTION_HANDOFF_METADATA_KEY) is False:
        marks[ATTENTION_HANDOFF_METADATA_KEY] = False
    isolated = None if parent is None else parent.metadata.get(ISOLATED_WORKSPACE_METADATA_KEY)
    if type(isolated) is dict:
        marks[ISOLATED_WORKSPACE_METADATA_KEY] = dict(isolated)
    return marks


def run_marks_for_fork(source: Session, fork_metadata: dict[str, Any]) -> dict[str, Any]:
    """``run_marks_for_creation`` for a fork, keeping the scopes its metadata carries.

    The runtime's fork boundary puts the source's and the fork's own agent scopes in the
    fork's metadata; a store applying the source's marks after that must not drop them.
    """

    if AGENT_KNOWLEDGE_SCOPE_METADATA_KEY not in fork_metadata:
        return run_marks_for_creation(source)
    return run_marks_for_creation(
        source, supplied_agent_knowledge_scope=fork_metadata[AGENT_KNOWLEDGE_SCOPE_METADATA_KEY]
    )


def agent_knowledge_mark_for_creation(
    parent: Session | None, *, supplied: Any = _NO_SUPPLIED_SCOPE
) -> dict[str, Any]:
    """The agent knowledge scopes a new session inherits, decided as it is created.

    The scopes its parent inherited, those of the agent work it is created in (a
    subagent run inside its coordinator's tool call), and any the request carries (a
    child submitted earlier for a worker to create): each only narrows, so none of them
    can be dropped by the others or widened later.
    """

    from cayu.knowledge.access import running_agent_knowledge_lineage
    from cayu.knowledge.scopes import (
        AgentKnowledgeLineage,
        _parse_lineage_metadata,
        agent_knowledge_lineage_metadata,
        inherited_agent_knowledge_lineage,
    )

    lineage = (
        AgentKnowledgeLineage()
        if parent is None
        else inherited_agent_knowledge_lineage(parent.metadata)
    )
    running = running_agent_knowledge_lineage()
    if running is not None:
        lineage = lineage.within(running)
    if supplied is not _NO_SUPPLIED_SCOPE:
        lineage = lineage.within(_parse_lineage_metadata(supplied))
    if not lineage:
        return {}
    return {AGENT_KNOWLEDGE_SCOPE_METADATA_KEY: agent_knowledge_lineage_metadata(lineage)}


def run_task_for_creation(parent: Session | None, attached_task_id: str | None) -> dict[str, str]:
    """The task mark a new session takes: the task it is attached to, else the task whose
    handler creates it, else its parent's.

    `cayu task show` finds a task's sessions by it (`SessionQuery.task_id`).
    """

    from cayu.runtime._task_lease_authority import current_task_id

    task_id = attached_task_id or current_task_id() or session_task_id(parent)
    return {} if task_id is None else {TASK_METADATA_KEY: task_id}


def session_task_id(session: Session | None) -> str | None:
    """The task the session runs under (see `run_task_for_creation`), or ``None``."""

    value = None if session is None else session.metadata.get(TASK_METADATA_KEY)
    return value if type(value) is str and value else None


def run_lineage_for_creation(parent: Session | None) -> dict[str, str | bool | None]:
    """Capture ancestry at the creation boundary while the parent is fenced."""

    root, _ = (None, None) if parent is None else session_run_lineage(parent)
    return {
        "is_root": parent is None,
        "root_run_id": root,
        "parent_run_id": None if parent is None else session_run_id(parent),
        "parent_session_id": None if parent is None else parent.id,
    }
