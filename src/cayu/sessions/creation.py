"""Prepared session creation authority and runtime metadata rules."""

from __future__ import annotations

import hashlib
from typing import Any
from uuid import uuid4

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_metadata,
    copy_session_metadata,
)
from cayu.connections.models import MODEL_SLOT_METADATA_KEY, model_slot_record
from cayu.deadlines import (
    EXECUTION_DEADLINE_METADATA_KEYS,
    TASK_EVENT_BINDING_METADATA_KEY,
    ExecutionDeadline,
    current_execution_deadline,
    deadline_metadata,
    effective_deadline,
)
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    direct_tool_capability_ceiling_component,
)
from cayu.session_metadata import (
    AGENT_KNOWLEDGE_SCOPE_METADATA_KEY,
    KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY,
    SESSION_SETTINGS_METADATA_KEY,
    TITLE_METADATA_KEY,
    reject_session_display_metadata,
    validate_title,
)
from cayu.sessions import records as session_record_rules
from cayu.sessions import requests as session_request_contracts
from cayu.sessions._execution_profile_checkpoint import (
    EXECUTION_PROFILE_METADATA_KEY,
    execution_profile_session_metadata,
)
from cayu.sessions._fork_simulation import FORK_SIMULATED_TOOLS_METADATA_KEY
from cayu.sessions._run_identity import (
    EVAL_TRIAL_METADATA_KEY,
    ISOLATED_WORKSPACE_METADATA_KEY,
    RUN_LINEAGE_METADATA_KEY,
    TASK_METADATA_KEY,
    run_lineage_for_creation,
    run_marks_for_creation,
    run_task_for_creation,
)
from cayu.sessions._tool_call_proposal_record import TOOL_CALL_PROPOSAL_METADATA_KEY
from cayu.sessions.fork_overlays import FORK_LINEAGE_METADATA_KEY, fork_lineage_for_child
from cayu.sessions.forks import FORK_EXECUTION_PROFILE_METADATA_KEY
from cayu.sessions.invocation import (
    InvocationOrigin,
    InvocationOriginTrust,
    SessionExecutionSource,
    SessionInvocation,
    copy_invocation_origin,
    inherited_session_invocation,
    session_invocation_from_task,
)
from cayu.sessions.records import RUNTIME_BUILD_PROVENANCE_METADATA_KEY, Session, SessionIdentity
from cayu.sessions.requests import (
    RunRequest,
    copy_run_request,
    runtime_knowledge_maintenance,
    runtime_model_slot,
    runtime_session_settings,
    runtime_tool_call_proposal,
)
from cayu.tools.exposure import (
    TOOL_CAPABILITY_CEILING_METADATA_KEY,
    ToolCapabilityCeiling,
    session_metadata_with_tool_capability_ceiling,
)


def _prepared_work_attempt_creation_sha256(request: RunRequest, identity: SessionIdentity) -> str:
    return hashlib.sha256(
        canonical_durable_json_bytes(
            {
                "request": request.model_dump(mode="json", warnings=False),
                "private_authority": session_request_contracts._run_request_invocation_lifecycle_authority_sha256(
                    request
                ),
                "identity": identity.model_dump(mode="json", warnings=False),
            },
            "prepared_work_attempt_creation",
        )
    ).hexdigest()


def run_request_with_prepared_work_attempt_creation(
    request: RunRequest, *, identity: SessionIdentity, admission: object
) -> RunRequest:
    """Internal runtime entrance; raw request equality cannot confer this authority."""
    from cayu.tasks.admission import (
        WorkAttemptAdmissionState,
        require_work_attempt_admission_result,
    )

    prepared = require_work_attempt_admission_result(
        admission, operation_name="Prepared session creation authority"
    )
    copied = copy_run_request(request)
    if (
        prepared.state is not WorkAttemptAdmissionState.PREPARING
        or prepared.kind != "initial"
        or prepared.execution_entry is not None
        or prepared.run_semantics is None
        or copied.session_id != prepared.session_id
        or copied.task_id != prepared.task_id
        or session_request_contracts._authenticated_session_instance_id_for_run_request(
            copied, session_id=prepared.session_id
        )
        != prepared.session_invocation.session_instance_id
        or copied.execution_deadline.model_dump() != prepared.run_semantics.deadline.model_dump()
        or identity.execution_profile is None
        or identity.execution_profile.fingerprint != prepared.source_execution_profile_fingerprint
    ):
        raise ValueError("Prepared session creation conflicts with admission authority.")
    copied._runtime_work_attempt_creation = session_request_contracts._PreparedWorkAttemptCreation(
        _prepared_work_attempt_creation_sha256(copied, identity),
        session_request_contracts._PREPARED_WORK_ATTEMPT_CREATION_TOKEN,
    )
    return copied


def session_metadata_for_creation(
    metadata: dict[str, Any],
    *,
    identity: SessionIdentity,
    tool_capability_ceiling: ToolCapabilityCeiling | None = None,
    execution_deadline: ExecutionDeadline | None = None,
    parent_session: Session | None = None,
    prepared_request: RunRequest | None = None,
) -> dict[str, Any]:
    """Combine caller metadata with runtime-owned creation authority."""

    copied = copy_durable_metadata(metadata)
    reject_session_display_metadata(copied)
    if prepared_request is not None and prepared_request.title is not None:
        copied[TITLE_METADATA_KEY] = validate_title(prepared_request.title)
    if any(key in copied for key in EXECUTION_DEADLINE_METADATA_KEYS):
        raise ValueError("Session metadata contains runtime-owned deadline authority.")
    boundary = effective_deadline(
        execution_deadline or ExecutionDeadline(),
        current_execution_deadline(),
        parent_session.execution_deadline if parent_session is not None else ExecutionDeadline(),
    )
    prepared_creation = (
        None if prepared_request is None else prepared_request._runtime_work_attempt_creation
    )
    if prepared_creation is not None:
        if (
            type(prepared_creation) is not session_request_contracts._PreparedWorkAttemptCreation
            or prepared_creation.token
            is not session_request_contracts._PREPARED_WORK_ATTEMPT_CREATION_TOKEN
            or prepared_request is None
            or prepared_creation.request_sha256
            != _prepared_work_attempt_creation_sha256(prepared_request, identity)
            or prepared_request.metadata != metadata
            or prepared_request.tool_capability_ceiling != tool_capability_ceiling
            or prepared_request.execution_deadline.model_dump() != boundary.model_dump()
        ):
            raise ValueError("Prepared session creation authority changed.")
    else:
        boundary.require_admission("session_creation")
    copied.update(deadline_metadata(boundary))
    if prepared_request is not None and TASK_EVENT_BINDING_METADATA_KEY in copied:
        base = prepared_request._runtime_event_base_deadline
        if base is not None:
            copied[TASK_EVENT_BINDING_METADATA_KEY].update(
                base_deadline=base.model_dump(mode="json"), base_origin=base.origin
            )
    if EXECUTION_PROFILE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned execution-profile authority.")
    if RUNTIME_BUILD_PROVENANCE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned build-provenance authority.")
    if FORK_EXECUTION_PROFILE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned fork-profile authority.")
    if TOOL_CAPABILITY_CEILING_METADATA_KEY in copied:
        raise ValueError(
            "Session metadata contains runtime-owned tool-capability-ceiling authority."
        )
    if FORK_LINEAGE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned fork-lineage authority.")
    if FORK_SIMULATED_TOOLS_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned fork-simulation authority.")
    if RUN_LINEAGE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains runtime-owned run-lineage authority.")
    if EVAL_TRIAL_METADATA_KEY in copied:
        raise ValueError("Session metadata contains the runtime-owned eval-trial mark.")
    if ISOLATED_WORKSPACE_METADATA_KEY in copied:
        raise ValueError("Session metadata contains the runtime-owned isolated-workspace mark.")
    if TASK_METADATA_KEY in copied:
        raise ValueError("Session metadata contains the runtime-owned task mark.")
    copied[RUN_LINEAGE_METADATA_KEY] = run_lineage_for_creation(parent_session)
    marks = (
        run_marks_for_creation(
            parent_session,
            supplied_agent_knowledge_scope=copied.pop(AGENT_KNOWLEDGE_SCOPE_METADATA_KEY),
        )
        if AGENT_KNOWLEDGE_SCOPE_METADATA_KEY in copied
        else run_marks_for_creation(parent_session)
    )
    copied.update(marks)
    copied.update(
        run_task_for_creation(
            parent_session, None if prepared_request is None else prepared_request.task_id
        )
    )
    # Preserve both forked and known unforked lineage at the create boundary,
    # so later parent deletion or detachment cannot change the child's status.
    lineage = None if parent_session is None else fork_lineage_for_child(parent_session)
    if lineage is not None:
        copied[FORK_LINEAGE_METADATA_KEY] = lineage
    if tool_capability_ceiling is not None and identity.execution_profile is None:
        raise ValueError("A tool capability ceiling requires a durable session execution profile.")
    if identity.execution_profile is not None:
        if tool_capability_ceiling is not None and identity.execution_profile.component(
            ExecutionProfileComponentClass.TOOL_VIEW_GRANTS
        ) != direct_tool_capability_ceiling_component(tool_capability_ceiling.tool_names):
            raise ValueError(
                "Session execution profile conflicts with its tool capability ceiling."
            )
        copied[EXECUTION_PROFILE_METADATA_KEY] = execution_profile_session_metadata(
            identity.execution_profile
        )
    copied[RUNTIME_BUILD_PROVENANCE_METADATA_KEY] = identity.runtime_build_provenance.model_dump(
        mode="json"
    )
    # Runtime-owned: only session preparation names the slot a new session's model came from.
    copied.pop(MODEL_SLOT_METADATA_KEY, None)
    model_slot = model_slot_record(
        None if prepared_request is None else runtime_model_slot(prepared_request)
    )
    if model_slot is not None and model_slot["model"] == identity.model:
        copied[MODEL_SLOT_METADATA_KEY] = model_slot
    # Runtime-owned: only ``tool_call_proposal_request`` names the call a proposal may raise.
    copied.pop(TOOL_CALL_PROPOSAL_METADATA_KEY, None)
    proposal = None if prepared_request is None else runtime_tool_call_proposal(prepared_request)
    if proposal is not None:
        copied[TOOL_CALL_PROPOSAL_METADATA_KEY] = proposal
    # Runtime-owned too: the next_session settings session preparation read for it.
    copied.pop(SESSION_SETTINGS_METADATA_KEY, None)
    session_settings = (
        None if prepared_request is None else runtime_session_settings(prepared_request)
    )
    if session_settings:
        copied[SESSION_SETTINGS_METADATA_KEY] = session_settings
    # Runtime-owned too: only ``cayu.knowledge.agent_maintenance`` asks its questions.
    copied.pop(KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY, None)
    maintenance = (
        None if prepared_request is None else runtime_knowledge_maintenance(prepared_request)
    )
    if maintenance is not None:
        copied[KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY] = maintenance
    if tool_capability_ceiling is not None:
        copied = session_metadata_with_tool_capability_ceiling(
            copied,
            tool_capability_ceiling,
        )
    return copy_session_metadata(copied)


def session_invocation_for_run_request(
    request: RunRequest,
    *,
    session_id: str,
    parent_session: Session | None,
) -> SessionInvocation:
    """Derive exact provenance inside the atomic store-create boundary."""

    if type(request) is not RunRequest:
        raise TypeError("Session invocation derivation requires a RunRequest.")
    session_id = session_record_rules._require_bounded_session_id(session_id, "session_id")
    from cayu.sessions._access_rules import _require_scoped_session_creation

    _require_scoped_session_creation(request, parent_session)
    source = request._runtime_invocation_source or SessionExecutionSource.SDK_RUN
    verified_origin = request._verified_invocation_origin
    task_invocation = request._runtime_task_invocation
    if request.invocation_origin is not None and verified_origin is not None:
        raise ValueError("A run cannot carry both host-asserted and server-verified origins.")
    if parent_session is not None:
        if request.parent_session_id != parent_session.id:
            raise ValueError("Parent session identity conflicts with invocation derivation.")
        if request.invocation_origin is not None or verified_origin is not None:
            raise ValueError("Derived sessions must inherit their root invocation origin.")
        if source is SessionExecutionSource.HTTP_RUN:
            raise ValueError("Derived sessions cannot claim a root HTTP run source.")
        inherited = inherited_session_invocation(
            parent_session.invocation,
            source=source,
        )
        if task_invocation is not None and (
            task_invocation.id != request.task_id
            or task_invocation.invocation.origin != inherited.origin
            or task_invocation.invocation.root_invocation_id != inherited.root_invocation_id
            or (
                task_invocation.invocation.root_session_id is not None
                and task_invocation.invocation.root_session_id != inherited.root_session_id
            )
        ):
            raise ValueError("Task and parent session invocation provenance conflict.")
        return inherited
    if request.parent_session_id is not None:
        raise ValueError("Parent session not found for invocation provenance.")
    if source in {
        SessionExecutionSource.FORK,
        SessionExecutionSource.SUBAGENT,
    }:
        raise ValueError(f"{source.value} invocation provenance requires a parent session.")
    if task_invocation is not None:
        if request.task_id is None:
            raise ValueError("Task invocation provenance requires RunRequest.task_id.")
        if request.invocation_origin is not None or verified_origin is not None:
            raise ValueError("Task-backed sessions must inherit their task origin.")
        if source is not SessionExecutionSource.TASK:
            raise ValueError("Root task-backed sessions require a task execution source.")
        return session_invocation_from_task(
            task_invocation.invocation,
            session_id=session_id,
            source=source,
        )
    if source is SessionExecutionSource.TASK:
        raise ValueError("Task session provenance requires a durable task invocation.")
    if verified_origin is not None:
        if source is not SessionExecutionSource.HTTP_RUN:
            raise ValueError("Server-verified invocation origins require an HTTP run source.")
        origin = copy_invocation_origin(verified_origin)
    elif request.invocation_origin is not None:
        if source is not SessionExecutionSource.SDK_RUN:
            raise ValueError("Host-asserted invocation origins require an SDK run source.")
        origin = InvocationOrigin(
            trust=InvocationOriginTrust.HOST_ASSERTED,
            subject=request.invocation_origin.subject,
            tenant=request.invocation_origin.tenant,
        )
    else:
        origin = InvocationOrigin(trust=InvocationOriginTrust.UNATTRIBUTED)
    from cayu.resource_access import current_binding
    from cayu.sessions._access_rules import scoped_creation_binding

    return SessionInvocation(
        resource_access=current_binding() or scoped_creation_binding(),
        origin=origin,
        root_invocation_id=str(uuid4()),
        root_session_id=session_id,
        source=source,
    )
