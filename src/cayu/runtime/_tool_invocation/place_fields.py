"""Where each field of a tool run in a place comes from, and why.

``PlaceToolRuns`` builds an inner run's request, authority and context by naming their
fields; nothing passes over from the outer call unnamed. A new field of one of these classes
fails ``tests/core/test_tool_runs.py`` until it has a row here and a value there.

- ``outer``: the outer call's value, because the run is part of that call.
- ``own``: the inner tool's or this run's.
- ``place``: the place's.
- ``none``: left empty, because only a call of the session has it.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

Source: TypeAlias = Literal["outer", "own", "place", "none"]
FieldSources: TypeAlias = dict[str, tuple[Source, str]]

REQUEST_FIELDS: FieldSources = {
    "id": ("outer", "the call the run belongs to; the session has no other"),
    "name": ("own", "the inner tool"),
    "arguments": ("own", "what the outer tool passed"),
    "arguments_state": ("own", "always final: no model wrote them"),
    "targeted_tool_grant_id": ("none", "a grant lets the model reach the outer tool only"),
    "model_tool_name": ("none", "the model named the outer tool, maybe by another name"),
    "targeted_tool_invocation": ("none", "it resolves the outer tool's name"),
    "targeted_tool_rejection": ("none", "a rejected call runs nothing"),
    "literal_redaction_marker": ("own", "a marker belongs to arguments a person approved"),
    "planned_runs": ("none", "an inner tool runs no other tool"),
    "argument_presence": ("own", "computed from the arguments"),
}

POLICY_REQUEST_FIELDS: FieldSources = {
    "session": ("outer", "the same session asks"),
    "agent": ("outer", "the same agent asks"),
    "tool_name": ("own", "the inner tool"),
    "tool_call_id": ("outer", "the call the run belongs to"),
    "tool_round_id": ("outer", "the round of that call"),
    "tool_effect": ("own", "the inner tool's effect"),
    "arguments": ("own", "what the outer tool passed"),
    "call_arguments": ("own", "the whole of them when the tool asks about parts"),
    "environment_name": ("outer", "the session's environment, which the place is not"),
    "workspace_id": ("place", "the place's workspace"),
    "workspace_id_explicit": ("place", "whether the application named it"),
    "place": ("place", "the place's name; no earlier answer covers it"),
    "metadata": ("outer", "the request's, with the taint labels of runs before this one"),
}

AUTHORITY_FIELDS: FieldSources = {
    "parent_task_id": ("outer", "the task the call works for"),
    "parent_run_epoch": ("outer", "the run the call belongs to"),
    "model_step_id": ("outer", "the step that made the call"),
    "model_attempt_id": ("outer", "the attempt that made the call"),
    "tool_round_id": ("outer", "the round of the call"),
    "tool_call_id": ("outer", "the call the run belongs to"),
    "tool_name": ("own", "the inner tool"),
    "idempotency_key": ("own", "from the call's key, the run's key and the tool"),
    "effective_arguments_sha256": ("own", "of the inner arguments"),
    "execution_profile_fingerprint": ("outer", "the profile covers the inner tools"),
    "environment_allocation_fingerprint": ("none", "it names the session's sandbox"),
    "environment_allocation_generation": ("none", "it names the session's sandbox"),
    "current_session_lineage": ("outer", "the same session"),
    "load_durable_operation": ("none", "only the outer call has a durable operation"),
    "authorize_shared_artifact": ("none", "only the outer call may take one over"),
    "compare_and_set_durable_operation": ("none", "only the outer call has a durable operation"),
    "seal_durable_output": ("none", "only the outer call has a durable operation"),
    "secret_publication_sealer": ("own", "ends the run's secret scope, not the call's"),
    "browser_allocation": ("none", "no browser tool runs in a place"),
    "bootstrap_browser_control": ("none", "no browser tool runs in a place"),
    "browser_control_admission": ("none", "no browser tool runs in a place"),
    "journals": ("none", "false: only the outer call has a durable operation"),
}

CONTEXT_FIELDS: FieldSources = {
    "execution_deadline": ("outer", "the call's time is the run's"),
    "image_decode_limits": ("outer", "the application's limits"),
    "session_id": ("outer", "the same session"),
    "session_labels": ("outer", "the same session"),
    "agent_name": ("outer", "the same agent"),
    "environment_name": ("outer", "the session's environment, which the place is not"),
    "causal_budget_id": ("outer", "the call pays"),
    "artifact_store_id": ("outer", "the session's store; a place has none"),
    "artifact_store": ("own", "the session's store, through the run's secret scope"),
    "invocation_secret_redactor": ("own", "the run's secret scope, under the call's"),
    "invocation_secret_snapshot_provider": ("own", "the run's secret scope"),
    "invocation_secret_capture_observer": ("own", "the run's secret scope"),
    "knowledge_store": ("outer", "the session's store, in the same scopes"),
    "knowledge_access_scope": ("outer", "what the session may read"),
    "agent_knowledge_scope": ("outer", "what the agent may read"),
    "max_terminal_payload_bytes": (
        "own",
        "the smaller of both tools' bounds; tools fit to it, and the size is checked",
    ),
    "idempotency_key": ("own", "from the call's key, the run's key and the tool"),
    "metadata": ("own", "the request's and the call's id; not the answer to the outer call"),
    "workspace_id": ("place", "the place's workspace"),
    "workspace": ("place", "the place's workspace"),
    "runner": ("place", "the place's runner"),
    "vault": ("none", "a declared tool works through its arguments and the place"),
    "proxy": ("none", "a declared tool works through its arguments and the place"),
    "mcp_servers": ("none", "a declared tool works through its arguments and the place"),
    "_policy_denials": ("own", "what this run's command policy refused"),
    "_runtime_workspace_authority": ("place", "the place's workspace"),
    "_runtime_artifact_store_authority": ("outer", "the session's store"),
    "_runtime_causal_budget_limits": ("outer", "the call pays"),
    "_runtime_clock": ("outer", "the application's clock"),
    "_runtime_knowledge_publication_scope": ("outer", "sealed in a fork, for both"),
    "_runtime_session_store_identity": ("outer", "the same session"),
    "_runtime_knowledge_reads": ("outer", "the call reports what it read"),
    "_runtime_inference": ("none", "registration refuses a tool that asks for it"),
    "_runtime_agents": ("none", "registration refuses a tool that runs agents"),
    "_runtime_tools": ("none", "registration refuses a tool that runs tools"),
}

REGISTRATION_FIELDS: FieldSources = {
    "name": ("own", "as listed in runs_tools, whether or not the agent has one"),
    "description": ("none", "no model reads it"),
    "schema": ("own", "its arguments are checked"),
    "parallel_safe": ("own", "at registration: the outer tool may not promise more"),
    "effect": ("own", "at registration: the outer tool's may not be weaker"),
    "publish_arguments": ("own", "published only when the outer tool publishes its own too"),
    "workspace_mutation": ("own", "whether the session's own workspace is refused"),
    "execution_contract": ("own", "its result bound; the call's time limit holds instead"),
    "execution_profile_identity": ("own", "part of the outer tool's identity"),
    "command_policy_execution_profile_identity": ("own", "part of the outer tool's identity"),
    "tool": ("own", "its code runs"),
    "display": ("none", "a run is not shown as a call"),
    "execution_requirements": ("own", "at registration: the outer tool must ask for them"),
    "auxiliary_inference": ("none", "registration refuses it"),
    "retain_arguments_for_model": ("none", "no model sees the arguments"),
    "child_session_recovery": ("none", "only the outer call is recovered"),
    "durable_tool_recovery": ("none", "only the outer call is recovered"),
    "effect_reconciler": ("none", "only the outer call has an effect record"),
    "runs_tools": ("none", "registration refuses it"),
}


def outer_context_fields() -> tuple[str, ...]:
    return tuple(name for name, (source, _) in CONTEXT_FIELDS.items() if source == "outer")
