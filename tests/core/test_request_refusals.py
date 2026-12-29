"""Every refusal between a dispatch's claim and its admission says whether it can go away.

A dispatch that is put back holds up the later ones of its session. So a refusal that no
worker and no time can lift is marked with ``never_starts``, which fails the dispatch once, and
one about a part that this worker lacks with ``missing_here``, which leaves it to another. This
walks the code between the two and knows every error raised there, with a mark or without.
"""

from __future__ import annotations

import ast
import traceback
from pathlib import Path

import pytest

import cayu
from cayu import Message, ResumeRequest
from cayu._request_refusals import is_missing_here, is_never_starts, missing_here, never_starts
from cayu.runtime import _session_request_boundary as boundary
from cayu.vaults.redaction import SecretRedactor

SOURCE = Path(cayu.__file__).parent
# Too general to say why. TypeError and AssertionError are left out: they are mistakes in
# the code, not something that a request or a session can bring about.
PLAIN = {
    "KeyError",
    "NotImplementedError",
    "PermissionError",
    "RuntimeError",
    "ValueError",
}
WALKED = {
    "_application_agent_registry.py": ("_get_registered_agent",),
    "_application_environment_registry.py": ("get",),
    "_application_provider_registry.py": ("get",),
    "runtime/_queued_dispatch_coordinator.py": ("execute", "_require_fork_protocol"),
    "runtime/_session_engine.py": (
        "prepare_resume",
        "resume",
        "_replay_execution_profile_decision",
        "_require_active_egress_profile_cutover",
        "_latest_tool_exposure_profile_id",
    ),
    "runtime/_session_run/fork_profile.py": ("_require_exact_fork_initial_invocation_profile",),
    "runtime/_session_run/profile_replay.py": ("_validate_replayed_profile_decision",),
    "runtime/_session_run/resume_preparation.py": (
        "_require_expected_resume_run_epoch",
        "refuse_changes_during_recovery",
        "refuse_target_change",
        "require_own_tools",
        "require_sent_profile",
        "refuse_discovery_change",
    ),
    "runtime/_session_checkpoint_admission.py": (
        "_check_resume_owner",
        "_require_predecessor_let_go",
        "_refuse_message_behind_unknown_effect",
        "_reject_pending_provider_operation_disposition",
        "_replay_after_conflict",
        "_require_released_predecessor",
    ),
    "runtime/_session_preparation.py": (
        "_prepare_targeted_tool_grants",
        "_require_targeted_tool_delivery_capacity",
    ),
    "runtime/_execution_profile_continuation.py": (
        "_prepare_plan",
        "_repair_historical_queued_profile_handoff",
        "_settle_plan",
    ),
    "runtime/_execution_profile_admission.py": (
        "prepare_execution_profile_continuation",
        "require_matching_recovery_failover_policy",
        "resolve_model_failover_execution_profile",
    ),
    "sessions/_model_failover.py": ("resolve_targets",),
    "tools/discovery.py": ("current_tool_discovery_view",),
    "runtime/_task_execution_admission.py": ("verifier_aware_task_execution_outcome",),
    "tools/exposure.py": ("resolve_tool_capability_ceiling",),
    "tools/gateway.py": ("require_targeted_tool_gateway_capacity",),
    "tools/grants.py": ("prepare_targeted_tool_grants",),
}
KNOWN = {
    # Somebody else has the session, or replaced it. The next attempt sees what is there then,
    # and refuses for good if the session is gone.
    "goes away by itself": (
        "Expired incomplete-session recovery ownership changed while resume was fencing it; "
        "retry with current session state.",
        "Queued dispatch target session instance changed.",
        "Session has an active durable operation: {}",
        "Session has an active incomplete-session recovery operation.",
        "Session not found: {}",
        "Session resume fenced an expired incomplete-session recovery owner; retry with run "
        "epoch {}.",
    ),
    # Recovering or repairing the session ends it, and the request can run then.
    "the session has to be recovered first": (
        "Completed session has an inconsistent pending tool round. Inspect or recover the "
        "session state before resuming it.",
        "Session has an accepted provider-operation resolution pending. Recover that disposition "
        "before starting other session work.",
        "Session has an incomplete background interruption cascade. Retry the interruption "
        "before resuming with new messages.",
    ),
    # What is stored for the session can't be used. Any other request is refused as well, so
    # this one holds up nothing that could run.
    "no request could start": (
        "Active invocation execution profile belongs to another interaction.",
        "Active invocation execution profile does not match the session run epoch: snapshot={}, "
        "session={}.",
        "Active invocation execution profile has no authoritative open interaction.",
        "Auxiliary recovery stage lost its execution profile fingerprint.",
        "Deferred interaction input belongs to another interaction.",
        "Durable execution-profile adoption evidence is malformed.",
        "Historical queued interaction handoff evidence is malformed.",
        "Historical queued interaction handoff has no exact terminal predecessor.",
        "Interaction lifecycle event has no interaction identity.",
        "Latest durable tool-exposure evidence is malformed.",
        "Latest durable tool-exposure profile is not runtime-attested.",
        "Pending model or tool recovery state has no open interaction. Pre-interaction "
        "prerelease recovery state is unsupported.",
        "Pending recovery state does not reference the active invocation execution profile.",
        "Pending recovery state has no durable active invocation execution profile.",
        "Recovery requires a profile with recorded invocation semantics.",
        "Session fork first invocation lost its execution profile.",
        "Session setup did not publish its authoritative initial transcript; resume fails "
        "closed. Start a new session.",
        "Session transcript contains a workload secret in execution authority and cannot be "
        "resumed.",
    ),
    "the store broke its contract": (
        "Invocation admission returned an invalid result.",
        "Task store returned a task other than the exact requested task.",
        "Task store returned an invalid session contract lookup result.",
        "Task store returned an invalid task lookup result.",
        # A store keeps a task that a dispatch names as its parent.
        "Task not found.",
    ),
    # Checks of the runtime's own calls. The dispatcher always passes these together.
    "never raised for a dispatch": (
        "A queue task identity requires a terminal event identity.",
        "A queued dispatch identity requires a session run operation and vice versa.",
        "A terminal event identity requires a session run operation.",
        "External parking cannot replace another admission handoff.",
        "Failover continuation requires every candidate configuration resolver.",
        "Invocation loop-policy identities require invocation loop-policy objects.",
        "Queued execution-profile authority requires a session-instance fingerprint.",
        "Queued execution-profile authority requires both source and required profiles.",
        "Recovery requires recorded invocation finalization.",
        "required_session_instance_fingerprint must be a lowercase SHA-256 digest.",
    ),
    # A queued request's ValueError becomes another refusal a few lines further on.
    "translated where it is caught": (
        "New resume messages after model-target adoption cannot contain provider state or "
        "thinking parts.",
    ),
}

# Errors with a type of their own. The dispatcher knows the first three kinds by type.
KNOWN_TYPES = {
    "fails the dispatch once": (
        "ExecutionProfileMismatchError",
        "SessionToolEffectPending",
        "TaskCompletionDecisionRequired",
        "_ExecutionProfileAdmissionRequestRejected",
        "_QueuedDispatchAuthorityRejected",
    ),
    "waits for the session": (
        "SessionExecutionInProgress",
        "SessionRunEnding",
        "SessionRunFenced",
        "SessionStatusConflict",
        "_PredecessorNotReleased",
    ),
    "waits for a worker that fits": ("_QueuedDispatchNeedsAnotherWorker",),
    "ends when somebody acts on the session, or its claim is gone": (
        "SessionApprovalCheckpointPending",
        "TaskClaimLost",
    ),
    "the application's cutover handler or its backend did not do it": (
        "EgressAuthorityTransitionConflict",
    ),
    "never raised for a dispatch, which has no start event": ("_fork_refused",),
    "a mistake in the code": ("AssertionError", "TypeError"),
    # Raised from a variable: a rejected adoption, pending input, or a fence.
    "one of the above, or answered by a person": (
        "error_type",
        "mismatch",
        "missing_here(mismatch) if only_here else mismatch",
        "preparation.stale_deadline_fence",
        "repair_fence or SessionRunFenced('A newer run claimed the session during resume.')",
    ),
}

# What a direct caller catches and a report shows for the errors that are marked. A mark is for
# the dispatcher only: neither the type nor the text changes with it.
MARKED = {
    "missing_here": {
        "KeyError": ("Agent not registered: {}", "Environment not registered: {}"),
        "ProviderNotRegistered": ("provider_name",),
        "RuntimeError": (
            "No model provider registered.",
            "Tool discovery requires atomic session operation initialization.",
        ),
        "ValueError": (
            "A targeted tool grant names an unregistered tool_id.",
            "Failover candidates must preserve the primary execution mode.",
            "Failover provider registration conflicts with its target.",
            "Targeted tool grants require targeted_tool_mode at agent registration.",
            "The requested tool capability ceiling contains an unregistered tool.",
            "The session's tools are registered in another order.",
            "Tool discovery view conflicts with current session authority.",
            "Tool discovery view is not initialized.",
            "Tool of the session not registered: {}",
            "registered_tools must contain unique tool names.",
        ),
    },
    "never_starts": {
        "EgressAuthorityTransitionConflict": (
            "Egress profile adoption omitted its exact authority identities.",
        ),
        "RuntimeError": (
            "A failover policy cannot change while model or tool recovery is pending.",
            "A session model target cannot change while {} is pending.",
            "A tool capability ceiling cannot be narrowed while model or tool recovery is pending.",
            "An execution profile cannot be adopted while model or tool recovery is pending.",
            "Its adoption already ran.",
            "Targeted tool grants cannot be issued while model or tool recovery is pending.",
            "Targeted tool grants require a SessionStore with durable grant state and an "
            "explicitly configured public authority alias keyring.",
        ),
        "ValueError": (
            "A fallback must not repeat the primary target.",
            "A targeted tool grant exceeds the session capability ceiling.",
            "A tool capability ceiling may be narrowed but never widened.",
            "A tool-discovery session cannot change its durable capability ceiling; start a "
            "new session or fork with the narrower ceiling.",
            "Execution-profile adoption idempotency key was already used for a different request.",
            "Failover target identity contains a workload secret.",
            "Targeted tool grants are too large for call_tool delivery: grant request_id {} "
            "brings the targeted-tool context to {} UTF-8 bytes, above the {}-byte limit. "
            "Grant fewer tools or tools with smaller descriptions and input schemas.",
            "tool_completion and structured_output cannot be combined.",
        ),
    },
}


def _text(node: ast.expr) -> str:
    """The message, with ``{}`` for what is only known when it is raised."""

    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "{}" for part in node.values
        )
    return str(node.value) if isinstance(node, ast.Constant) else ast.unparse(node)


def _admission(function: ast.AST) -> int:
    """Where ``resume`` has its session: what is raised after that is the run's."""

    return min(
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Attribute) and node.attr == "with_admitted_session"
    )


def _refusals() -> tuple[set[str], set[str], set[tuple[str, str, str]]]:
    """Messages of the general errors, types of the others, and what is marked."""

    found, types, marked = set(), set(), set()
    for name, functions in WALKED.items():
        tree = ast.parse((SOURCE / name).read_text(encoding="utf-8"))
        seen = set()
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if function.name not in functions:
                continue
            seen.add(function.name)
            end = _admission(function) if function.name == "resume" else function.end_lineno
            for node in ast.walk(function):
                # Also one that is returned for the caller to raise.
                error = getattr(node, "exc", None) or getattr(node, "value", None)
                errors = error.elts if isinstance(error, ast.Tuple) else [error]
                if not isinstance(node, ast.Raise | ast.Return) or node.lineno > end:
                    continue
                if isinstance(error, ast.Call) and ast.unparse(error.func) in MARKED:
                    refusal = error.args[0]
                    marked.add((ast.unparse(error.func), refusal.func.id, _text(refusal.args[0])))
                    continue
                if isinstance(node, ast.Raise) and error is not None:
                    types.add(ast.unparse(error.func if isinstance(error, ast.Call) else error))
                found.update(
                    _text(error.args[0])
                    for error in errors
                    if isinstance(error, ast.Call)
                    and isinstance(error.func, ast.Name)
                    and error.func.id in PLAIN
                )
        assert seen == set(functions), f"{name} no longer has {set(functions) - seen}"
    return found, types - PLAIN, marked


def test_a_refusal_before_admission_says_whether_it_can_go_away() -> None:
    known = {message for messages in KNOWN.values() for message in messages}
    found, types, marked = _refusals()
    # The walk still sees what it should: messages with and without a value in them.
    assert {"Session not found: {}", "Queued dispatch target session instance changed."} <= found
    assert not found - known, (
        "A queued dispatch that is refused like this is tried again and holds up the later ones "
        "of its session until it can start. If the request itself is wrong for its session, mark "
        f"it with {never_starts.__name__}, and with {missing_here.__name__} if something isn't "
        "registered here. If it can go away, add it to KNOWN."
    )
    assert not known - found, "These are no longer raised: take them out of KNOWN."
    assert types == {name for names in KNOWN_TYPES.values() for name in names}, (
        "The same question for an error with a type of its own: say in KNOWN_TYPES what "
        "becomes of a queued dispatch that is refused with it."
    )

    assert marked == {
        (mark, error, text)
        for mark, errors in MARKED.items()
        for error, texts in errors.items()
        for text in texts
    }


def test_a_mark_leaves_the_error_as_it_was(monkeypatch) -> None:
    error = KeyError("Agent not registered: gone")
    assert missing_here(error) is error and type(error) is KeyError
    assert is_missing_here(error) and not is_never_starts(error)
    assert "".join(traceback.format_exception(error)) == "KeyError: 'Agent not registered: gone'\n"

    class Own(ValueError):
        pass

    refusal = Own("no")

    def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(boundary, "redact_messages", refuse)
    request = ResumeRequest(session_id="session", messages=[Message.text("user", "hello")])
    with pytest.raises(Own) as refused:
        boundary.prepare_resume_request(request, redactor=SecretRedactor())
    assert refused.value is refusal and is_never_starts(refusal)
