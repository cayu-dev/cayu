"""Which run of a session a retained environment owner belongs to."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from cayu.execution_profiles import ExecutionProfileIdentity
from cayu.runtime._invocation_lifecycle import AdmittedInvocationBinding, InvocationContext

if TYPE_CHECKING:
    from cayu.runtime._environment_lifecycle import _ActiveEnvironmentSetup


def own_setup(
    setups: Mapping[str, _ActiveEnvironmentSetup],
    session_id: str,
    invocation_context: InvocationContext | None,
) -> _ActiveEnvironmentSetup | None:
    """The session's environment owner, unless it is left from a run before this one.

    A run that ends before it bound anything has nothing to clean up. It must not take an
    earlier run's owner for its own: that one settles by itself, and the session is free
    without waiting for it.
    """

    owner = setups.get(session_id)
    if (
        owner is not None
        and owner.cleanup_started
        and owner.invocation_context is not None
        and invocation_context is not None
        and owner.invocation_context.binding.run_epoch < invocation_context.binding.run_epoch
    ):
        return None
    return owner


def _retain_cleanup_execution_profile(
    owner: _ActiveEnvironmentSetup,
    execution_profile: ExecutionProfileIdentity | None,
) -> None:
    if execution_profile is None:
        return
    if owner.execution_profile is None:
        owner.execution_profile = execution_profile
        return
    if owner.execution_profile != execution_profile:
        raise RuntimeError("Environment cleanup owner execution profile changed.")


def _is_of_an_earlier_stage(current: InvocationContext, given: InvocationContext) -> bool:
    """Whether ``given`` is the run of ``current`` with its environment as it was before.

    A run has one environment, which is registered, made, bound and released in turn. Whoever
    began the run may only have the context it began with when a later stage failed.
    """

    now, before = current.registered_environment, given.registered_environment
    return (
        now is not None
        and before is not None
        and before is not now
        and before.spec == now.spec
        and given.binding == current.binding
    )


def _retain_cleanup_invocation_context(
    owner: _ActiveEnvironmentSetup,
    invocation_context: InvocationContext | None,
) -> None:
    if invocation_context is None:
        return
    if type(invocation_context) is not InvocationContext:
        raise TypeError("invocation_context must be an InvocationContext.")
    current = owner.invocation_context
    predecessor = owner.cleanup_predecessor_context
    if (
        predecessor is not None
        and invocation_context.registered_environment is predecessor.registered_environment
        and invocation_context.registered_environment is not owner.registered_environment
    ):
        # Setup may advance to a bound or released environment before raising.
        # Its unwinding caller and the cleanup owner can hold independently
        # derived authenticated contexts for the same exact predecessor
        # environment. Carry only that identity-matched environment forward,
        # then revalidate all remaining invocation authority below.
        invocation_context = invocation_context.with_registered_environment(
            owner.registered_environment,
            validated_profile=invocation_context.profile,
        )
    if current is invocation_context:
        return
    if current is not None:
        if current.registered_environment is not owner.registered_environment:
            raise RuntimeError("Environment cleanup owner lost its retained environment context.")
        earlier = _is_of_an_earlier_stage(current, invocation_context)
        if (
            invocation_context.registered_environment is not owner.registered_environment
            and not earlier
        ):
            raise RuntimeError("Environment cleanup context does not own the retained environment.")
        stable_authority_changed = (
            current.profile is not invocation_context.profile
            or current.registered_agent is not invocation_context.registered_agent
            or current.registered_provider is not invocation_context.registered_provider
            or current.runtime_hooks is not invocation_context.runtime_hooks
            or current.loop_policies is not invocation_context.loop_policies
            or current.request_loop_policies is not invocation_context.request_loop_policies
            or current.budget_policy is not invocation_context.budget_policy
            or current.tool_capability_ceiling != invocation_context.tool_capability_ceiling
            or current.targeted_tool_grants != invocation_context.targeted_tool_grants
            # A recovery drops its claim once that is settled, while the owner may still hold it.
            or invocation_context.recovery_claim_id not in (None, current.recovery_claim_id)
        )
        exact_queued_successor = (
            isinstance(current.binding, AdmittedInvocationBinding)
            and isinstance(invocation_context.binding, AdmittedInvocationBinding)
            and current.binding.interaction_id != invocation_context.binding.interaction_id
            and replace(
                current.binding,
                interaction_id=invocation_context.binding.interaction_id,
            )
            == invocation_context.binding
            and current.active_profile.interaction_id
            != invocation_context.active_profile.interaction_id
            and current.active_profile.model_copy(
                update={
                    "interaction_id": invocation_context.active_profile.interaction_id,
                },
                deep=False,
            )
            == invocation_context.active_profile
        )
        if stable_authority_changed or (
            (
                current.active_profile != invocation_context.active_profile
                or current.binding != invocation_context.binding
            )
            and not exact_queued_successor
        ):
            raise RuntimeError("Environment cleanup owner invocation context changed.")
        if not earlier:
            owner.invocation_context = invocation_context
        return
    if invocation_context.registered_environment is not owner.registered_environment:
        raise RuntimeError("Environment cleanup context does not own the retained environment.")
    owner.invocation_context = invocation_context
