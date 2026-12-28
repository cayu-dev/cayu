"""Whether another worker could start a queued dispatch that this one refused.

A dispatch waits only for a worker that can exist. Three things are compared, never the type
of the error: the profile it was sent for, the session's, and the one this process makes for
it. The first two are the same on every worker, so they are judged first.

====================================  =================================================
What was found                        What becomes of the dispatch
====================================  =================================================
The session has another profile than  It fails: every worker finds the same.
when it was sent
The request contradicts the turn it   It fails: every worker finds the same.
would continue
This process makes the profile that   It fails: this process is as good as the sender,
it was sent for                       and refused it.
This process makes another one, or    It waits for another worker.
can't make one
====================================  =================================================
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from cayu._exception_groups import exception_tree_leaves
from cayu._request_refusals import is_missing_here
from cayu.execution_profiles import (
    ExecutionProfileComponentClass,
    ExecutionProfileIdentity,
    changed_execution_profile_components,
    execution_profile_changes_authority,
)
from cayu.runtime._execution_profile_classification import (
    BUILT_IN_UPGRADE_COMPONENTS,
    MODEL_TARGET_BUILT_IN_COMPONENTS,
)
from cayu.runtime.execution_profiles import (
    RUN_SETTINGS_COMPONENT_CLASSES,
    ExecutionProfileMismatchError,
)
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    active_invocation_execution_profile_is_released,
    execution_profile_from_session_metadata,
)

if TYPE_CHECKING:
    from cayu.runtime._execution_profile_classification import ExecutionProfileClassifier
    from cayu.runtime._runtime_records import RegisteredProvider
    from cayu.sessions.records import Session
    from cayu.tasks.dispatch import DispatchRequest

Upgrades = Callable[[ExecutionProfileIdentity, ExecutionProfileIdentity], bool]


def session_profile(
    session: Session, active: ActiveInvocationExecutionProfile | None, *, continues: bool
) -> ExecutionProfileIdentity:
    """The profile of the turn a dispatch would continue, else the session's own."""

    if active is None or (
        not continues
        and active_invocation_execution_profile_is_released(
            active, session_id=session.id, run_epoch=session.run_epoch
        )
    ):
        return execution_profile_from_session_metadata(session.metadata)
    return active.profile


def differs_by_request(
    request: DispatchRequest, turn: ExecutionProfileIdentity, made: ExecutionProfileIdentity
) -> bool:
    """Whether ``made`` for ``request`` differs from ``turn`` in what the request says."""

    says = {*RUN_SETTINGS_COMPONENT_CLASSES, ExecutionProfileComponentClass.INVOCATION_POLICIES}
    if request.thinking is not None or request.failover is not None:
        says.add(ExecutionProfileComponentClass.PROVIDER_REQUEST_POLICY)
    if request.tool_capability_ceiling is not None:
        says.add(ExecutionProfileComponentClass.TOOL_VIEW_GRANTS)
    return not says.isdisjoint(changed_execution_profile_components(turn, made))


def only_cayu_changed(before: ExecutionProfileIdentity, after: ExecutionProfileIdentity) -> bool:
    """Equal, or only an upgrade of Cayu lies between them. Its admission decided on it."""

    changed = frozenset(changed_execution_profile_components(before, after))
    return not changed or changed in BUILT_IN_UPGRADE_COMPONENTS


def others_may_continue(
    turn: ExecutionProfileIdentity,
    *,
    sent: ExecutionProfileIdentity,
    made: ExecutionProfileIdentity,
) -> bool:
    """Whether a worker may have what this one lacks to continue ``turn`` with a dispatch.

    What neither the sender nor this worker makes as the turn has it, no worker is known to
    make: the request contradicts the turn. The turn's version of Cayu is one that exists.
    """

    neither = frozenset(changed_execution_profile_components(turn, sent)).intersection(
        changed_execution_profile_components(turn, made)
    )
    return not neither or neither in BUILT_IN_UPGRADE_COMPONENTS


def upgrade_rule(
    classifier: ExecutionProfileClassifier | None, provider: RegisteredProvider
) -> Upgrades:
    """Whether a resume would adopt the change by itself, or nothing changed.

    Without a classifier only an equal profile will do.
    """

    from cayu.runtime._execution_profile_admission import (
        provider_identity_supersedes_process_local,
    )

    def upgrades(before: ExecutionProfileIdentity, after: ExecutionProfileIdentity) -> bool:
        if before == after or classifier is None:
            return before == after
        return (
            classifier.built_in_upgrade(
                frozenset(changed_execution_profile_components(before, after)),
                provider_identity_supersedes_process_local=(
                    provider_identity_supersedes_process_local(
                        expected_profile=before,
                        candidate_profile=after,
                        registered_provider=provider,
                    )
                ),
            )
            is not None
        )

    return upgrades


def _nobody_may_change(
    request: DispatchRequest,
    session: ExecutionProfileIdentity,
    sent: ExecutionProfileIdentity,
    *,
    sent_from: ExecutionProfileIdentity,
    target_changed: bool,
) -> bool:
    """Whether the session's profile can't become the one that was sent for, on any worker.

    A change of model starts only from the profile that it was sent from.

    A change of authority needs an adoption that the request asks for, or one of those that
    Cayu makes by itself. An application's policy can't add either.
    """

    if target_changed and not only_cayu_changed(sent_from, session):
        return True
    changed = set(changed_execution_profile_components(session, sent))
    if not target_changed and ExecutionProfileComponentClass.PROVIDER_TARGET in changed:
        # It goes to the session's model on every worker, and that is another one now.
        return True
    if request.profile_adoption is not None:
        return False
    if changed in BUILT_IN_UPGRADE_COMPONENTS:
        return False
    if target_changed:
        changed -= MODEL_TARGET_BUILT_IN_COMPONENTS
    if request.tool_capability_ceiling is not None:
        changed.discard(ExecutionProfileComponentClass.TOOL_VIEW_GRANTS)
    # A policy may adopt narrower egress without being asked.
    changed.discard(ExecutionProfileComponentClass.EGRESS_AUTHORITY)
    return execution_profile_changes_authority(changed)


def another_worker_could(
    request: DispatchRequest,
    *,
    session: ExecutionProfileIdentity,
    kept_tools: Collection[str],
    sent_from: ExecutionProfileIdentity,
    sent: ExecutionProfileIdentity,
    continues: bool,
    exact_fork: bool,
    target_changed: bool,
    make: Callable[[], ExecutionProfileIdentity],
    upgrades: Callable[[], Upgrades],
) -> bool:
    """The table above. ``make`` gives this process's own profile for the dispatch."""

    ceiling = request.tool_capability_ceiling
    if ceiling is not None and not set(ceiling.tool_names) <= set(kept_tools):
        # The session gave up one of them since, and gets none back.
        return False
    if (
        not continues
        and not exact_fork
        and _nobody_may_change(
            request, session, sent, sent_from=sent_from, target_changed=target_changed
        )
    ):
        return False
    try:
        made = make()
    except Exception:
        # It lacks what the profile is made of. The sender had it.
        return not continues or only_cayu_changed(session, sent)
    if continues:
        # A turn goes on only as it was frozen.
        return made != session and others_may_continue(session, sent=sent, made=made)
    if exact_fork:
        return made != sent
    reaches = upgrades()
    if not reaches(sent, made):
        return True
    # The session was upgraded since, and this version of Cayu can't go back.
    if target_changed:
        changed = changed_execution_profile_components(session, made)
        return ExecutionProfileComponentClass.RUNTIME in changed
    return only_cayu_changed(sent, session) and not reaches(session, made)


def lacks(error: Exception) -> str | None:
    """What this process lacks for the dispatch, or ``None`` if that isn't why it failed."""

    failures = exception_tree_leaves(error)
    if not failures or not all(map(is_missing_here, failures)):
        return None
    first = failures[0]
    if isinstance(first, ExecutionProfileMismatchError):
        changed = ", ".join(component.value for component in first.changed_component_classes)
        return f"Another execution profile (changed: {changed})."
    return str(first.args[0] if isinstance(first, KeyError) else first)
