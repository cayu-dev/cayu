"""Host approval and durable enrollment for standing direct-tool deployments."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Literal, Protocol

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import canonical_durable_json_bytes, require_durable_clean_nonblank
from cayu.approvals.actors import ResolutionActor
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.execution_profiles import (
    ExecutionProfileAdmissionBoundary,
    ExecutionProfileIdentity,
    changed_execution_profile_components,
    execution_profile_with_tool_capability_ceiling,
)
from cayu.execution_profiles import (
    ExecutionProfileComponentClass as Component,
)
from cayu.resource_access import (
    binding_sha256,
    current_binding,
    current_data_bounds,
    effective_bounds,
)
from cayu.runtime._checkpoint_store import load_runtime_session_checkpoint_snapshot
from cayu.runtime._delivery_outcome import (
    _CompletedDeliveryProof,
    _probe_original_interaction_completion,
)
from cayu.runtime._execution_profile_comparison import SessionExecutionProfileUnavailable
from cayu.runtime._first_delivery import _first_delivery_request, _FirstDeliveryPin
from cayu.runtime._settled_delivery import _load_authorized_no_write_snapshot, _SettledDeliveryPin
from cayu.runtime._standing_adoption import _StandingDeployment, _StandingEnrollment
from cayu.sessions._execution_profile_checkpoint import (
    ActiveInvocationExecutionProfile,
    execution_profile_from_session_metadata,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import Session
from cayu.tasks._execution_settlement import has_task_execution_settlement_pending
from cayu.tasks.records import TaskClaimLost
from cayu.tasks.worker import _task_store_unavailable

if TYPE_CHECKING:
    from cayu._resource_access_binding import ResourceExecutionBinding
    from cayu.applications import CayuApp

__all__ = ["StandingDeployment", "StandingDeploymentRegistry"]

_Scope = tuple[str, str, str, str]
_Pin = _FirstDeliveryPin | _SettledDeliveryPin


class StandingDeploymentRegistry(Protocol):
    """Private host storage shared by all workers. Values are opaque to the host."""

    async def load(self, key: str) -> str | None:
        """Read the latest committed value or None for an absent key."""
        ...

    async def compare_and_set(self, key: str, expected: str | None, value: str) -> bool:
        """Durably replace exactly expected (None means absent) in one transaction."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class StandingDeployment:
    """An approved build, supplied by the host when registering a standing agent.

    Review the ordered catalogue and the execution profile for the actual root run.
    For a new thread use inspect_effective_run_configuration with its session ID
    and live task labels. List newly permitted names across all revisions in additions.
    The lease must authorize the manifest and scoped event key, and fence revision
    and enrollment changes through native commit. It yields a synchronous predicate
    checked before submission. Revocation must wait for in-flight commits.
    Never populate approval from task input.
    """

    revision: str
    actor: ResolutionActor
    reason: str
    profile_fingerprint: str
    catalogue: tuple[str, ...]
    registry: StandingDeploymentRegistry
    lease: Callable[[StandingDeployment, str], AbstractAsyncContextManager[Callable[[], bool]]]
    additions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("revision", "reason"):
            require_durable_clean_nonblank(getattr(self, field), field)
        if type(self.actor) is not ResolutionActor or self.actor.source is None:
            raise ValueError("Standing deployment requires a sourced actor.")
        for names in (self.catalogue, self.additions):
            if type(names) is not tuple or len(set(names)) != len(names):
                raise ValueError("Expected an ordered tuple of unique tool names.")
            for name in names:
                require_durable_clean_nonblank(name, "tool name")
        if tuple(n for n in self.catalogue if n in self.additions) != self.additions:
            raise ValueError("Approved additions must follow registration order.")


_Setting = StandingDeployment | Literal["strict"] | None


def _json(value: Any) -> str:
    return canonical_durable_json_bytes(value, "standing enrollment").decode()


def _key(
    scope: _Scope,
    pin: _Pin,
    *,
    instance: str | None = None,
    event: str | None = None,
    stage: str | None = None,
) -> str:
    binding = current_binding()
    material = [
        "cayu.standing.enrollment.v1",
        list(scope),
        None if binding is None else binding_sha256(binding),
        pin.agent_name,
        pin.session_id,
        instance,
        event,
        pin.intent_sha256 if event is not None else None,
    ]
    if stage is not None:
        material.append(stage)
    return sha256(_json(material).encode()).hexdigest()


class _EnrollmentUnavailable(RuntimeError):
    """A proved delivery must retry publication from its saved election."""


def _must_propagate(error: Exception) -> bool:
    return isinstance(
        error, (PermissionError, ExecutionDeadlineExceeded, TaskClaimLost)
    ) or has_task_execution_settlement_pending(error)


async def _load_registry(
    registry: StandingDeploymentRegistry, key: str, *, publishing: bool
) -> str | None:
    try:
        return await registry.load(key)
    except Exception as error:
        if publishing and not _must_propagate(error) and _task_store_unavailable(error):
            raise _EnrollmentUnavailable from error
        raise


async def _write(
    registry: StandingDeploymentRegistry,
    key: str,
    expected: str | None,
    value: dict[str, Any],
    *,
    publishing: bool = False,
) -> None:
    encoded = _json(value)
    try:
        committed = await registry.compare_and_set(key, expected, encoded)
    except Exception as error:
        if _must_propagate(error):
            raise
        # A lost reply permits one read of the exact value, never a second CAS.
        # Even a custom adapter error can follow a commit. Only transport loss
        # permits deferral when that read cannot establish the outcome.
        can_defer = publishing and _task_store_unavailable(error)
        try:
            actual = await _load_registry(registry, key, publishing=can_defer)
        except Exception as read_error:
            if can_defer or _must_propagate(read_error):
                raise
            raise error from read_error
        if actual == encoded:
            return
        if not can_defer:
            raise
        if actual == expected:
            raise _EnrollmentUnavailable from error
    else:
        if committed or await _load_registry(registry, key, publishing=publishing) == encoded:
            return
    raise PermissionError("Standing enrollment changed concurrently.")


@dataclass(frozen=True, slots=True, kw_only=True)
class _StandingApproval:
    """A live host lease for one pinned delivery, with optional tool adoption."""

    app: CayuApp
    scope: _Scope
    binding: ResourceExecutionBinding | None
    event_key: str
    pin: _Pin
    stage: str | None
    grant: _StandingDeployment | None
    is_current: Callable[[], bool]
    catalogue: tuple[str, ...]
    profile: str

    def require_current(self) -> None:
        if self.binding != current_binding() or self.is_current() is not True:
            raise ResourceAccessDenied()

    def require_submission(self, profile: ExecutionProfileIdentity) -> None:
        self.require_current()
        if isinstance(self.pin, _FirstDeliveryPin):
            profile = execution_profile_with_tool_capability_ceiling(profile, self.catalogue)
        if profile.fingerprint != self.profile:
            raise PermissionError("Standing command differs from its approved profile.")


class _PredecessorMoved(SessionRunFenced):
    """A fresh standing preflight must switch to observation of the original pin."""


async def _check_predecessor(
    app: CayuApp, pin: _SettledDeliveryPin, *, current: Callable[[], bool] | None = None
) -> None:
    snapshot = await _load_authorized_no_write_snapshot(app, pin=pin, context=None)
    if snapshot is None:
        raise PermissionError("Standing session incarnation changed.")
    session = snapshot[0]
    if session.invocation.resource_access != current_binding() or (
        current is not None and current() is not True
    ):
        raise ResourceAccessDenied()
    if session.run_epoch > pin.expected_run_epoch:
        raise _PredecessorMoved("Standing predecessor advanced without a matching delivery.")
    if session.run_epoch < pin.expected_run_epoch:
        raise SessionRunFenced("Standing session regressed behind its pinned predecessor.")


def _prior_enrollment(
    baseline: str,
    scope: _Scope,
    pin: _SettledDeliveryPin,
    previous: _CompletedDeliveryProof | None,
) -> _StandingEnrollment | None:
    """Only an unbroken enrollment may authorize or stage another turn."""
    prior = json.loads(baseline)
    latest = _CompletedDeliveryProof(**prior["latest"])
    creation = _CompletedDeliveryProof(**prior["creation"])
    if (
        latest != previous
        or latest.released_run_epoch != pin.expected_run_epoch
        or latest.session_id != pin.session_id
        or latest.session_instance_id != pin.session_instance_id
    ):
        return None
    catalogue, ceiling = prior["catalogue"], prior["ceiling"]
    if any(
        type(names) is not list
        or any(type(name) is not str for name in names)
        or len(set(names)) != len(names)
        for names in (catalogue, ceiling)
    ):
        raise PermissionError("Invalid standing enrollment catalogue.")
    if "excluded" not in prior:
        # Only the first turn's complete catalogue can prove all exclusions
        # without a cumulative record. Later snapshots have forgotten removals.
        if creation != latest:
            return None
        excluded = sorted(set(catalogue).difference(ceiling))
    else:
        excluded = prior["excluded"]
    if (
        type(excluded) is not list
        or any(type(name) is not str for name in excluded)
        or excluded != sorted(set(excluded))
    ):
        raise PermissionError("Invalid standing tool exclusions.")
    enrollment = _StandingEnrollment(
        scope=scope,
        agent_name=pin.agent_name,
        creation=creation,
        source_catalogue=tuple(catalogue),
        source_ceiling=tuple(ceiling),
        source_profile=prior["profile"],
        excluded=tuple(excluded),
    )
    enrollment.validate(latest)
    return enrollment


@asynccontextmanager
async def _prepare_deployment(
    app: CayuApp,
    deployment: _Setting,
    *,
    scope: _Scope,
    event_key: str,
    pin: _Pin,
    previous: _CompletedDeliveryProof | None,
    labels: dict[str, str] | None = None,
) -> AsyncIterator[_StandingApproval | None]:
    """For fresh deliveries only. The managed owner remains responsible for replay."""
    if deployment is None:
        yield None
        return
    comparison = None
    components: set[Component] = set()
    if isinstance(pin, _SettledDeliveryPin):
        await _check_predecessor(app, pin)
        try:
            comparison = await app._compare_session_execution_profile(pin.session_id)
        except SessionExecutionProfileUnavailable:
            # Comparison reads the session and checkpoint separately.
            await _check_predecessor(app, pin)
            raise
        await _check_predecessor(app, pin)
        if (
            comparison.session.instance_id != pin.session_instance_id
            or comparison.session.run_epoch != pin.expected_run_epoch
        ):
            raise SessionRunFenced("Standing comparison differs from the pinned predecessor.")
        components = set(
            changed_execution_profile_components(
                comparison.stored_profile, comparison.candidate_profile
            )
        )
    tools_changed = bool({Component.DIRECT_TOOLS, Component.TOOL_IMPLEMENTATIONS} & components)
    if deployment == "strict":
        if tools_changed:
            raise PermissionError("Strict standing registration refuses tool changes.")
        yield None
        return
    if type(deployment) is not StandingDeployment:
        raise TypeError("Expected an approved standing deployment or 'strict'.")
    async with deployment.lease(deployment, event_key) as current:
        if current() is not True:
            raise PermissionError("Standing deployment is no longer current.")
        agent = app._get_registered_agent(pin.agent_name)
        names = tuple(tool.name for tool in agent.tool_capabilities)
        if names != deployment.catalogue:
            raise PermissionError("Standing deployment catalogue differs from approval.")
        binding = current_binding()
        active = True

        def is_current() -> bool:
            return active and binding == current_binding() and current() is True

        grant = None
        baseline = None
        enrollment = None
        if isinstance(pin, _FirstDeliveryPin):
            profile = (
                await app.inspect_effective_run_configuration(
                    _first_delivery_request(pin, labels=labels)
                )
            ).execution_profile
        else:
            assert comparison is not None
            if comparison.not_compared:
                raise PermissionError("Standing deployment requires a complete profile comparison.")
            profile = comparison.candidate_profile
            # Native resume decides runtime-only changes without a tool grant or intent.
            runtime_only = (
                comparison.boundary is ExecutionProfileAdmissionBoundary.RESUME
                and components == {Component.RUNTIME}
            )
            if not tools_changed and not runtime_only and profile != comparison.stored_profile:
                raise PermissionError("Standing deployment requires a tool-only change.")
            baseline = await deployment.registry.load(
                _key(scope, pin, instance=pin.session_instance_id)
            )
            await _check_predecessor(app, pin, current=is_current)
            if baseline is not None:
                enrollment = _prior_enrollment(baseline, scope, pin, previous)
                if enrollment is not None and (
                    enrollment.source_profile != comparison.stored_profile.fingerprint
                    or enrollment.source_ceiling
                    != comparison.session.tool_capability_ceiling.tool_names
                ):
                    raise PermissionError("Standing enrollment differs from the saved session.")
        if (
            execution_profile_with_tool_capability_ceiling(profile, names).fingerprint
            != deployment.profile_fingerprint
        ):
            raise PermissionError("Standing deployment profile differs from approval.")
        if tools_changed:
            if enrollment is None or previous is None or not isinstance(pin, _SettledDeliveryPin):
                raise PermissionError("Standing deployment requires continuous prior enrollment.")
            additions = enrollment.eligible_additions(deployment.additions)
            ceiling = enrollment.target_ceiling(names, additions)
            profile = execution_profile_with_tool_capability_ceiling(profile, ceiling.tool_names)
            grant = _StandingDeployment(
                app=app,
                scope=scope,
                enrollment=enrollment,
                binding=binding,
                event_key=event_key,
                pin=pin,
                previous=previous,
                source_profile=enrollment.source_profile,
                target_profile=profile.fingerprint,
                catalogue=names,
                additions=additions,
                revision=deployment.revision,
                actor=deployment.actor.model_copy(deep=True),
                reason=deployment.reason,
                strict=False,
                is_current=lambda candidate: candidate is grant and is_current(),
            )
            # Check this enrollment against the reviewed snapshot. Native preflight
            # validates the full candidate again before any reservation.
            assert comparison is not None
            grant.ceiling(comparison.session)
            grant.require_current()
        target = (
            deployment.profile_fingerprint
            if isinstance(pin, _FirstDeliveryPin)
            else profile.fingerprint
        )
        stage = None
        if enrollment is not None or isinstance(pin, _FirstDeliveryPin):
            record = {
                "revision": deployment.revision,
                "catalogue": list(names),
                "excluded": list(enrollment.excluded) if enrollment else [],
                "profile": target,
                "prior": baseline,
                "grant": grant.grant_sha256 if grant else None,
            }
            # An abandoned preflight must not occupy a later revision's slot.
            stage = sha256(_json(record).encode()).hexdigest()
            await _write(
                deployment.registry, _key(scope, pin, event=event_key, stage=stage), None, record
            )
        approval = _StandingApproval(
            app=app,
            scope=scope,
            binding=binding,
            event_key=event_key,
            pin=pin,
            stage=stage,
            grant=grant,
            is_current=is_current,
            catalogue=names,
            profile=target,
        )
        try:
            if stage is not None and isinstance(pin, _SettledDeliveryPin):
                await _check_predecessor(app, pin, current=is_current)
            approval.require_current()
            yield approval
        finally:
            active = False


async def _load_session_no_write(
    app: CayuApp, sid: str
) -> tuple[Session, dict[str, Any] | None] | None:
    bounds, binding = await current_data_bounds(), current_binding()
    if bounds is None and binding is not None:
        bounds = await effective_bounds(binding, app.resource_access_policy)

    def validate(locked: Session) -> None:
        if bounds is not None:
            bounds.require_action(locked, "inspect_state")
        if binding is not None and binding != locked.invocation.resource_access:
            raise ResourceAccessDenied()

    try:
        return await load_runtime_session_checkpoint_snapshot(
            app._runtime_session_store,
            sid,
            persist_migration=False,
            validate_locked_session=validate,
        )
    except KeyError:
        return None


async def _verified_answer(
    app: CayuApp,
    session: Session,
    checkpoint: dict[str, Any] | None,
    proof: _CompletedDeliveryProof,
    origin: ActiveInvocationExecutionProfile,
) -> bool:
    return proof == await _probe_original_interaction_completion(
        app,
        session=session,
        checkpoint=checkpoint,
        active_profile=origin,
        recheck_snapshot=lambda: _load_session_no_write(app, session.id),
    )


async def _publish_enrollment(
    app: CayuApp,
    deployment: _Setting,
    *,
    scope: _Scope,
    event_key: str,
    pin: _Pin,
    proof: _CompletedDeliveryProof,
    stage: str | None,
) -> None:
    """Publish only the managed owner's verified proof, including after lost replies."""
    if stage is None:
        return
    if not isinstance(deployment, StandingDeployment):
        raise _EnrollmentUnavailable("The winning stage needs its deployment registry.")
    registry = deployment.registry
    staged = await _load_registry(
        registry, _key(scope, pin, event=event_key, stage=stage), publishing=True
    )
    if staged is None or sha256(staged.encode()).hexdigest() != stage:
        raise PermissionError("Standing enrollment lacks its winning revision.")
    record = json.loads(staged)
    prior = record.pop("prior")
    first = isinstance(pin, _FirstDeliveryPin)
    if (
        isinstance(pin, _SettledDeliveryPin)
        and pin.session_instance_id != proof.session_instance_id
    ):
        raise PermissionError("Standing session incarnation changed.")
    epoch = 1 if isinstance(pin, _FirstDeliveryPin) else pin.expected_run_epoch + 1
    if (
        proof.session_id != pin.session_id
        or proof.admitted_run_epoch != epoch
        or not proof.valid_epochs()
        or first != (prior is None)
    ):
        raise PermissionError("Standing completion differs from its pinned admission.")
    snapshot = await _load_session_no_write(app, proof.session_id)
    if snapshot is None:
        raise PermissionError("Standing session is missing.")
    session, checkpoint = snapshot
    origin = proof.original_admission(checkpoint)
    if (
        origin is None
        or session.instance_id != proof.session_instance_id
        or origin.result_session.agent_name != pin.agent_name
        or origin.result_session.invocation.resource_access != current_binding()
        or (
            execution_profile_with_tool_capability_ceiling(
                origin.active_profile.profile, record["catalogue"]
            )
            if first
            else origin.active_profile.profile
        ).fingerprint
        != record["profile"]
        or (
            proof.released_run_epoch != epoch + 1
            and not await _verified_answer(app, session, checkpoint, proof, origin.active_profile)
        )
    ):
        raise PermissionError("Standing enrollment lacks matching admission evidence.")
    record["ceiling"] = list(origin.result_session.tool_capability_ceiling.tool_names)
    if not set(record["ceiling"]).issubset(record["catalogue"]):
        raise PermissionError("Standing admission exceeds the approved catalogue.")
    if "excluded" in record:
        # Compatible reuse can run the approved candidate while retaining the
        # previous expectation. Read both from the winning admission receipt.
        record["profile"] = execution_profile_from_session_metadata(
            origin.result_session.metadata
        ).fingerprint
        excluded = set(record["excluded"])
        if not excluded.isdisjoint(record["ceiling"]):
            raise PermissionError("Standing admission restored an excluded tool.")
        excluded.update(set(record["catalogue"]).difference(record["ceiling"]))
        record["excluded"] = sorted(excluded)
    else:
        # A lost reply must replay the exact value written for an older stage.
        record["profile"] = origin.active_profile.profile.fingerprint
    record["latest"] = asdict(proof)
    record["creation"] = asdict(proof) if first else json.loads(prior)["creation"]
    await _write(
        registry,
        _key(scope, pin, instance=proof.session_instance_id),
        prior,
        record,
        publishing=True,
    )
