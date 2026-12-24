"""Private durable task-step delivery owner and reusable managed worker entry.

Coordinates one restartable, unattached root task with ``app.task_step_store``
(``TaskSteps``) and the private first/settled runtime delivery paths so that at
most one fresh submission can occur across restarts and only exact original-turn
completion proof counts as completed.
"""

from __future__ import annotations

from dataclasses import asdict, astuple, dataclass
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from cayu._clock import normalize_utc_datetime
from cayu._resource_access_binding import ResourceExecutionBinding
from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import canonical_durable_json_bytes, require_durable_clean_nonblank
from cayu.deadlines import current_execution_deadline
from cayu.resource_access import (
    _runtime_owned_store_access,
    current_binding,
    current_execution_labels,
    effective_bounds,
)
from cayu.runtime._delivery_outcome import _CompletedDeliveryProof, _FailedDeliveryProof
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryConflict,
    _FirstDeliveryElection,
    _FirstDeliveryPin,
    _FirstDeliveryPreparation,
    _FirstDeliveryProbeResult,
    _FirstDeliveryProbeStatus,
    _FirstDeliveryUncertain,
    _probe_first_text_delivery,
)
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _load_authorized_no_write_snapshot,
    _probe_settled_delivery,
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
    _SettledDeliveryPreparation,
    _SettledDeliveryProbeResult,
    _SettledDeliveryProbeStatus,
    _SettledDeliveryUncertain,
)
from cayu.sessions._invocation_lifecycle import InvocationCreationExpectation
from cayu.sessions.authority import (
    SessionRunFenced,
    _require_raw_sha256_digest,
)
from cayu.sessions.authority import (
    _validated_runtime_publication_json_equal as _strict_json_equal,
)
from cayu.sessions.records import SessionStatus
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.records import Task, TaskStatus, copy_task
from cayu.tasks.steps import TaskStepClaim, TaskStepRecord, TaskStepStore, task_steps
from cayu.tasks.store import TaskStore

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.collaboration.access import CollaborationAccessContext
    from cayu.standing_deployment import _StandingApproval

_INPUT_SCHEMA = "cayu.managed-text-delivery.v1"
_STEP_KEY_SCHEMA = "cayu.managed-text-delivery-step.v1"
_ROUTING_SCHEMA = "cayu.managed-text-delivery-routing.v1"
_STEP_NAME_PREFIX = "managed-delivery:"


class _ManagedDeliveryError(RuntimeError):
    """Base failure for durable managed text delivery ownership."""


class _ManagedDeliveryInputError(ValueError):
    """Task input, routing scope, pin, or root-task shape is invalid or drifted."""


class _ManagedDeliveryOwnershipError(_ManagedDeliveryError):
    """Task claim, lease, worker, generation, or step store authority is missing or lost."""


class _ManagedDeliveryStateError(_ManagedDeliveryError):
    """Durable task-step claim or saved preparation record is corrupt or conflicting."""


class _ManagedDeliveryKind(StrEnum):
    FIRST = "first"
    SETTLED = "settled"


class _ManagedDeliveryStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    ADMITTED = "admitted"
    SUPERSEDED = "superseded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class _ManagedDeliveryScope:
    """Trusted host-configured namespaces isolating durable delivery ownership."""

    task_store_namespace: str
    session_store_namespace: str
    caller_scope: str
    access_scope: str

    def __post_init__(self) -> None:
        require_durable_clean_nonblank(self.task_store_namespace, "task_store_namespace")
        require_durable_clean_nonblank(self.session_store_namespace, "session_store_namespace")
        require_durable_clean_nonblank(self.caller_scope, "caller_scope")
        require_durable_clean_nonblank(self.access_scope, "access_scope")


@dataclass(frozen=True, slots=True)
class _ManagedDeliveryOutcome:
    """Content-free outcome for one managed text delivery attempt."""

    status: _ManagedDeliveryStatus
    kind: _ManagedDeliveryKind
    event_key: str
    session_id: str
    elected: bool
    admitted_run_epoch: int | None = None
    interaction_id: str | None = None
    completion: _CompletedDeliveryProof | None = None
    failure: _FailedDeliveryProof | None = None
    step_claim: TaskStepClaim | None = None

    def to_result_dict(self) -> dict[str, Any]:
        proof = self.completion
        terminal = proof or self.failure
        return {
            "status": self.status.value,
            "kind": self.kind.value,
            "event_key": self.event_key,
            "session_id": self.session_id,
            "elected": self.elected,
            "admitted_run_epoch": self.admitted_run_epoch,
            "interaction_id": self.interaction_id,
            "completed_turn_proved": proof is not None,
            "completion_event_id": None if proof is None else proof.completion_event_id,
            "released_run_epoch": None if terminal is None else terminal.released_run_epoch,
        }


def _routing_scope_sha256(scope: _ManagedDeliveryScope) -> str:
    body = {
        "schema": _ROUTING_SCHEMA,
        "task_store_namespace": scope.task_store_namespace,
        "session_store_namespace": scope.session_store_namespace,
        "caller_scope": scope.caller_scope,
        "access_scope": scope.access_scope,
    }
    return sha256(canonical_durable_json_bytes(body, "managed delivery routing")).hexdigest()


def _managed_delivery_task_input(
    *,
    event_key: str,
    pin: _FirstDeliveryPin | _SettledDeliveryPin,
    scope: _ManagedDeliveryScope,
) -> dict[str, Any]:
    """Build canonical immutable TaskCreate.input binding event, pin, intent, and routing."""
    if type(scope) is not _ManagedDeliveryScope:
        raise _ManagedDeliveryInputError("scope must be a _ManagedDeliveryScope.")
    event_key = require_durable_clean_nonblank(event_key, "event_key")
    if type(pin) is _FirstDeliveryPin:
        kind = _ManagedDeliveryKind.FIRST
        pin_data: dict[str, Any] = {
            "session_id": pin.session_id,
            "agent_name": pin.agent_name,
            "text": pin.text,
        }
    elif type(pin) is _SettledDeliveryPin:
        kind = _ManagedDeliveryKind.SETTLED
        pin_data = {
            "session_id": pin.session_id,
            "session_instance_id": pin.session_instance_id,
            "expected_run_epoch": pin.expected_run_epoch,
            "agent_name": pin.agent_name,
            "text": pin.text,
        }
    else:
        raise _ManagedDeliveryInputError("pin must be a _FirstDeliveryPin or _SettledDeliveryPin.")
    return {
        "schema": _INPUT_SCHEMA,
        "kind": kind.value,
        "event_key": event_key,
        "routing_sha256": _routing_scope_sha256(scope),
        "intent_sha256": pin.intent_sha256,
        "pin": pin_data,
    }


_FIRST_PIN_KEYS = frozenset({"session_id", "agent_name", "text"})
_SETTLED_PIN_KEYS = frozenset(
    {"session_id", "session_instance_id", "expected_run_epoch", "agent_name", "text"}
)
_FIRST_PREP_KEYS = frozenset(
    {"session_id", "intent_sha256", "reservation_id", "attempt_nonce", "expectation"}
)
_ADOPTION_FINGERPRINT_KEY = "adoption_request_fingerprint"
_SETTLED_PREP_KEYS = frozenset(
    {
        "session_id",
        "session_instance_id",
        "expected_run_epoch",
        "intent_sha256",
        "reservation_id",
        "command_sha256",
        "profile_sha256",
        "interaction_id",
        "attempt_nonce",
    }
)


def _require_sha256(value: object, name: str) -> str:
    try:
        _require_raw_sha256_digest(value)
    except ValueError as exc:
        raise _ManagedDeliveryInputError(f"{name} must be a lowercase SHA-256 digest.") from exc
    return cast("str", value)


def _parse_task_input(
    raw: dict[str, Any], scope: _ManagedDeliveryScope
) -> tuple[_ManagedDeliveryKind, str, _FirstDeliveryPin | _SettledDeliveryPin]:
    expected_keys = {"schema", "kind", "event_key", "routing_sha256", "intent_sha256", "pin"}
    if type(raw) is not dict or set(raw) != expected_keys or raw.get("schema") != _INPUT_SCHEMA:
        raise _ManagedDeliveryInputError("Task input does not match managed delivery schema.")
    if raw.get("routing_sha256") != _routing_scope_sha256(scope):
        raise _ManagedDeliveryInputError("Task routing namespace conflicts with configured scope.")
    intent_sha256 = _require_sha256(raw.get("intent_sha256"), "intent_sha256")
    try:
        kind = _ManagedDeliveryKind(raw["kind"])
        event_key = require_durable_clean_nonblank(raw["event_key"], "event_key")
    except (TypeError, ValueError) as exc:
        raise _ManagedDeliveryInputError("Task input has invalid kind or event_key.") from exc
    pin_raw = raw.get("pin")
    expected_pin = _FIRST_PIN_KEYS if kind is _ManagedDeliveryKind.FIRST else _SETTLED_PIN_KEYS
    if type(pin_raw) is not dict or set(pin_raw) != expected_pin:
        raise _ManagedDeliveryInputError("Task input pin fields are invalid.")
    pin_cls: Any = _FirstDeliveryPin if kind is _ManagedDeliveryKind.FIRST else _SettledDeliveryPin
    try:
        pin = pin_cls(**pin_raw, intent_sha256=intent_sha256)
    except (TypeError, ValueError) as exc:
        raise _ManagedDeliveryInputError("Task input pin failed validation.") from exc
    return kind, event_key, pin


def _delivery_step_name(
    *,
    scope: _ManagedDeliveryScope,
    binding: ResourceExecutionBinding | None,
    task: Task,
    event_key: str,
) -> str:
    payload = {
        "schema": _STEP_KEY_SCHEMA,
        "task_store_namespace": scope.task_store_namespace,
        "session_store_namespace": scope.session_store_namespace,
        "caller_scope": scope.caller_scope,
        "access_scope": scope.access_scope,
        "binding": None if binding is None else [binding.authority, binding.subject],
        "task_id": task.id,
        "root_invocation_id": task.invocation.root_invocation_id,
        "event_key": event_key,
    }
    digest = sha256(canonical_durable_json_bytes(payload, "managed delivery step key")).hexdigest()
    return _STEP_NAME_PREFIX + digest


def _is_unattached_root(task: Task) -> bool:
    return (
        task.session_id is None
        and task.session_instance_id is None
        and task.parent_task_id is None
        and task.interrupted_handoff_id is None
        and task.retry_series is None
    )


def _validate_unattached_root_task(task: Task, worker_id: str) -> None:
    if type(task) is not Task:
        raise _ManagedDeliveryInputError("task must be a Task.")
    require_durable_clean_nonblank(worker_id, "worker_id")
    if not _is_unattached_root(task):
        raise _ManagedDeliveryInputError(
            "Managed delivery requires one unattached root task without retry-series lineage."
        )
    if (
        task.status is not TaskStatus.CLAIMED
        or task.worker_id != worker_id
        or task.claim_generation is None
        or task.claim_generation < 1
        or task.lease_expires_at is None
    ):
        raise _ManagedDeliveryOwnershipError("Task is not actively claimed by this worker.")


async def _verify_live_task_claim(
    *,
    task_store: TaskStore,
    task: Task,
    worker_id: str,
    task_labels: dict[str, str],
) -> None:
    if task_store.supports_lease_clock is not True:
        raise _ManagedDeliveryOwnershipError(
            "Managed text delivery requires a task store with supports_lease_clock."
        )
    async with _runtime_owned_store_access():
        live = await task_store.load_task(task.id)
        try:
            store_now = normalize_utc_datetime(await task_store.lease_clock(), "lease_clock")
        except (NotImplementedError, TypeError, ValueError) as exc:
            raise _ManagedDeliveryOwnershipError(
                "Task store lease_clock returned an unusable timestamp."
            ) from exc
    if (
        live is None
        or live.id != task.id
        or not _is_unattached_root(live)
        or live.status is not TaskStatus.CLAIMED
        or live.status_reason == "cancellation_requested"
        or live.worker_id != worker_id
        or live.claim_generation != task.claim_generation
        or live.lease_expires_at is None
        or normalize_utc_datetime(live.lease_expires_at, "lease_expires_at") <= store_now
        or live.invocation.root_invocation_id != task.invocation.root_invocation_id
        or live.invocation.resource_access != task.invocation.resource_access
        or live.invocation.access_labels != task_labels
        or not _strict_json_equal(live.input, task.input)
    ):
        raise _ManagedDeliveryOwnershipError(
            "Task claim, lease, generation, root identity, labels, or immutable input changed."
        )


def _serialize_preparation(
    prep: _FirstDeliveryPreparation | _SettledDeliveryPreparation,
) -> dict[str, Any]:
    data = asdict(prep)
    if isinstance(prep, _FirstDeliveryPreparation):
        data["expectation"] = prep.expectation.model_dump(mode="json")
    elif data.get(_ADOPTION_FINGERPRINT_KEY) is None:
        data.pop(_ADOPTION_FINGERPRINT_KEY, None)
    return data


def _deserialize_preparation(
    kind: _ManagedDeliveryKind,
    raw: object,
    *,
    pin: _FirstDeliveryPin | _SettledDeliveryPin,
    reservation_id: str,
    attempt_nonce: str,
) -> _FirstDeliveryPreparation | _SettledDeliveryPreparation:
    shapes = (
        (_FIRST_PREP_KEYS,)
        if kind is _ManagedDeliveryKind.FIRST
        else (_SETTLED_PREP_KEYS, _SETTLED_PREP_KEYS | {_ADOPTION_FINGERPRINT_KEY})
    )
    if type(raw) is not dict or raw.keys() not in shapes:
        raise _ManagedDeliveryStateError("Saved delivery preparation has invalid shape.")
    mapping = cast("dict[str, Any]", raw)
    try:
        if kind is _ManagedDeliveryKind.FIRST:
            parsed = dict(mapping)
            parsed["expectation"] = InvocationCreationExpectation.model_validate(
                mapping["expectation"]
            )
            prep: _FirstDeliveryPreparation | _SettledDeliveryPreparation = (
                _FirstDeliveryPreparation(**parsed)
            )
        else:
            prep = _SettledDeliveryPreparation(**mapping)
    except (TypeError, ValueError) as exc:
        raise _ManagedDeliveryStateError("Saved delivery preparation is corrupt.") from exc
    if not _strict_json_equal(raw, _serialize_preparation(prep)):
        raise _ManagedDeliveryStateError("Saved delivery preparation is not canonical.")
    if (
        prep.reservation_id != reservation_id
        or prep.attempt_nonce != attempt_nonce
        or prep.intent_sha256 != pin.intent_sha256
        or prep.session_id != pin.session_id
    ):
        raise _ManagedDeliveryStateError("Saved preparation conflicts with step claim authority.")
    if isinstance(pin, _SettledDeliveryPin) and (
        not isinstance(prep, _SettledDeliveryPreparation)
        or prep.session_instance_id != pin.session_instance_id
        or prep.expected_run_epoch != pin.expected_run_epoch
    ):
        raise _ManagedDeliveryStateError("Saved settled preparation conflicts with target pin.")
    return prep


class _TaskStepDeliveryOwner:
    """Durable TaskSteps owner adapter for both first and settled text delivery."""

    def __init__(
        self,
        *,
        step_store: TaskStepStore,
        task: Task,
        worker_id: str,
        kind: _ManagedDeliveryKind,
        scope: _ManagedDeliveryScope,
        event_key: str,
        pin: _FirstDeliveryPin | _SettledDeliveryPin,
        app: CayuApp,
        task_store: TaskStore,
        context: CollaborationAccessContext | None,
        approval: _StandingApproval | None = None,
        replay_only: bool = False,
    ) -> None:
        if approval is not None:
            if replay_only:
                raise _ManagedDeliveryInputError("Replay cannot submit a deployment.")
            if (
                approval.app is not app
                or approval.scope != astuple(scope)
                or approval.event_key != event_key
                or approval.binding != task.invocation.resource_access
                or approval.pin != pin
            ):
                raise _ManagedDeliveryInputError("Approval does not match the delivery.")
        self._approval = approval
        self._replay_only = replay_only
        self._slot = task_steps(step_store, task)
        self._task = copy_task(task)
        self._worker_id = worker_id
        self._kind = kind
        self._step_name = _delivery_step_name(
            scope=scope, binding=task.invocation.resource_access, task=task, event_key=event_key
        )
        self._pin = pin
        self._app = app
        self._task_store = task_store
        self._context = context
        self._binding = task.invocation.resource_access
        self._task_labels = dict(task.invocation.access_labels)
        # First delivery inherits task labels. Resume uses the stored session's labels.
        self._session_labels = self._task_labels
        self._claim: TaskStepClaim | None = None
        self._nonce: str | None = None
        self.step_claim: TaskStepClaim | None = None
        self.elected: bool = False
        self.saved_preparation: _FirstDeliveryPreparation | _SettledDeliveryPreparation | None = (
            None
        )

    def first_request_labels(self) -> dict[str, str] | None:
        # Bound runs inherit their labels through the native execution context.
        return dict(self._task_labels) if self._binding is None else None

    def _require_context(self, labels: dict[str, str]) -> None:
        if current_binding() != self._binding or (
            self._binding is not None and current_execution_labels() != labels
        ):
            raise ResourceAccessDenied()
        refuse_run_after_task_cancellation()
        current_execution_deadline().require_admission(
            "run" if self._kind is _ManagedDeliveryKind.FIRST else "resume"
        )

    async def check_live(self, *, preparing: bool = False, fresh: bool = False) -> None:
        # The resume producer runs under guard_stream with the session's labels.
        # Task ownership and the worker's grant always use the task's own labels.
        labels = self._session_labels if preparing else self._task_labels
        self._require_context(labels)
        if self._binding is not None:
            policy = self._app.resource_access_policy
            tasks = await effective_bounds(self._binding, policy, kind="tasks")
            if not tasks.matches(self._task_labels) or not tasks.matches(
                self._task_labels, "execute"
            ):
                raise ResourceAccessDenied()
            if fresh or preparing:
                sessions = await effective_bounds(self._binding, policy)
                if (
                    not sessions.matches(self._session_labels)
                    or not sessions.matches(self._session_labels, "execute")
                    or not sessions.matches(self._session_labels, "inspect_state")
                    or (
                        self._kind is _ManagedDeliveryKind.FIRST
                        and not sessions.matches(self._session_labels, "create")
                    )
                ):
                    raise ResourceAccessDenied()
        await _verify_live_task_claim(
            task_store=self._task_store,
            task=self._task,
            worker_id=self._worker_id,
            task_labels=self._task_labels,
        )
        self._require_context(labels)

    async def _preflight_settled(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection | None:
        snapshot = await _load_authorized_no_write_snapshot(
            self._app, pin=pin, context=self._context
        )
        if (
            snapshot is None
            or snapshot[0].id != pin.session_id
            or snapshot[0].instance_id != pin.session_instance_id
        ):
            raise SessionRunFenced("Pinned session incarnation changed.")
        session = snapshot[0]
        if session.invocation.resource_access != self._binding:
            raise ResourceAccessDenied()
        if session.run_epoch != pin.expected_run_epoch:
            # A concurrent winner may have advanced this exact predecessor
            # between our empty claim read and the authorized snapshot.
            if session.run_epoch > pin.expected_run_epoch:
                winner = await self.lookup_delivery(pin)
                if winner is not None:
                    return winner
            raise SessionRunFenced("Pinned session predecessor epoch changed.")
        if session.status is not SessionStatus.COMPLETED:
            raise _SettledDeliveryConflict("Settled delivery requires a completed predecessor.")
        self._session_labels = dict(session.labels)
        return None

    async def _begin(self, nonce: str) -> TaskStepClaim:
        generation = self._task.claim_generation
        stage_step = f"{self._step_name}:deployment:g{generation}"
        metadata = {
            "schema": 1,
            "kind": self._kind.value,
            "intent": self._pin.intent_sha256,
            "nonce": nonce,
            "worker": self._worker_id,
            "generation": generation,
        }
        approval = self._approval
        if approval is not None and approval.stage is not None:
            await self.check_live(fresh=True)
            approval.require_current()
            saved = await self._slot.save(stage_step, approval.stage)
            if (
                saved.task_id != self._task.id
                or saved.step != stage_step
                or saved.result != approval.stage
            ):
                raise _ManagedDeliveryStateError("Pinned deployment changed before election.")
            metadata["stage"] = approval.stage
        elif await self._slot.load(stage_step) is not None:
            raise _ManagedDeliveryStateError("Pinned deployment approval missing.")
        await self.check_live(fresh=True)
        if approval is not None:
            approval.require_current()
        return await self._slot.begin(self._step_name, metadata)

    async def lookup_delivery(self, pin: _SettledDeliveryPin) -> _SettledDeliveryElection | None:
        """Observe a settled reservation after predecessor drift without electing."""
        if self._kind is not _ManagedDeliveryKind.SETTLED or type(pin) is not _SettledDeliveryPin:
            raise _ManagedDeliveryInputError("Lookup requires a settled delivery pin.")
        return await self._lookup_existing(pin)

    async def elect_delivery(self, pin: Any) -> Any:
        existing = await self._lookup_existing(pin)
        if existing is not None:
            return existing
        if self._replay_only:
            raise _ManagedDeliveryStateError("Replay lost its saved delivery claim.")
        if isinstance(self._pin, _SettledDeliveryPin):
            winner = await self._preflight_settled(self._pin)
            if winner is not None:
                return winner
        nonce = uuid4().hex
        claim = await self._begin(nonce)
        return await self._read_election(claim, nonce=nonce)

    async def _lookup_existing(self, pin: _FirstDeliveryPin | _SettledDeliveryPin) -> Any:
        await self.check_live()
        if type(pin) is not type(self._pin) or pin != self._pin:
            raise _ManagedDeliveryInputError("Delivery pin drifted from immutable task input.")
        # Read preparation first so a concurrent winner can publish its claim
        # and preparation between these reads without looking like an orphan.
        prior = await self._slot.load(self._step_name)
        claim = await self._slot.claim(self._step_name)
        if claim is None:
            await self.check_live()
            if prior is not None:
                raise _ManagedDeliveryStateError("Saved preparation lost its delivery claim.")
            return None
        return await self._read_election(claim, prior=prior)

    async def _read_election(
        self, claim: TaskStepClaim, *, prior: TaskStepRecord | None = None, nonce: str | None = None
    ) -> Any:
        if (
            claim.task_id != self._task.id
            or claim.step != self._step_name
            or (claim.acquired and nonce is None)
        ):
            raise _ManagedDeliveryStateError("Delivery claim conflicts with its scoped step.")
        data = claim.data
        if (
            type(data) is not dict
            or data.keys() - {"stage"}
            != {"schema", "kind", "intent", "nonce", "worker", "generation"}
            or type(data["schema"]) is not int
            or data["schema"] != 1
            or data["kind"] != self._kind.value
            or type(data["generation"]) is not int
            or not 1 <= data["generation"] <= self._task.claim_generation
            or (
                claim.acquired
                and (
                    data["worker"] != self._worker_id
                    or data["generation"] != self._task.claim_generation
                )
            )
        ):
            raise _ManagedDeliveryStateError("Stored delivery claim record is malformed.")
        try:
            require_durable_clean_nonblank(claim.token, "reservation_id")
            require_durable_clean_nonblank(data["nonce"], "nonce")
            require_durable_clean_nonblank(data["worker"], "worker")
            _require_raw_sha256_digest(data["intent"])
        except ValueError as exc:
            raise _ManagedDeliveryStateError("Stored delivery claim record is malformed.") from exc
        if data["intent"] != self._pin.intent_sha256:
            conflict_cls = (
                _FirstDeliveryConflict
                if self._kind is _ManagedDeliveryKind.FIRST
                else _SettledDeliveryConflict
            )
            raise conflict_cls("Stored delivery claim intent conflicts with caller pin.")
        # A competing winner may have used a different generation and revision.
        stage = data.get("stage")
        if claim.acquired and stage != (self._approval.stage if self._approval else None):
            raise _ManagedDeliveryStateError("Fresh claim changed the approved deployment.")
        if "stage" in data:
            generation = data["generation"]
            try:
                _require_raw_sha256_digest(stage)
            except ValueError as exc:
                raise _ManagedDeliveryStateError("Invalid deployment stage.") from exc
            stage_step = f"{self._step_name}:deployment:g{generation}"
            saved = await self._slot.load(stage_step)
            if (
                saved is None
                or saved.task_id != self._task.id
                or saved.step != stage_step
                or saved.result != stage
            ):
                raise _ManagedDeliveryStateError("Winning deployment stage is missing or changed.")
        if prior is None:
            # A competing worker may have saved preparation during election.
            prior = await self._slot.load(self._step_name)
        if prior is not None and (prior.task_id != self._task.id or prior.step != self._step_name):
            raise _ManagedDeliveryStateError("Delivery preparation belongs to another step.")
        await self.check_live(fresh=claim.acquired)
        self.step_claim = claim
        election_cls: Any = (
            _FirstDeliveryElection
            if self._kind is _ManagedDeliveryKind.FIRST
            else _SettledDeliveryElection
        )
        if claim.acquired:
            if data["nonce"] != nonce or prior is not None:
                raise _ManagedDeliveryStateError("Fresh claim collided with existing step state.")
            self._claim = claim
            self._nonce = nonce
            self.elected = True
            return election_cls(elected=True, reservation_id=claim.token, attempt_nonce=nonce)
        prep = (
            None
            if prior is None
            else _deserialize_preparation(
                self._kind,
                prior.result,
                pin=self._pin,
                reservation_id=claim.token,
                attempt_nonce=data["nonce"],
            )
        )
        return election_cls(elected=False, reservation_id=claim.token, preparation=prep)

    async def acknowledge_preparation(self, election: Any, preparation: Any) -> Any:
        self._require_context(self._session_labels)
        live_claim = await self._slot.claim(self._step_name)
        if (
            self._claim is None
            or not self._claim.acquired
            or self._nonce is None
            or live_claim is None
            or type(live_claim.data) is not dict
            or live_claim.token != self._claim.token
            or live_claim.token != election.reservation_id
            or live_claim.token != preparation.reservation_id
            or not _strict_json_equal(live_claim.data, self._claim.data)
            or live_claim.data.get("nonce") != self._nonce
            or preparation.attempt_nonce != self._nonce
            or preparation.intent_sha256 != self._pin.intent_sha256
        ):
            raise _ManagedDeliveryStateError("Preparation does not match live winning claim.")
        await self.check_live(preparing=True)
        payload = _serialize_preparation(preparation)
        saved = await self._slot.save(self._step_name, payload)
        if (
            saved.task_id != self._task.id
            or saved.step != self._step_name
            or not _strict_json_equal(saved.result, payload)
        ):
            raise _ManagedDeliveryStateError("Preparation slot already held different evidence.")
        confirmed = await self._slot.claim(self._step_name)
        if (
            confirmed is None
            or confirmed != live_claim
            or not _strict_json_equal(confirmed.data, live_claim.data)
        ):
            raise _ManagedDeliveryStateError("Delivery claim changed while saving preparation.")
        await self.check_live(preparing=True)
        self.saved_preparation = preparation
        return preparation


def _outcome_from_probe(
    *,
    kind: _ManagedDeliveryKind,
    event_key: str,
    session_id: str,
    elected: bool,
    step_claim: TaskStepClaim | None,
    probe: _FirstDeliveryProbeResult | _SettledDeliveryProbeResult,
) -> _ManagedDeliveryOutcome:
    admitted_epoch: int | None = None
    interaction_id: str | None = None
    status = _ManagedDeliveryStatus.UNKNOWN
    if isinstance(probe, _FirstDeliveryProbeResult):
        if probe.status is _FirstDeliveryProbeStatus.ADMITTED:
            status = _ManagedDeliveryStatus.ADMITTED
            admitted_epoch = 1
            interaction_id = None if probe.proof is None else probe.proof.expectation.interaction_id
    elif probe.status is _SettledDeliveryProbeStatus.ADMITTED:
        status = _ManagedDeliveryStatus.ADMITTED
        admitted_epoch = probe.admitted_run_epoch
        interaction_id = probe.interaction_id
    elif probe.status is _SettledDeliveryProbeStatus.SUPERSEDED:
        status = _ManagedDeliveryStatus.SUPERSEDED
        admitted_epoch = probe.admitted_run_epoch
    failure = None
    completion = None
    if status is _ManagedDeliveryStatus.ADMITTED:
        if isinstance(probe.terminal, _FailedDeliveryProof):
            failure = probe.terminal
            status = _ManagedDeliveryStatus.FAILED
        elif probe.completion is not None:
            completion = probe.completion
            status = _ManagedDeliveryStatus.COMPLETED
    return _ManagedDeliveryOutcome(
        status=status,
        kind=kind,
        event_key=event_key,
        session_id=session_id,
        elected=elected,
        admitted_run_epoch=admitted_epoch,
        interaction_id=interaction_id,
        completion=completion,
        failure=failure,
        step_claim=step_claim,
    )


async def _execute_managed_text_delivery(
    app: CayuApp,
    task_store: TaskStore,
    task: Task,
    worker_id: str,
    *,
    scope: _ManagedDeliveryScope,
    kind: _ManagedDeliveryKind,
    event_key: str,
    pin: _FirstDeliveryPin | _SettledDeliveryPin,
    context: CollaborationAccessContext | None = None,
    approval: _StandingApproval | None = None,
    replay_only: bool = False,
    standing_turn: bool = False,
) -> _ManagedDeliveryOutcome:
    """Inner sender using an already-validated pin while preserving original task ownership."""
    step_store = app.task_step_store
    if not isinstance(step_store, TaskStepStore):
        raise _ManagedDeliveryOwnershipError(
            "Managed text delivery requires a configured app.task_step_store."
        )
    if kind is _ManagedDeliveryKind.FIRST and context is not None:
        raise _ManagedDeliveryInputError("First root delivery does not accept participant context.")
    owner = _TaskStepDeliveryOwner(
        step_store=step_store,
        task=task,
        worker_id=worker_id,
        kind=kind,
        scope=scope,
        event_key=event_key,
        pin=pin,
        app=app,
        task_store=task_store,
        context=context,
        approval=approval,
        replay_only=replay_only,
    )
    await owner.check_live()
    try:
        if kind is _ManagedDeliveryKind.FIRST:
            probe: (
                _FirstDeliveryProbeResult | _SettledDeliveryProbeResult | None
            ) = await _deliver_first_text_run(
                app,
                owner,
                pin=cast("_FirstDeliveryPin", pin),
                task_labels=owner.first_request_labels(),
                replay_only=replay_only,
                approval=approval,
            )
        else:
            probe = await _deliver_settled_text_resume(
                app,
                owner,
                pin=cast("_SettledDeliveryPin", pin),
                context=context,
                deployment=approval.grant if approval else None,
                approval=approval,
                standing_turn=standing_turn and not replay_only,
            )
    except (_FirstDeliveryUncertain, _SettledDeliveryUncertain) as exc:
        cause = exc.__cause__
        if isinstance(
            cause,
            (
                ResourceAccessDenied,
                _ManagedDeliveryInputError,
                _ManagedDeliveryOwnershipError,
                _ManagedDeliveryStateError,
                SessionRunFenced,
            ),
        ):
            raise cause from exc
        raise

    if probe is None:
        await owner.check_live()
        if owner.saved_preparation is None:
            return _ManagedDeliveryOutcome(
                status=_ManagedDeliveryStatus.UNKNOWN,
                kind=kind,
                event_key=event_key,
                session_id=pin.session_id,
                elected=owner.elected,
                step_claim=owner.step_claim,
            )
        if kind is _ManagedDeliveryKind.FIRST:
            probe = await _probe_first_text_delivery(
                app,
                pin=cast("_FirstDeliveryPin", pin),
                preparation=cast("_FirstDeliveryPreparation", owner.saved_preparation),
            )
        else:
            probe = await _probe_settled_delivery(
                app,
                pin=cast("_SettledDeliveryPin", pin),
                preparation=cast("_SettledDeliveryPreparation", owner.saved_preparation),
                context=context,
            )
    await owner.check_live()
    return _outcome_from_probe(
        kind=kind,
        event_key=event_key,
        session_id=pin.session_id,
        elected=owner.elected,
        step_claim=owner.step_claim,
        probe=probe,
    )


async def _run_managed_text_delivery(
    app: CayuApp,
    task_store: TaskStore,
    task: Task,
    worker_id: str,
    *,
    scope: _ManagedDeliveryScope,
    delivery_input: dict[str, Any] | None = None,
    context: CollaborationAccessContext | None = None,
    approval: _StandingApproval | None = None,
    replay_only: bool = False,
    standing_turn: bool = False,
) -> _ManagedDeliveryOutcome:
    """Run or observe one durable task-owned first/settled text delivery.

    When ``delivery_input`` is supplied (for example a standing-task pin loaded
    from its first-write task step), the delivery pin and routing scope are
    validated from ``delivery_input`` while live claim, lease, generation, root
    identity, and immutable ``task.input`` checks still validate ``task``.
    """
    if type(scope) is not _ManagedDeliveryScope:
        raise _ManagedDeliveryInputError("scope must be a _ManagedDeliveryScope.")
    if not isinstance(task_store, TaskStore):
        raise _ManagedDeliveryInputError("task_store must be a TaskStore.")
    _validate_unattached_root_task(task, worker_id)
    source = task.input if delivery_input is None else delivery_input
    kind, event_key, pin = _parse_task_input(source, scope)
    return await _execute_managed_text_delivery(
        app,
        task_store,
        task,
        worker_id,
        scope=scope,
        kind=kind,
        event_key=event_key,
        pin=pin,
        context=context,
        approval=approval,
        replay_only=replay_only,
        standing_turn=standing_turn,
    )
