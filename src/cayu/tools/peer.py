"""Send one message along a fixed route between registered standing agents."""

from __future__ import annotations

from dataclasses import astuple
from typing import TYPE_CHECKING, Any

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._validation import require_durable_nonblank
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.knowledge.access import running_session_labels
from cayu.resource_access import _runtime_owned_store_access, current_binding, require_dispatch
from cayu.runtime._first_delivery import _FirstDeliveryPreparation
from cayu.runtime._settled_delivery import _SettledDeliveryPin
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._abandonment_checkpoint import ABANDONED_SESSION_CHECKPOINT_KEY
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.sessions.invocation import InvocationOriginTrust, SessionExecutionSource
from cayu.sessions.records import SessionStatus
from cayu.standing import StandingAgent, StandingScope, _elected_pin, standing_session_id
from cayu.standing_deployment import _load_session_no_write
from cayu.tasks._managed_delivery import (
    _delivery_step_name,
    _deserialize_preparation,
    _ManagedDeliveryKind,
    _ManagedDeliveryOwnershipError,
    _ManagedDeliveryScope,
    _TaskStepDeliveryOwner,
)
from cayu.tasks.handler_cancellation import refuse_run_after_task_cancellation
from cayu.tasks.queries import TaskOrder, TaskQuery
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.steps import TaskStepClaim, TaskSteps
from cayu.tasks.types import declared_concurrency_key
from cayu.tasks.worker import _task_store_unavailable
from cayu.tools.base import (
    MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.tools.reminders import _ConversationTool, _digest

if TYPE_CHECKING:
    from cayu.applications import CayuApp


class PeerMessageTool(_ConversationTool):
    """One host-approved peer on one thread. Bind after both agents are registered."""

    def __init__(
        self, app: CayuApp, *, scope: StandingScope, sender: str, recipient: str, thread_key: str
    ):
        if (
            app.task_store is None
            or not app.task_store.supports_task_creation_operations
            or app.task_step_store is None
        ):
            raise ValueError("Peer messages require exact task creation and a task step store.")
        self._app = app
        self._tasks = app.task_store
        self._steps = app.task_step_store
        self._sessions = app.session_store
        self._scope = scope
        self._thread = thread_key
        self._source = standing_session_id(scope, sender, thread_key)
        self._target = standing_session_id(scope, recipient, thread_key)
        if self._source == self._target:
            raise ValueError("A peer must be another agent.")
        self._pair: tuple[StandingAgent, StandingAgent] | None = None
        super().__init__(
            ToolSpec(
                name="send_peer_message",
                description=(
                    f"Queue a message for {recipient} on the designated thread. "
                    "Acceptance does not confirm processing."
                ),
                parallel_safe=False,
                effect=ToolEffect.IDEMPOTENT,
                max_terminal_payload_bytes=MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES,
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="send_peer_message",
                    behavior_version=_digest([self._source, self._target]),
                    implementation_version="1",
                ),
                input_schema={
                    "type": "object",
                    "properties": {"text": {"type": "string", "minLength": 1}},
                    "required": ["text"],
                    "additionalProperties": False,
                },
            )
        )

    def bind(self, *, sender: StandingAgent, recipient: StandingAgent) -> None:
        """Finish registration once. Both handles must use the declared scope and route."""
        if self._pair is not None:
            raise ValueError("Peer route already bound.")
        self._check_pair(sender, recipient)
        self._pair = sender, recipient

    def _check_pair(self, sender: StandingAgent, recipient: StandingAgent) -> None:
        for agent, sid in ((sender, self._source), (recipient, self._target)):
            if (
                type(agent) is not StandingAgent
                or agent.scope != self._scope
                or agent.session_id(self._thread) != sid
                or agent.task_type.agent_name != agent.agent_name
                or self._app.get_task_type(agent.task_type.name) != agent.task_type
            ):
                raise ResourceAccessDenied()
            sample = agent.task_input(thread_key=self._thread, event_id="check", text="")
            if declared_concurrency_key(agent.task_type, sample) != agent.concurrency_key(
                self._thread
            ):
                raise ResourceAccessDenied()
        tool = self._app.get_agent(sender.agent_name).tools.get(self.name)
        if (
            tool is None
            or tool.tool is not self
            or self._app.task_store is not self._tasks
            or self._app.task_step_store is not self._steps
            or self._app.session_store is not self._sessions
        ):
            raise ResourceAccessDenied()

    def _matches(
        self, task: Task, agent: StandingAgent, labels: dict[str, str], concurrency_key: str
    ) -> bool:
        data = task.input
        return (
            task.type == agent.task_type.name
            and task.assigned_agent_name == agent.agent_name
            and task.concurrency_key == concurrency_key
            and task.invocation.resource_access is None
            and task.invocation.access_labels == labels
            and task.id == agent.task_id(data["event_id"])
            and data
            == agent.task_input(
                thread_key=self._thread, event_id=data["event_id"], text=data["text"]
            )
        )

    async def _interaction(
        self, agent: StandingAgent, labels: dict[str, str]
    ) -> tuple[str, str, int | None] | None:
        sid = agent.session_id(self._thread)
        snapshot = await _load_session_no_write(self._app, sid)
        if snapshot is None:
            return None
        session, checkpoint = snapshot
        active = active_invocation_execution_profile_from_checkpoint(checkpoint)
        if (
            active is None
            or active.session_id != sid
            or session.id != sid
            or session.parent_session_id is not None
            or session.invocation.root_session_id != sid
            or session.invocation.source is not SessionExecutionSource.SDK_RUN
            or session.invocation.origin.trust is not InvocationOriginTrust.UNATTRIBUTED
            or session.agent_name != agent.agent_name
            or session.invocation.resource_access is not None
            or session.labels != labels
            or ABANDONED_SESSION_CHECKPOINT_KEY in (checkpoint or {})
        ):
            raise ResourceAccessDenied()
        settled_epoch = session.run_epoch if session.status is SessionStatus.COMPLETED else None
        return session.instance_id, active.interaction_id, settled_epoch

    async def _reader_preparing(
        self,
        row: Task,
        scope: _ManagedDeliveryScope,
        pin: _SettledDeliveryPin,
        claim: TaskStepClaim,
    ) -> bool:
        # The history page can still show PENDING when the election becomes visible.
        live = await self._tasks.load_task(row.id)
        if (
            live is None
            or live.id != row.id
            or live.type != row.type
            or live.assigned_agent_name != row.assigned_agent_name
            or live.concurrency_key != row.concurrency_key
            or live.input != row.input
            or live.invocation != row.invocation
        ):
            raise ResourceAccessDenied()
        if live.status is not TaskStatus.CLAIMED or live.worker_id is None:
            return False
        owner = _TaskStepDeliveryOwner(
            step_store=self._steps,
            task=live,
            worker_id=live.worker_id,
            kind=_ManagedDeliveryKind.SETTLED,
            scope=scope,
            event_key=row.input["event_key"],
            pin=pin,
            app=self._app,
            task_store=self._tasks,
            context=None,
            replay_only=True,
        )
        try:
            election = await owner.lookup_delivery(pin)
        except _ManagedDeliveryOwnershipError:
            return False
        if election is None or owner.step_claim != claim:
            raise ResourceAccessDenied()
        # Replay can observe an older winner. Only the original live producer
        # can still publish an outstanding preparation.
        return (
            election.preparation is None
            and claim.data["worker"] == live.worker_id
            and claim.data["generation"] == live.claim_generation
        )

    async def _turn(
        self, agent: StandingAgent, labels: dict[str, str], *, sending: bool
    ) -> str | None:
        # A direct SDK run can have the canonical session ID. Require the elected
        # standing preparation for this very interaction, including after a wake.
        interaction = await self._interaction(agent, labels)
        if sending and interaction is None:
            raise ResourceAccessDenied()
        scope = _ManagedDeliveryScope(*astuple(agent.scope))
        concurrency_key = agent.concurrency_key(self._thread)
        offset = 0
        while True:
            query = TaskQuery(
                type=agent.task_type.name, order_by=TaskOrder.CREATED_AT_DESC, offset=offset
            )
            page = await self._tasks.list_tasks(query)
            for row in page:
                if row.concurrency_key != concurrency_key:
                    continue
                if not self._matches(row, agent, labels, concurrency_key):
                    raise ResourceAccessDenied()
                pin = await _elected_pin(self._steps, row, row.input, agent.scope, scope)
                if pin is None:
                    if row.status == TaskStatus.COMPLETED:
                        raise ResourceAccessDenied()
                    continue
                if interaction is None:
                    # The reader may have opened its first turn between the
                    # absent session read and this election. Recheck it once.
                    interaction = await self._interaction(agent, labels)
                    if interaction is None:
                        raise ResourceAccessDenied()
                instance_id, interaction_id, settled_epoch = interaction
                key = _delivery_step_name(
                    scope=scope, binding=None, task=row, event_key=row.input["event_key"]
                )
                steps = TaskSteps(self._steps, row.id)
                claim, saved = await steps.claim(key), await steps.load(key)
                if claim is None:
                    raise ResourceAccessDenied()
                if saved is None:
                    if (
                        sending
                        or row.status not in (TaskStatus.PENDING, TaskStatus.CLAIMED)
                        or not isinstance(pin, _SettledDeliveryPin)
                        or pin.session_instance_id != instance_id
                    ):
                        raise ResourceAccessDenied()
                    preparing = await self._reader_preparing(row, scope, pin, claim)
                    # A preparation published during the ownership check takes
                    # the ordinary proof path, even if the worker has finished.
                    saved = await steps.load(key)
                    if await steps.claim(key) != claim:
                        raise ResourceAccessDenied()
                    if saved is None:
                        if preparing and pin.expected_run_epoch == settled_epoch:
                            # Still require independent proof of the checkpoint's turn.
                            continue
                        raise ResourceAccessDenied()
                prep = _deserialize_preparation(
                    _ManagedDeliveryKind(claim.data["kind"]),
                    saved.result,
                    pin=pin,
                    reservation_id=claim.token,
                    attempt_nonce=claim.data["nonce"],
                )
                origin = prep.expectation if isinstance(prep, _FirstDeliveryPreparation) else prep
                if origin.session_instance_id != instance_id:
                    raise ResourceAccessDenied()
                if origin.interaction_id == interaction_id:
                    if sending and (
                        row.status not in (TaskStatus.CLAIMED, TaskStatus.PENDING)
                        or row.status_reason == "cancellation_requested"
                    ):
                        raise ResourceAccessDenied()
                    return claim.token if sending else origin.session_instance_id
            if len(page) < query.limit:
                if interaction is None:
                    return None
                raise ResourceAccessDenied()
            offset += len(page)

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        try:
            if set(args) != {"text"}:
                raise ValueError
            text = require_durable_nonblank(args["text"], "text")
        except (TypeError, ValueError):
            return ToolResult(content="Provide one nonblank message.", is_error=True)
        # Standing creation sets a store-wide concurrency key. Resource-bound
        # callers cannot create those keys. Never drop the binding to get around it.
        if self._pair is None or ctx.session_id != self._source or current_binding() is not None:
            raise ResourceAccessDenied()
        sender, peer = self._pair
        self._check_pair(sender, peer)
        session, authority = await self._authorize_call(ctx, args)
        store = await ctx.session_store_identity()
        if not store or running_session_labels() != session.labels:
            raise ResourceAccessDenied()
        token = await self._turn(sender, session.labels, sending=True)
        execution = _digest(authority.idempotency_key)
        key = f"peer.v1:{execution}"
        event_id = "peer-" + _digest([store, session.id, session.instance_id, execution])
        data = peer.task_input(thread_key=self._thread, event_id=event_id, text=text)
        if authority.seal_durable_output(data) != data:
            raise ResourceAccessDenied()
        intent = _digest(
            [
                data,
                token,
                session.labels,
                session.invocation.model_dump(mode="json"),
                sender.task_type.model_dump(mode="json"),
                peer.task_type.model_dump(mode="json"),
            ]
        )
        # The operation key excludes the route and message so a changed call
        # cannot split the original execution into multiple deliveries.
        proof = await authority.load_durable_operation(key)
        if proof is None:
            target = await self._turn(peer, session.labels, sending=False)
            await require_dispatch()
            ctx.execution_deadline.require_admission("tool")
            async with _runtime_owned_store_access():
                proof = await authority.compare_and_set_durable_operation(
                    key, None, {"intent": intent, "target": target}, {}
                )
        if proof.get("intent") != intent:
            raise ResourceAccessDenied()

        async def preflight() -> None:
            if await self._turn(sender, session.labels, sending=True) != token:
                raise ResourceAccessDenied()
            target = await self._turn(peer, session.labels, sending=False)
            if proof["target"] is not None and proof["target"] != target:
                raise ResourceAccessDenied()
            await require_dispatch()
            await self._authorize_call(ctx, args)
            self._check_pair(sender, peer)
            if running_session_labels() != session.labels:
                raise ResourceAccessDenied()
            refuse_run_after_task_cancellation()
            ctx.execution_deadline.require_admission("tool")

        async def enqueue() -> Task:
            return await peer.enqueue(
                self._app, thread_key=self._thread, event_id=event_id, text=text
            )

        peer_key = peer.concurrency_key(self._thread)
        await preflight()
        try:
            receipt = await enqueue()
        except ExecutionDeadlineExceeded:
            raise
        except Exception as exc:
            if not _task_store_unavailable(exc):
                raise
            prior = await self._tasks.load_task(peer.task_id(event_id))
            if (
                prior is None
                or prior.input != data
                or not self._matches(prior, peer, session.labels, peer_key)
            ):
                raise
            # A matching row alone cannot prove creation. Replay the exact operation.
            await preflight()
            receipt = await enqueue()
            if receipt.invocation != prior.invocation:
                raise ResourceAccessDenied() from None
        if receipt.input != data or not self._matches(receipt, peer, session.labels, peer_key):
            raise ResourceAccessDenied()
        return ToolResult(
            content="Peer message accepted for delivery.",
            structured={"status": "accepted", "event_id": event_id, "task_id": receipt.id},
        )


def peer_message_tool(
    app: CayuApp, *, scope: StandingScope, sender: str, recipient: str, thread_key: str
) -> PeerMessageTool:
    """Build a fixed peer route. Register the tool on the sender, then bind both handles."""
    return PeerMessageTool(
        app, scope=scope, sender=sender, recipient=recipient, thread_key=thread_key
    )
