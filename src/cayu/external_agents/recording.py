"""Session recording and after-step governance usable with any adapter."""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import AsyncExitStack, aclosing, suppress
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from hashlib import sha256
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator

from cayu._resource_access_errors import ResourceAccessDenied
from cayu._task_wait import (
    absorb_consumed_cancellation_delivery,
    consume_pending_task_cancellation,
    join_tasks,
)
from cayu._validation import extract_durable_value_error
from cayu.applications import CayuApp
from cayu.budgets.base import (
    BudgetLimit,
    SessionBudgetStore,
    budget_check_payload,
    budget_limits_for_session,
    events_for_budget_window,
    request_budget_limits_for_session,
)
from cayu.budgets.billing import UNRESOLVED_BILLING_IDENTITY
from cayu.budgets.pricing import (
    PriceBook,
    SessionCostTotals,
    estimate_session_cost,
    session_cost_totals,
)
from cayu.budgets.usage import normalize_usage_metrics, usage_metrics_payload
from cayu.deadlines import (
    ExecutionDeadlineExceeded,
    current_execution_deadline,
    effective_deadline,
    execution_deadline_scope,
)
from cayu.events import Event, EventType
from cayu.external_agents._authority import (
    RunTask,
    cancel_run_once,
    despite_a_closing_loop,
    in_a_task_of_its_own,
    register_run,
    release_run,
)
from cayu.external_agents._cleanup import ExternalCleanupIncomplete, settle_external_cleanup
from cayu.external_agents._kept import (
    CliEnd,
    KeptRun,
    RunLog,
    RunRecord,
    kept_run_wait,
    read_run,
    stop_kept_run,
)
from cayu.external_agents._sandbox_kept import SandboxKeepBase, SandboxRunRecord
from cayu.external_agents.base import (
    ExternalAgentAdapter,
    ExternalAgentBudgetExceeded,
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentEvent,
    ExternalAgentResult,
)
from cayu.external_agents.environment import join_cleanup
from cayu.messages import Message
from cayu.resource_access import execution_access, require_dispatch
from cayu.runtime._task_lease_authority import managed_task_lease_mutation
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._invocation_scope import (
    _activate_owned_session_run_fence,
    _deactivate_session_run_fence,
)
from cayu.sessions._terminal_evidence import INTERRUPTION_REASON_TASK_CANCELLED
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import (
    Session,
    SessionIdentity,
    SessionStatus,
    SessionStatusConflict,
)
from cayu.sessions.requests import RunRequest, copy_run_request, run_request_with_task_invocation
from cayu.tasks._cancellation import _task_cancellation_requested
from cayu.tasks.creation import TaskCreate
from cayu.tasks.handler_cancellation import (
    _enclosing_handler_cancelled_with_signal,
    _enclosing_task_cancellation_requested,
    _enclosing_task_cancelled,
    refuse_model_call_after_task_cancellation,
)
from cayu.tasks.records import Task, TaskStatus
from cayu.tasks.worker import complete_managed_task, fail_managed_task

_LOGGER = logging.getLogger(__name__)
_SETTLED_TASK_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})

# What a session names as its model when the CLI picks one: the session is created before
# the CLI starts, and a session's model doesn't change afterwards.
CLI_DEFAULT_MODEL = "cli-default"
_TASK_STOPPED = "External session ended because its task was asked to stop."
_ACCESS_REVOKED = "External session access was revoked."
_AUTHORITY_ENDED = "External session execution authority ended."
_CLI_LOST = (
    "The CLI is gone, and nothing says how it ended. keep_in and keep_on_stop need a CLI that "
    "survives its service: systemd's default KillMode ends it with the service, and so does the "
    "end of a container."
)


class _Refused(Exception):
    """An observation that is refused before any store sees it."""


def _refusal(exc: Exception) -> str | None:
    """Why an observation can't be stored at any try, or ``None`` when the store failed."""

    if isinstance(exc, _Refused):
        return str(exc)
    if isinstance(exc, UnicodeError):
        return "invalid_unicode"
    refused = extract_durable_value_error(exc)
    if refused is not None:
        return refused.code
    # What the session's state doesn't allow says nothing about the record.
    if isinstance(exc, ValueError) and not isinstance(exc, SessionStatusConflict):
        return "refused_by_store"
    return None


class ExternalAgentRecorder:
    """Persist bounded, redacted observations and check normal budget scopes."""

    def __init__(self, app: CayuApp, session: Session, request: RunRequest) -> None:
        self.app = app
        self.session = session
        # A kept run is observed again from its start by the controller that rejoins it, so
        # its observations have ids of their own and those stored already are not repeated.
        self.kept: KeptRun | None = None
        self.stored: set[str] = set()
        # Those this process began to write. One may be stored without the process hearing so.
        self._begun: set[str] = set()
        # Usage counts from before it is stored, and as checked once a budget check that began
        # after that has succeeded. Nothing else moves either number.
        self._usage_count = self._usage_checked = 0
        # Usage events that a budget store of its own may not have, though the session does:
        # they are stored there first, and handed on after that.
        self._not_handed_on: set[str] = set()
        self.reported_model: str | None = None
        self.seen: dict[str, str] = {}
        self.usage_observed = False
        # The first refusal, which ends the run. When it is of usage that counts, some of what
        # was spent is unknown, and ``check_budget`` admits no more work.
        self.refused: ExternalAgentError | None = None
        self.usage_refused = False
        # While the run's own loop stores usage and checks the budget with it: an error of that
        # ends the run. And the error a tool request met meanwhile, which ends it as well.
        self._usage_decides = False
        self._withheld: ExternalAgentError | None = None
        self._receipts: set[str] = set()  # What the gateway reported, not the SDK.
        self.pending_usage: dict[str, Event] = {}
        self.usage_lock = asyncio.Lock()
        self.gateway_usage_authoritative = False
        self.budget_exhausted = False
        self.raw_seen = False
        self.redactor = app._secret_redactor
        self.text_stream = self.redactor.stream_bytes(max_retained_bytes=1024 * 1024)
        self.text_decoder = codecs.getincrementaldecoder("utf-8")()
        # Text that went through the redaction and isn't stored yet: it goes through once.
        self._redacted_text: dict[str, str] = {}
        self.limits = (
            *budget_limits_for_session(
                policy=app.budget_policy,
                agent_name=session.agent_name,
                causal_budget_id=session.causal_budget_id,
            ),
            *request_budget_limits_for_session(
                limits=request.budget_limits,
                agent_name=session.agent_name,
                causal_budget_id=session.causal_budget_id,
            ),
        )
        if any(limit.reservation is not None for limit in self.limits):
            raise ValueError("External agents cannot reserve a model call they do not dispatch.")

    @property
    def model(self) -> str:
        """The model this run uses: the one the CLI reported, else the session's."""

        return self.reported_model or self.session.model

    def protect_secret(self, value: str) -> None:
        if self.seen or self.raw_seen:
            raise ValueError("External secrets must be declared before the first SDK observation.")
        self.redactor = self.redactor.with_secret(value)
        self.text_stream = self.redactor.stream_bytes(max_retained_bytes=1024 * 1024)

    def claim_model_usage(self) -> None:
        if self.usage_observed and not self.gateway_usage_authoritative:
            raise ValueError("Gateway accounting must be selected before SDK usage is recorded.")
        self.gateway_usage_authoritative = True

    @property
    def usage_unchecked(self) -> bool:
        """Whether the budget still has to be checked with usage of this run.

        Every way a run can end asks this before its session leaves ``running``.
        """

        return self._usage_checked < self._usage_count

    def ends_run(self, error: Exception) -> bool:
        """Whether the run ends with what ``check_budget`` raised for a tool request.

        The request must get no answer then: an error is one too, and the CLI goes on with it.
        """

        if not self._usage_decides or not isinstance(error, ExternalAgentError):
            return False
        self._withheld = self._withheld or error
        return True

    def rejoin(self, kept: KeptRun) -> None:
        self.kept = kept
        # The controller before may have stored usage and died before it checked the budget.
        self._usage_count += 1
        self.redactor = kept.redactor()
        self.text_stream = self.redactor.stream_bytes(max_retained_bytes=1024 * 1024)

    def come_after(self, stored: frozenset[str]) -> None:
        """Take over from the controller that stored these events."""

        self.stored = set(stored)
        self._not_handed_on |= {name for name in stored if name.startswith("external-usage-")}

    async def _observe(self, event_type: str, payload: dict[str, Any], observed: str) -> None:
        """Store what the CLI said, unless an earlier controller of a kept run has."""

        if self.kept is None or not self.kept.is_kept:
            await self.emit(event_type, payload)
            return
        from cayu._validation import canonical_durable_json_bytes

        key = canonical_durable_json_bytes([self.session.id, event_type, observed], "event")
        event_id = f"external-observed-{sha256(key).hexdigest()}"
        if event_id in self.stored:
            return

        async def store() -> None:
            if event_id not in self._begun or not await self._is_stored(event_id):
                self._begun.add(event_id)
                try:
                    await self._emit(event_type, payload, {"id": event_id})
                except ValueError:
                    # What came after the store may have refused it.
                    if not await self._is_stored(event_id):
                        raise
            self.stored.add(event_id)

        await self._whole_write(store)

    async def emit(self, event_type: EventType | str, payload: dict[str, Any]) -> Event:
        return await self._emit(event_type, payload, {})

    async def _emit(
        self, event_type: EventType | str, payload: dict[str, Any], identity: dict[str, Any]
    ) -> Event:
        return await self.app.emit_event(
            Event(
                **identity,
                type=event_type,
                session_id=self.session.id,
                agent_name=self.session.agent_name,
                payload=self.redactor.redact_json(
                    {
                        "provider_name": self.session.provider_name,
                        "model": self.model,
                        **payload,
                    }
                ),
            )
        )

    async def require_access(self) -> None:
        async with execution_access(
            self.session.invocation.resource_access,
            self.app.resource_access_policy,
            self.session.labels,
            store=self.app.session_store,
            session_id=self.session.id,
        ):
            await require_dispatch()

    async def _cost(
        self, limit: BudgetLimit, events: list[Event], pricing: PriceBook
    ) -> SessionCostTotals:
        return session_cost_totals(
            estimate_session_cost(
                session_id=self.session.id,
                events=events,
                pricing=pricing,
                currency=limit.currency,
            )
        )

    async def check_budget(self) -> None:
        async with self.usage_lock:
            await self.require_access()
            if self.usage_refused and self.refused is not None:
                raise ExternalAgentError(str(self.refused), codes=self.refused.codes)
            if self.pending_usage:
                raise ExternalAgentError("External run accounting requires reconciliation.")
            current = await self.app.session_store.load(self.session.id)
            if (
                current is None
                or current.instance_id != self.session.instance_id
                or current.run_epoch != self.session.run_epoch
                or current.status is not SessionStatus.RUNNING
            ):
                raise ExternalAgentError("External session no longer has execution authority.")
            await self._judge()

    async def check_usage_at_the_end(self) -> None:
        """Check the budget with usage of a run that ends without having checked it.

        The run is ending for another reason, which stays the reason. This only publishes
        what the limits say.
        """

        if self.usage_unchecked:
            async with self.usage_lock:
                try:
                    await self._judge()
                except ExternalAgentBudgetExceeded:
                    pass
                except Exception:
                    # The session of a kept run stays open for this: the next process that has
                    # it checks again. Any other run ends here, as well as it can.
                    if self.kept is None or not self.kept.is_kept:
                        return
                    raise

    async def _hand_usage_on(self) -> None:
        """See that a budget store of its own has all usage of this run.

        It takes an event it has already without counting it again.
        """

        if type(self.app.budget_store) is not SessionBudgetStore:
            for event_id in tuple(self._not_handed_on):
                for record in await self.app.session_store.query_events(
                    EventQuery(session_id=self.session.id, event_id=event_id, limit=1)
                ):
                    await self.app.budget_store.append_event(record.event)
                self._not_handed_on.discard(event_id)

    async def _judge(self) -> None:
        # Under ``usage_lock``, as is all usage that is stored.
        checking, exceeded = self._usage_count, False
        # The ceilings set now, not those of the run's start. They are checked only: the
        # CLI sends the model calls, so nothing can hold them first.
        for limit in (*self.limits, *self.app._run_limit_controller.ceilings()):
            budget_now = self.app._clock()
            if limit.scope in {"session", "run"}:
                events = events_for_budget_window(
                    await self.app.session_store.load_events(self.session.id),
                    limit.window,
                    now=budget_now,
                )
            else:
                await self._hand_usage_on()
                events = await self.app.budget_store.load_events_for_budget(
                    scope=limit.scope, key=limit.key, window=limit.window
                )
            cost = await self.app._policy_prices.cost(
                limit,
                partial(self._cost, limit, events),
                provider_name=self.session.provider_name,
                model=self.model,
                billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
                effective_at=budget_now,
            )
            check = cost.check(
                limit,
                provider_name=self.session.provider_name,
                model=self.model,
                billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
                effective_at=budget_now,
            )
            await self.emit(EventType.BUDGET_CHECKED, budget_check_payload(check))
            if check.limit_reached and check.action == "notify":
                since, until = limit.window.bounds(now=budget_now)
                if not await self.app.session_store.event_exists(
                    EventQuery(
                        session_id=self.session.id if limit.scope in {"session", "run"} else None,
                        agent_name=limit.key if limit.scope == "agent" else None,
                        causal_budget_id=limit.key if limit.scope == "causal" else None,
                        event_type=EventType.BUDGET_LIMIT_REACHED,
                        budget_limit_id=check.budget_limit_id,
                        since=since,
                        until=until,
                        limit=1,
                    )
                ):
                    await self.emit(EventType.BUDGET_LIMIT_REACHED, budget_check_payload(check))
            # A later limit may be one that only notifies: nobody checks it after this.
            exceeded = exceeded or (check.limit_reached and check.action == "interrupt")
        self._usage_checked = checking
        if exceeded:
            self.budget_exhausted = True
            raise ExternalAgentBudgetExceeded("External agent budget cannot admit more work.")

    async def record_model_usage(self, observation: ExternalAgentEvent) -> None:
        """Settle an already admitted gateway call even after SDK quota exhaustion."""
        if observation.kind != "usage":
            raise ValueError("Model accounting requires a usage observation.")
        self._receipts.add(observation.id)
        await self.record(observation, check_after=False)

    async def _record_raw(self, event: dict[str, Any], observed: str) -> None:
        """Store one of the CLI's own events, or a note of the one that can't be stored."""

        self.raw_seen = True
        try:
            # CLIs nest JSON in strings (a tool call's arguments), where a secret's
            # quotes, backslashes and newlines are escaped.
            safe = self.redactor.with_python_repr_forms().redact_json(event)
            await self._observe("custom.external_agent.raw", {"event": safe}, observed)
            return
        except ValueError as exc:
            # Larger than a stored event may be, or text no store keeps (a NUL byte).
            refused = extract_durable_value_error(exc)
            if refused is None:
                raise
            size = len(json.dumps(event, ensure_ascii=True))
            omitted = {"reason": refused.code, "bytes": size}
        await self._observe("custom.external_agent.raw", {"omitted": omitted}, observed)

    def _usage_metrics(self, observation: ExternalAgentEvent) -> dict[str, Any]:
        """The event's normalized usage, when a reader couldn't tell it from the raw usage."""

        if observation.usage_dialect is None and observation.counts_as_request:
            return {}
        metrics = normalize_usage_metrics(
            provider_name=self.session.provider_name,
            model=observation.model or self.model,
            raw_usage=observation.payload,
            usage_dialect=observation.usage_dialect,
        )
        if metrics is not None and not observation.counts_as_request:
            metrics = metrics.model_copy(update={"counts_as_request": False})
        return {"usage_metrics": usage_metrics_payload(metrics)}

    async def record(
        self,
        observation: ExternalAgentEvent,
        *,
        check_after: bool = True,
    ) -> None:
        """Store what the CLI said, or say in the session what is refused and why.

        A refusal is for what the record says, so it comes at every other try too, and raises
        ``ExternalAgentError``. Any other error is the store's, which may take it later.
        """

        counted = self._usage_count
        if check_after and observation.kind == "usage":
            self._usage_decides = True
        try:
            await self._record(observation)
        except Exception as exc:
            reason = _refusal(exc)
            if reason is None:
                raise
            refused = self._refuse(observation.kind, observation.id, reason)
            with suppress(ValueError):
                await self.miss(observation, reason)
            raise refused from None
        if check_after:
            if self._usage_count > counted:
                await self.check_budget()
            if self._withheld is not None:
                raise self._withheld
            self._usage_decides = False

    def _refuse(self, kind: str, observation_id: str, reason: str) -> ExternalAgentError:
        refused = ExternalAgentError(
            f"The CLI's {kind} can't be stored ({reason}).",
            codes={"observation": kind, "reason": reason},
        )
        self.refused = self.refused or refused
        if kind == "usage":
            self.pending_usage.pop(observation_id, None)
            # Beside a gateway's receipts, what the SDK reports adds nothing to the spend.
            if not self.gateway_usage_authoritative or observation_id in self._receipts:
                self.usage_refused = True
        return refused

    async def miss(self, observation: ExternalAgentEvent, reason: str) -> None:
        """Say in the session, in its place, that something the CLI said isn't in it."""

        name = observation.id if observation.id.isascii() and observation.id.isprintable() else ""
        await self._observe(
            "custom.external_agent.not_stored",
            {
                "observation": observation.kind,
                "reason": reason,
                "id": self.redactor.redact_text(name)[:256],
            },
            observation.id,
        )

    async def _record(self, observation: ExternalAgentEvent) -> None:
        from cayu._validation import canonical_durable_json_bytes

        if observation.kind == "raw":
            await self._record_raw(observation.payload["event"], observation.id)
            return
        if observation.model is not None:
            # A guest names the model it reports.
            observation = replace(observation, model=self.redactor.redact_text(observation.model))
        material = canonical_durable_json_bytes(
            {
                "kind": observation.kind,
                "model": observation.model,
                "payload": observation.payload,
                "usage_dialect": observation.usage_dialect,
                "counts_as_request": observation.counts_as_request,
            },
            "external observation",
        )
        if len(material) > 8 * 1024 * 1024:
            raise _Refused("too_large")
        digest = sha256(material).hexdigest()
        previous = self.seen.get(observation.id)
        if previous is not None:
            if previous != digest:
                raise _Refused("conflicting_identity")
            return
        if observation.kind == "usage":
            usage_id = (
                f"external-usage-{sha256((self.session.id + observation.id).encode()).hexdigest()}"
            )
            if usage_id in self.stored:
                self.seen[observation.id] = digest
                self.usage_observed = True
                return
            async with self.usage_lock:
                event = self.pending_usage.get(observation.id) or Event(
                    id=usage_id,
                    type=EventType.MODEL_COMPLETED,
                    session_id=self.session.id,
                    agent_name=self.session.agent_name,
                    payload={
                        "usage": self.redactor.redact_json(observation.payload),
                        "external_agent": True,
                        "provider_name": self.session.provider_name,
                        "model": observation.model or self.model,
                        **self._usage_metrics(observation),
                    },
                )
                self._usage_count += 1
                await self._store_usage(observation.id, event)
                self.seen[observation.id] = digest
        elif observation.kind == "text":
            safe = self._redacted_text.get(observation.id)
            if safe is None:
                safe = self._redacted_text[observation.id] = self.text_decoder.decode(
                    self.text_stream.feed(observation.payload["text"].encode())
                )
            if safe:
                await self._observe("custom.external_agent.text", {"text": safe}, observation.id)
            del self._redacted_text[observation.id]
        elif observation.kind in {"tool_call", "tool_result"}:
            # SDK observations have no native publication contract. Exact
            # arguments and results belong to the governed bridge's policy and
            # tool events. SDK completion items can repeat the entire input.
            summary = {}
            for key, aliases in {
                "name": ("name", "tool"),
                "call_id": ("call_id", "id", "tool_use_id"),
                "server": ("server",),
                "type": ("type",),
                "status": ("status",),
            }.items():
                value = next(
                    (
                        observation.payload[alias]
                        for alias in aliases
                        if alias in observation.payload
                    ),
                    None,
                )
                if isinstance(value, str):
                    summary[key] = self.redactor.redact_text(value)[:256]
            if type(observation.payload.get("is_error")) is bool:
                summary["is_error"] = observation.payload["is_error"]
            await self._observe(
                f"custom.external_agent.{observation.kind}", summary, observation.id
            )
        elif observation.kind == "model":
            reported = self.redactor.redact_text(observation.payload["model"])
            self.reported_model = reported
            await self._observe("custom.external_agent.model", {"model": reported}, observation.id)
        else:
            await self._observe(
                f"custom.external_agent.{observation.kind}", observation.payload, observation.id
            )

        self.seen[observation.id] = digest

    async def settle_usage(self, *, ending: bool = False) -> None:
        async with self.usage_lock:
            for observation_id, event in tuple(self.pending_usage.items()):
                try:
                    await self._store_usage(observation_id, event)
                except Exception as exc:
                    reason = _refusal(exc)
                    if not ending or reason is None:
                        raise
                    self._refuse("usage", observation_id, reason)

    async def _store_usage(self, observation_id: str, event: Event) -> None:
        async def store() -> None:
            self._not_handed_on.add(event.id)
            # One that is pending already may have been stored without this process hearing so.
            if observation_id not in self.pending_usage or not await self._is_stored(event.id):
                self.pending_usage[observation_id] = event
                try:
                    await self.app.emit_event(event)
                except ValueError:
                    if not await self._is_stored(event.id):
                        raise
            self.pending_usage.pop(observation_id)
            # A stop of the run is raised after this write, so the caller may not note it.
            self.stored.add(event.id)
            self.usage_observed = True

        await self._whole_write(store)

    async def _is_stored(self, event_id: str) -> bool:
        return await self.app.session_store.event_exists(
            EventQuery(session_id=self.session.id, event_id=event_id, limit=1)
        )

    async def _whole_write(self, store: Callable[[], Coroutine[Any, Any, None]]) -> None:
        # A stop that lands in the write must not leave the event both stored and unknown.
        # It is raised after the write and not sent again, so the adapter's cleanup runs whole.
        write = asyncio.create_task(store())
        await join_tasks((write,))
        write.result()

    async def finish_text(self) -> None:
        safe = self.text_decoder.decode(self.text_stream.finish_complete(), final=True)
        if safe:
            await self._observe("custom.external_agent.text", {"text": safe}, "runtime:end")


@dataclass
class RejoinedRun:
    """A kept run this process has taken over: its session at the new epoch, and its task."""

    record: RunRecord | SandboxRunRecord
    kept: KeptRun
    task: Task
    # Whether its keeper was gone by then and hadn't written how the CLI ended. The log holds
    # what the CLI said before that, which may be its whole answer.
    lost: bool = False
    # What the log held when this process first looked, before it did anything to the CLI.
    found: RunLog | None = None
    # Whether the CLI's part was over by then, or its time was up: there is only a log to read.
    over: bool = False
    # What it holds now that the CLI has ended.
    last: RunLog | None = None

    def look(self) -> None:
        if self.found is None:
            assert isinstance(self.record, RunRecord)
            late = self.record.deadline.expired
            found = self.record.log()
            self.over, self.found = late or self.lost or found.ended is not None, found

    def look_again(self) -> None:
        if self.found is not None:
            assert isinstance(self.record, RunRecord)
            self.last = self.found if self.found.ended is not None else self.record.log()

    async def alook(self) -> None:
        if self.found is None:
            late = self.record.deadline.expired
            if isinstance(self.record, SandboxRunRecord):
                assert self.kept.joins_sandbox is not None
                raw = await self.kept.joins_sandbox.read_log(self.record)
                found = self.record.parse_log(raw)
            else:
                found = self.record.log()
            self.over, self.found = late or self.lost or found.ended is not None, found

    async def alook_again(self) -> None:
        if self.found is not None:
            if self.found.ended is not None:
                self.last = self.found
            elif isinstance(self.record, SandboxRunRecord):
                assert self.kept.joins_sandbox is not None
                raw = await self.kept.joins_sandbox.read_log(self.record)
                self.last = self.record.parse_log(raw)
            else:
                self.last = self.record.log()

    @property
    def ended_before(self) -> bool:
        return self.found is not None and self.found.ended is not None

    @property
    def known(self) -> bool:
        """Whether the CLI came to its own end, so that nothing it used is missing."""

        return self.ended_before or (self.last is not None and self.last.ended is CliEnd.ITSELF)

    @property
    def unexplained(self) -> bool:
        """Whether a CLI that is stopped by now left neither an answer nor a word of its end."""

        last = self.last or self.found
        return last is not None and last.ended is None and not last.answered

    @property
    def overran(self) -> bool:
        """Whether a CLI whose part was over had been stopped at the deadline, unanswered."""

        last = self.last or self.found
        if self.lost or not self.over or last is None or last.answered:
            return False
        if self.ended_before:
            return last.ended is CliEnd.DEADLINE
        # Its time was up and the keeper about to stop it, so this process may have done it.
        return last.ended is not CliEnd.ITSELF


class _Ending(Enum):
    """What becomes of a run's CLI, session and files. ``finally`` only carries it out."""

    KEPT = "left as it is, for the next process that rejoins or recovers it"
    SETTLED = "its CLI is stopped, its session has ended and its files go"
    FINISHED = "it completed, and its files go"


async def _emit_session_event_once(
    app: CayuApp,
    target_session: Session,
    recorder: ExternalAgentRecorder | None,
    event_id: str,
    event_type: EventType | str,
    payload: dict[str, Any],
    *,
    check_event_type: bool = False,
) -> None:
    async def finish_persisted(event: Event) -> None:
        [delivered] = await app._event_writer.fan_out_persisted([event])
        app._session_control.queue_out_of_band_event(delivered)

    existing = await app.session_store.query_events(
        EventQuery(session_id=target_session.id, event_id=event_id, limit=1)
    )
    if existing:
        await finish_persisted(existing[0].event)
        return
    if check_event_type:
        existing_type = await app.session_store.query_events(
            EventQuery(session_id=target_session.id, event_type=event_type, limit=1)
        )
        if existing_type:
            await finish_persisted(existing_type[0].event)
            return
    try:
        if recorder is not None:
            await recorder._emit(event_type, payload, {"id": event_id})
        else:
            await app.emit_event(
                Event(
                    id=event_id,
                    type=event_type,
                    session_id=target_session.id,
                    agent_name=target_session.agent_name,
                    payload=app._secret_redactor.redact_json(
                        {
                            "provider_name": target_session.provider_name,
                            "model": target_session.model,
                            **payload,
                        }
                    ),
                )
            )
    except ValueError:
        existing = await app.session_store.query_events(
            EventQuery(session_id=target_session.id, event_id=event_id, limit=1)
        )
        if not existing:
            raise
        await finish_persisted(existing[0].event)


async def _settle_task(
    app: CayuApp, task: Task, request: RunRequest, *, error: dict[str, Any] | None
) -> None:
    assert app.task_store is not None
    worker_id = request.task_worker_id
    if worker_id is not None:
        # The attachment may acknowledge an intermediate heartbeat generation.
        # The original handler lease authenticates every subsequent mutation
        # against the managed worker's current, serialized lease authority.
        task = task.model_copy(update={"lease_expires_at": request.task_lease_expires_at})
        if error is None:
            await complete_managed_task(
                app.task_store, task, worker_id, {"session_id": task.session_id}
            )
        else:
            await fail_managed_task(app.task_store, task, worker_id, error)
    elif error is None:
        await app.task_store.complete_task(task.id, {"session_id": task.session_id})
    else:
        await app.task_store.fail_task(task.id, error)


@_admitted_entrance
async def run_external_agent(
    app: CayuApp,
    request: RunRequest,
    adapter: ExternalAgentAdapter,
    *,
    prompt: str,
    output_schema: dict[str, Any] | None = None,
    authorize: Callable[[str, dict[str, Any], str], Awaitable[bool]] | None = None,
) -> ExternalAgentResult:
    """Run one fresh vendor harness, recording a Cayu session and ordinary task.

    Use an existing worker-owned ``request.task_id`` for durable scheduling.
    Retry/restart always allocates a fresh session and fresh vendor thread.
    The adapter owns sandbox teardown and must join it before its stream closes.
    See ``cayu guide external-agents``.
    """
    supported = {
        "agent_name",
        "messages",
        "metadata",
        "labels",
        "execution_deadline",
        "budget_limits",
        "task_id",
        "task_worker_id",
        "task_lease_expires_at",
    }
    unsupported = set(request.model_dump(exclude_defaults=True, exclude=supported))
    if unsupported:
        raise ValueError(
            "External runs do not support RunRequest fields: " + ", ".join(sorted(unsupported))
        )
    request = copy_run_request(request)
    request = request.model_copy(
        update={
            "execution_deadline": effective_deadline(
                current_execution_deadline(), request.execution_deadline
            )
        }
    )
    if app.task_store is None:
        raise ValueError("External agent runs require a TaskStore.")
    if request.execution_deadline.expires_at is None:
        raise ValueError("External agent runs require a finite execution_deadline.")
    applicable_limits = (
        *budget_limits_for_session(
            policy=app.budget_policy,
            agent_name=request.agent_name,
            causal_budget_id=request.task_id or "external-preflight",
        ),
        *request_budget_limits_for_session(
            limits=request.budget_limits,
            agent_name=request.agent_name,
            causal_budget_id=request.task_id or "external-preflight",
        ),
        *app._run_limit_controller.ceilings(),
    )
    if any(limit.reservation is not None for limit in applicable_limits):
        raise ValueError("External agents do not support model spend reservations.")
    if adapter.model is None and any(not limit.allow_unpriced for limit in applicable_limits):
        # A cap checks the model's price before the first call, when nobody knows the model.
        raise ValueError(
            "A spend cap needs a model with a known price: name the adapter's model, or set "
            "allow_unpriced on the limit."
        )
    if output_schema is not None:
        Draft202012Validator.check_schema(output_schema)
    try:
        return await in_a_task_of_its_own(
            lambda run: _run_external_agent(
                app,
                request,
                adapter,
                run,
                prompt=prompt,
                output_schema=output_schema,
                authorize=authorize,
            )
        )
    except TimeoutError as exc:
        if "execution_deadline" in exc.__dict__:
            raise ExecutionDeadlineExceeded(request.execution_deadline, "external_agent") from exc
        raise


async def _run_external_agent(
    app: CayuApp,
    request: RunRequest,
    adapter: ExternalAgentAdapter,
    run: RunTask,
    *,
    prompt: str,
    output_schema: dict[str, Any] | None,
    authorize: Callable[[str, dict[str, Any], str], Awaitable[bool]] | None,
    rejoined: RejoinedRun | None = None,
) -> ExternalAgentResult:
    assert app.task_store is not None
    implicit_task = request.task_id is None
    task_id = request.task_id or str(uuid4())
    session_id = str(uuid4()) if rejoined is None else rejoined.kept.session.id
    request = request.model_copy(update={"task_id": task_id, "session_id": session_id})
    session: Session | None = None
    recorder: ExternalAgentRecorder | None = None
    attached: Task | None = None
    monitor: asyncio.Task[None] | None = None
    # The CLI of a run that is rejoined has its prompt already, and may have used the model.
    launched = rejoined is not None
    result_id: str | None = None
    released = False
    # Whether a rejoined run has stored all usage that its log held when it looked, whether that
    # led up to a result, and whether it has read the log to its end.
    booked = answered = all_read = False
    # Until its end is stored, the run and its files are there for another process.
    ending = _Ending.KEPT
    kept: KeptRun | None = None
    authority = None
    access = AsyncExitStack()
    owner = asyncio.current_task()
    assert owner is not None
    context: ExternalAgentContext | None = None

    async def observe_interrupt() -> None:
        assert session is not None
        waited_for_the_caller = False
        while True:
            await asyncio.sleep(0.1)
            try:
                if recorder is not None:
                    await recorder.require_access()
            except ResourceAccessDenied:
                cancel_run_once((owner,), message=_ACCESS_REVOKED)
                return
            current = await app.session_store.load(session_id)
            if current is not None and current.status is SessionStatus.COMPLETED:
                return
            if (
                current is None
                or current.instance_id != session.instance_id
                or current.run_epoch != session.run_epoch
                or current.status is not SessionStatus.RUNNING
            ):
                cancel_run_once((owner,), message=_AUTHORITY_ENDED)
                return
            if _enclosing_task_cancellation_requested():
                if context is not None and context.model_request_lock.locked():
                    # A model call or tool the gateway admitted finishes and is accounted.
                    continue
                # Nobody can refuse the calls a CLI makes by itself, so its run ends.
                if _enclosing_handler_cancelled_with_signal() and not waited_for_the_caller:
                    # The handler's cancellation stops the run too, and passes through a
                    # `wait_for` or a `TaskGroup` some turns later. Only if it doesn't come,
                    # because the handler shields the run, is there anything to do here.
                    waited_for_the_caller = True
                    continue
                cancel_run_once((owner,), message=_TASK_STOPPED)
                return

    async def stop_monitor() -> None:
        nonlocal monitor
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            monitor = None

    async def release() -> None:
        nonlocal released
        if released:
            return
        await stop_monitor()
        if session is not None:
            await app._session_control.execution_presence.stop_and_wait(
                session_id, run_epoch=session.run_epoch
            )
        released = True

    def expired() -> bool:
        if rejoined is not None and rejoined.over:
            # The time since the CLI ended isn't its own.
            return rejoined.overran
        return request.execution_deadline.expired

    async def rejoinable_again(failure: BaseException) -> bool:
        """Whether a failed rejoin leaves the run as it is, for the next one.

        Nobody spoke to the CLI yet, so what went wrong here needn't cost its work. A stop
        chooses otherwise, also one that comes while this looks.
        """

        def may_stay() -> bool:
            return (
                rejoined is not None
                and isinstance(failure, Exception)
                and not isinstance(failure, ResourceAccessDenied)
                and run.own_stop is None
                and not run.caller_cancelled
                and not _enclosing_task_cancellation_requested()
                and (rejoined.over or not booked or not request.execution_deadline.expired)
                and not (recorder is not None and (recorder.budget_exhausted or recorder.refused))
                and not rejoined.kept.joined
            )

        if not may_stay():
            return False
        with suppress(Exception):
            await release()
        try:
            current = await app.session_store.load(session_id)
        except Exception:
            return may_stay()  # Then its end couldn't be stored either.
        return (
            may_stay()
            and session is not None
            and current is not None
            and current.instance_id == session.instance_id
            and current.run_epoch == session.run_epoch
            and current.status is SessionStatus.RUNNING
        )

    def process_ends() -> bool:
        """Whether this run is one of a task worker, and only its process's end stops it."""

        return (
            run.process_ends
            and run.handler is not None
            and request.task_worker_id is not None
            and run.handler.task_id == task_id
            and not _enclosing_task_cancellation_requested()
            and not request.execution_deadline.expired
            and not (recorder is not None and (recorder.budget_exhausted or recorder.refused))
        )

    async def left_to_the_next_process() -> bool:
        """Leave the run and its CLI as a crash would, if still nothing else stops them."""

        if kept is None or not kept.leave():
            return False
        with suppress(Exception):
            await release()
        current, task = kept.session, None
        # While the store can't be read, no other end could be stored either.
        with suppress(Exception):
            current = await app.session_store.load(session_id)
        with suppress(Exception):
            assert app.task_store is not None
            task = await app.task_store.load_task(task_id)
        if (
            current is None
            or current.instance_id != kept.session.instance_id
            or current.run_epoch != kept.session.run_epoch
            or current.status is not SessionStatus.RUNNING
            # Asked for since the worker last looked.
            or (task is not None and _task_cancellation_requested(task))
            or not process_ends()
        ):
            return False
        assert run.handler is not None
        run.handler.left = kept_run_wait(current), current.run_epoch
        return True

    async def stop_left_or_rejoined(
        record: RunRecord | SandboxRunRecord,
        epoch: int,
        *,
        sandbox_keep: SandboxKeepBase | None = None,
        on_cancelled: Callable[[], None] | None = None,
    ) -> bool:
        """Stop the CLI, which runs whether the adapter came to own it or not."""

        async def _stop() -> None:
            if isinstance(record, SandboxRunRecord):
                assert sandbox_keep is not None
                rc = await sandbox_keep.stop_run(record, epoch)
                if rc != 0:
                    raise ExternalAgentError("The kept CLI was not confirmed stopped.")
            else:
                await stop_kept_run(record, epoch)

        try:
            await despite_a_closing_loop(_stop, on_cancelled=on_cancelled)
        except Exception:
            return False
        return True

    def new_context(kept: KeptRun | None) -> ExternalAgentContext:
        assert session is not None
        recorded = recorder
        assert recorded is not None

        async def check_budget() -> None:
            if not recorded.gateway_usage_authoritative:
                for drain in tuple(ctx._drain_observations):
                    await drain()
            await recorded.check_budget()

        ctx = ExternalAgentContext(
            session.id,
            prompt,
            request.execution_deadline,
            output_schema,
            authorize,
            check_budget,
            recorded.protect_secret,
            lambda value: recorded.redactor.redact_json(value) != value,
            recorded.record_model_usage,
            recorded.claim_model_usage,
            ends_run=recorded.ends_run,
            kept=kept,
        )
        return ctx

    async def come_after(recorder: ExternalAgentRecorder) -> None:
        if not recorder.stored:
            events = await app.session_store.load_events(session_id)
            recorder.come_after(frozenset(event.id for event in events))

    async def store_log(
        run: RejoinedRun, recorder: ExternalAgentRecorder, *, ending: bool = False
    ) -> None:
        """Store everything that the log holds and the session doesn't, in its order.

        It has happened, whatever becomes of the run, and the log goes with the run. This
        asks nobody anything, and can be done again after it was interrupted.

        When a store fails, the log stays for another try. A run that is ``ending`` waits
        for that only with its usage: anything else that fails twice is named as missing.
        """

        nonlocal answered
        await come_after(recorder)
        context = new_context(replace(run.kept, reading=True))
        store_failed = False
        try:
            async with aclosing(adapter.stream(context)) as stream:
                async for observation in stream:
                    if observation.kind == "process_exit":
                        continue  # Of the program that read the log, not of the CLI.
                    for again in (ending and observation.kind != "usage", False):
                        try:
                            await recorder.record(observation, check_after=False)
                        except ExternalAgentError:
                            pass  # The session says that it is missing.
                        except Exception:
                            if again:
                                continue
                            if not ending or observation.kind == "usage":
                                store_failed = True
                                raise
                            with suppress(Exception):
                                await recorder.miss(observation, "store_failed")
                        break
                    answered = answered or observation.kind == "result"
        except ExternalAgentError:
            pass  # As the CLI ended, or the log holds what the adapter refuses each time.
        except Exception:
            # An exit is reported like this too. Otherwise the log stays, for another try.
            if store_failed or not run.kept.was_read:
                raise

    try:
        async with (
            # A rejoined run first stores what was spent, also when its time is up.
            AsyncExitStack() as time_limit
        ):
            if rejoined is None:
                await time_limit.enter_async_context(
                    execution_deadline_scope(request.execution_deadline)
                )
                request.execution_deadline.require_admission("external session setup")
                if implicit_task:
                    await app.create_task(
                        TaskCreate(
                            task_id=task_id,
                            session_id=session_id,
                            type="external_agent",
                            input={"agent": adapter.name},
                        )
                    )
                task = await app.task_store.load_task(task_id)
                if task is not None and (
                    task.retry_series is not None or task.work_contract is not None
                ):
                    raise ValueError(
                        "External agents require an ordinary task without a retry series or work contract."
                    )
                snapshot = await app.task_store.load_invocation_snapshot(task_id)
                if snapshot is None:
                    raise ValueError("External task does not exist.")
                request = run_request_with_task_invocation(request, snapshot)
                request = request.model_copy(
                    update={"labels": request.labels or dict(snapshot.invocation.access_labels)}
                )
                if snapshot.invocation.resource_access is not None:
                    await access.enter_async_context(
                        execution_access(
                            snapshot.invocation.resource_access,
                            app.resource_access_policy,
                            request.labels,
                            store=app.session_store,
                            session_id=session_id,
                        )
                    )
                # Persist only protected input; the original prompt stays in the owned SDK call.
                persisted = request.model_copy(
                    update={
                        "messages": [
                            Message.model_validate(
                                app._secret_redactor.redact_json(message.model_dump(mode="json"))
                            )
                            for message in (request.messages or [Message.text("user", prompt)])
                        ],
                        "metadata": app._secret_redactor.redact_json(request.metadata),
                    }
                )
                session = await app.session_store.create(
                    persisted,
                    identity=SessionIdentity(
                        provider_name=adapter.provider_name,
                        model=adapter.model or CLI_DEFAULT_MODEL,
                        runtime_name="external_agent",
                    ),
                )
                session = await app.session_store.transition_status(
                    session_id,
                    from_statuses={SessionStatus.PENDING},
                    to_status=SessionStatus.RUNNING,
                )
            else:
                session, attached = rejoined.kept.session, rejoined.task
            _activate_owned_session_run_fence(session)
            app._session_control.register_active_control_task(session_id, owner)
            monitor = asyncio.create_task(observe_interrupt())
            recorder = ExternalAgentRecorder(app, session, request)
            if rejoined is not None:
                kept = rejoined.kept
                recorder.rejoin(kept)
                run.heed()
            else:
                kept = recorder.kept = KeptRun(
                    session,
                    request.budget_limits,
                    lambda: recorder.gateway_usage_authoritative,
                    lambda: recorder.redactor,
                    session_store=app.session_store,
                )
                attached = await app._session_tasks.start_task(
                    task_id=task_id,
                    session=session,
                    worker_id=request.task_worker_id,
                    lease_expires_at=request.task_lease_expires_at,
                )
            kept.process_ends = process_ends
            assert attached is not None
            await app._session_control.execution_presence.ensure(session, task_id=attached.id)
            # Not before this process is known as the session's owner, or that is only half done.
            if run.handler is not None and rejoined is not None and kept.keeps_on_stop:
                run.handler.can_leave.set()
            if rejoined is None:
                await recorder.emit(EventType.SESSION_STARTED, {"external_agent": adapter.name})
                await recorder.emit(EventType.TASK_STARTED, {"task_id": attached.id})
            else:
                if session.invocation.resource_access is not None:
                    await access.enter_async_context(
                        execution_access(
                            session.invocation.resource_access,
                            app.resource_access_policy,
                            session.labels,
                            store=app.session_store,
                            session_id=session_id,
                        )
                    )
                await come_after(recorder)
                await recorder.emit(
                    "custom.external_agent.rejoined", {"external_agent": adapter.name}
                )
            output: Any = None
            context = new_context(kept)
            authority = register_run(app, session, context, request.budget_limits)
            if rejoined is None:
                request.execution_deadline.require_admission("external agent launch")
                await recorder.check_budget()
            else:
                await rejoined.alook()
                await run.whole(store_log(rejoined, recorder))
                booked = True
                run.heed()
                if recorder.refused is not None:
                    # No other try stores it, and the CLI must not go on until one has failed.
                    launched = True
                    raise recorder.refused
                if not rejoined.over:
                    await time_limit.enter_async_context(
                        execution_deadline_scope(request.execution_deadline)
                    )
                    await recorder.check_budget()
            if rejoined is None or not rejoined.over:
                await refuse_model_call_after_task_cancellation()
            launched = True
            async with aclosing(adapter.stream(context)) as stream:
                async for observation in stream:
                    # A raw event repeats what the CLI already did; it admits no work.
                    if recorder.gateway_usage_authoritative and observation.kind != "raw":
                        await recorder.check_budget()
                        if (
                            observation.kind == "usage"
                            and observation.payload.get("cost_status") != "reported"
                        ):
                            continue
                    await recorder.record(observation)
                    if observation.kind == "result" and observation.id != result_id:
                        if result_id is not None:
                            raise ExternalAgentError("External adapter returned multiple results.")
                        result_id = observation.id
                        output = recorder.redactor.redact_json(observation.payload.get("output"))
            all_read = True
            if result_id is None:
                raise ExternalAgentError("External adapter exited without a result.")
            await recorder.settle_usage()
            if context.pending_model_usage:
                raise ExternalAgentError("External run accounting requires reconciliation.")
            if not recorder.usage_observed:
                await recorder.record(ExternalAgentEvent("usage", {}, "runtime:missing-usage"))
            await recorder.finish_text()
            if recorder.usage_unchecked:
                await recorder.check_budget()
            if output_schema is not None:
                Draft202012Validator(output_schema).validate(output)
            await join_cleanup(stop_monitor())
            if _enclosing_task_cancellation_requested():
                # The CLI may have made its result up after a refusal, and it can end before
                # the observer looks. Either way the run ends as one that was stopped.
                raise ExternalAgentError(_TASK_STOPPED)
        run.ending = True
        answer = Message.text("assistant", str(app._secret_redactor.redact_json(output)))

        async def store_answer() -> None:
            assert session is not None
            if answer not in await app.session_store.load_transcript(session.id):
                await app.session_store.append_transcript_messages(session.id, [answer])

        completed_attempted = False

        async def mark_completed() -> None:
            nonlocal completed_attempted
            assert session is not None
            if completed_attempted:
                latest = await app.session_store.load(session.id)
                if (
                    latest is not None
                    and (latest.instance_id, latest.run_epoch)
                    == (session.instance_id, session.run_epoch)
                    and latest.status is SessionStatus.COMPLETED
                ):
                    return
            completed_attempted = True
            await app.session_store.transition_status(
                session.id, from_statuses={SessionStatus.RUNNING}, to_status=SessionStatus.COMPLETED
            )

        async def finish_completed_task() -> None:
            assert app.task_store is not None
            assert attached is not None
            now = await app.task_store.load_task(attached.id)
            if now is None or now.status is not TaskStatus.COMPLETED:
                await _settle_task(app, attached, request, error=None)

        await despite_a_closing_loop(store_answer)
        await despite_a_closing_loop(mark_completed)
        await despite_a_closing_loop(
            partial(
                _emit_session_event_once,
                app,
                session,
                recorder,
                f"external-ended-{session.instance_id}-{session.run_epoch}",
                EventType.SESSION_COMPLETED,
                {"external_agent": adapter.name},
                check_event_type=True,
            )
        )
        await despite_a_closing_loop(finish_completed_task)
        ending = _Ending.FINISHED
        return ExternalAgentResult(session.id, attached.id, output)
    except BaseException as failure:
        run.ending = True
        # Joined cleanup leaves the request pending again. It has been heard, and this task
        # has nobody above it who waits for it.
        consume_pending_task_cancellation()
        await absorb_consumed_cancellation_delivery()
        # From here on it isn't interrupted: a stop that comes is noted, and the caller gets
        # its cancellation when the run has ended.
        if await rejoinable_again(failure):
            raise ValueError(
                f"The run couldn't be rejoined ({type(failure).__name__}). Its CLI and log were "
                "left alone: try again, or settle it with recover_external_agent_run."
            ) from None
        if await left_to_the_next_process():
            _LOGGER.info(
                "A kept run is left to the next worker, as this one's process ends: session_id=%s",
                session_id,
            )
            raise asyncio.CancelledError from None
        cli_stopped = True
        loop_closing = False

        def mark_loop_closing() -> None:
            nonlocal loop_closing
            loop_closing = True

        if rejoined is None and kept is not None and kept.left:
            # The adapter left the CLI alone, and something else ends the run after all.
            if kept.started_by_sandbox is not None and kept.sandbox_record is not None:
                cli_stopped = await stop_left_or_rejoined(
                    kept.sandbox_record,
                    kept.started_by_sandbox.epoch,
                    sandbox_keep=kept.started_by_sandbox,
                    on_cancelled=mark_loop_closing,
                )
            elif kept.directories:
                record = read_run(kept.directories[0].parent, kept.session)
                cli_stopped = await stop_left_or_rejoined(
                    record, kept.session.run_epoch, on_cancelled=mark_loop_closing
                )
        if rejoined is not None:
            with suppress(Exception):
                await rejoined.alook()
            if not isinstance(failure, ExternalCleanupIncomplete):
                stop_epoch = (
                    rejoined.record.controller_epoch
                    if isinstance(rejoined.record, SandboxRunRecord)
                    else rejoined.kept.session.run_epoch
                )
                cli_stopped = await stop_left_or_rejoined(
                    rejoined.record,
                    stop_epoch,
                    sandbox_keep=rejoined.kept.joins_sandbox,
                    on_cancelled=mark_loop_closing,
                )
            with suppress(Exception):
                await rejoined.alook_again()
        if isinstance(failure, ExternalCleanupIncomplete) and authority is not None:
            if recorder is not None and session is not None:
                with suppress(Exception):
                    await despite_a_closing_loop(
                        partial(
                            _emit_session_event_once,
                            app,
                            session,
                            recorder,
                            f"external-cleanup-pending-{session.instance_id}-{session.run_epoch}",
                            "custom.external_agent.cleanup_pending",
                            {"external_agent": True},
                        ),
                        on_cancelled=mark_loop_closing,
                    )
            await settle_external_cleanup(failure, authority.quiesced, closing_loop=loop_closing)
            if expired():
                failure = ExecutionDeadlineExceeded(request.execution_deadline, "cleanup")
                failure.__dict__["execution_deadline"] = request.execution_deadline.inspection()
        # Whatever the adapter made of it, a stop that was sent by now is what ended the run.
        own_stop = run.own_stop
        stopped = own_stop is not None or isinstance(failure, asyncio.CancelledError)
        if own_stop == _ACCESS_REVOKED:
            failure = ResourceAccessDenied()
        operator_interrupted = False
        # The CLI may also have ended by itself after the gateway refused its call.
        task_stopped = (
            _enclosing_task_cancellation_requested()
            and not request.execution_deadline.expired
            and (not stopped or own_stop == _TASK_STOPPED)
            and not run.caller_cancelled
        )
        if recorder is not None and recorder.budget_exhausted and not stopped:
            failure = ExternalAgentBudgetExceeded("External agent budget cannot admit more work.")
        cli_lost = (
            rejoined is not None
            and rejoined.unexplained
            and cli_stopped
            and not (stopped or task_stopped or expired())
            and not (recorder is not None and (recorder.budget_exhausted or recorder.refused))
        )
        if cli_lost:
            failure = ExternalAgentError(_CLI_LOST)

        async def settle(exc: BaseException = failure) -> None:
            nonlocal operator_interrupted
            # The adapter stream has joined its cleanup. Retire the observer
            # before our own terminal transition can look like lost authority.
            await despite_a_closing_loop(stop_monitor)
            if recorder is not None:
                await despite_a_closing_loop(partial(recorder.settle_usage, ending=True))
            assert app.task_store is not None
            overran = expired()
            error: dict[str, Any] = {
                "error": "ExecutionDeadlineExceeded" if overran else type(exc).__name__,
                "external_agent": adapter.name,
            }
            codes = exc.codes if isinstance(exc, ExternalAgentError) and not overran else {}
            if codes:
                error["codes"] = codes
            if cli_lost:
                error["message"] = _CLI_LOST
            if task_stopped and _enclosing_task_cancelled():
                error["reason"] = INTERRUPTION_REASON_TASK_CANCELLED
            current = await despite_a_closing_loop(partial(app.session_store.load, session_id))
            operator_interrupted = (
                not overran
                and session is not None
                and current is not None
                and current.instance_id == session.instance_id
                and current.run_epoch == session.run_epoch
                and current.status is SessionStatus.INTERRUPTING
            )
            target_session = session if session is not None else current
            if current is not None and current.status is SessionStatus.COMPLETED:
                assert target_session is not None
                await despite_a_closing_loop(
                    partial(
                        _emit_session_event_once,
                        app,
                        target_session,
                        recorder,
                        f"external-ended-{target_session.instance_id}-{target_session.run_epoch}",
                        EventType.SESSION_COMPLETED,
                        {"external_agent": adapter.name},
                        check_event_type=True,
                    )
                )
                if attached is not None:

                    async def finish_already_completed_task() -> None:
                        assert app.task_store is not None
                        assert attached is not None
                        # What stopped the run may have come just after this was stored.
                        now = await app.task_store.load_task(attached.id)
                        if now is None or now.status is not TaskStatus.COMPLETED:
                            await _settle_task(app, attached, request, error=None)

                    await despite_a_closing_loop(finish_already_completed_task)
                return
            if (
                recorder is not None
                and session is not None
                and current is not None
                and current.instance_id == session.instance_id
                and current.run_epoch == session.run_epoch
            ):
                if (
                    rejoined is not None
                    and cli_stopped
                    and not (all_read or (booked and rejoined.ended_before))
                ):
                    await despite_a_closing_loop(
                        partial(store_log, rejoined, recorder, ending=True)
                    )
                await despite_a_closing_loop(recorder.check_usage_at_the_end)
            cancelled = (
                operator_interrupted
                or task_stopped
                or (
                    not overran
                    and own_stop != _ACCESS_REVOKED
                    and (stopped or run.caller_cancelled)
                )
            )
            target_status = SessionStatus.INTERRUPTED if cancelled else SessionStatus.FAILED
            if current is not None:
                ended_attempted = False

                async def mark_ended() -> None:
                    nonlocal ended_attempted
                    if ended_attempted:
                        latest = await app.session_store.load(session_id)
                        if (
                            latest is not None
                            and target_session is not None
                            and (latest.instance_id, latest.run_epoch)
                            == (target_session.instance_id, target_session.run_epoch)
                            and latest.status is target_status
                        ):
                            return
                    ended_attempted = True
                    await app.session_store.transition_status(
                        session_id,
                        from_statuses={
                            SessionStatus.PENDING,
                            SessionStatus.RUNNING,
                            SessionStatus.INTERRUPTING,
                        },
                        to_status=target_status,
                    )

                await despite_a_closing_loop(mark_ended)
            if target_session is not None:
                if recorder is not None:
                    recorder.text_stream.abort()
                    if recorder.usage_refused or (
                        launched
                        and not recorder.gateway_usage_authoritative
                        and not (answered and rejoined is not None and rejoined.known)
                    ):
                        # An interrupted loop may have incurred an unreported call,
                        # even if earlier steps supplied complete usage.
                        await despite_a_closing_loop(
                            partial(
                                _emit_session_event_once,
                                app,
                                target_session,
                                recorder,
                                (
                                    f"external-unknown-usage-{target_session.instance_id}"
                                    f"-{target_session.run_epoch}"
                                ),
                                EventType.MODEL_COMPLETED,
                                {
                                    "usage": {},
                                    "external_agent": True,
                                    "usage_outcome": "unknown_after_interruption",
                                },
                            )
                        )
                await despite_a_closing_loop(
                    partial(
                        _emit_session_event_once,
                        app,
                        target_session,
                        recorder,
                        f"external-ended-{target_session.instance_id}-{target_session.run_epoch}",
                        EventType.SESSION_INTERRUPTED if cancelled else EventType.SESSION_FAILED,
                        error,
                        check_event_type=True,
                    )
                )

            async def settle_task() -> None:
                assert app.task_store is not None
                # A storage acknowledgement can fail after attaching the task.
                # Recover only the exact session and owner this entrance created.
                settling_task = attached
                if settling_task is None:
                    candidate = await app.task_store.load_task(task_id)
                    if (
                        candidate is not None
                        and candidate.session_id == session_id
                        and candidate.worker_id == request.task_worker_id
                    ):
                        settling_task = candidate
                # An unattached caller-created task stays untouched because this run
                # never acquired ownership; an implicit task is created and settled here.
                # Worker cancellation settlement belongs to the worker (including
                # restartable shutdown and operator cancellation).
                if settling_task is not None:
                    now = await app.task_store.load_task(settling_task.id)
                    if now is None or now.status in _SETTLED_TASK_STATUSES:
                        return
                    if operator_interrupted and request.task_worker_id is not None:
                        if _task_cancellation_requested(now):
                            return
                        async with managed_task_lease_mutation(
                            task_id=settling_task.id,
                            worker_id=request.task_worker_id,
                            handoff_id=settling_task.interrupted_handoff_id,
                            presented_lease_expires_at=request.task_lease_expires_at,
                        ) as managed:
                            await app.task_store.request_claimed_task_cancellation(
                                settling_task.id,
                                request.task_worker_id,
                                managed.lease_expires_at,
                                {"error": "ExternalAgentInterrupted"},
                                claim_generation=managed.claim_generation,
                            )
                    elif not cancelled:
                        await _settle_task(app, settling_task, request, error=error)
                    elif request.task_worker_id is None:
                        await app.task_store.cancel_task(settling_task.id)
                elif implicit_task:
                    owned_task = await app.task_store.load_task(task_id)
                    if (
                        owned_task is not None
                        and owned_task.worker_id is None
                        and owned_task.status not in _SETTLED_TASK_STATUSES
                    ):
                        if cancelled:
                            await app.task_store.cancel_task(task_id)
                        else:
                            await app.task_store.fail_task(task_id, error)

            await despite_a_closing_loop(settle_task)

        try:
            await settle()
            if cli_stopped:
                ending = _Ending.SETTLED
        except BaseException as settlement_error:
            if kept is not None and kept.is_kept and ending is _Ending.KEPT:
                _LOGGER.warning(
                    "A kept run couldn't be settled, and nothing tries again by itself: "
                    "session_id=%s error_type=%s. Its log is still there. Call "
                    "rejoin_external_agent_run while its session is running, or else "
                    "recover_external_agent_run.",
                    session_id,
                    type(settlement_error).__name__,
                )
            if not stopped:
                raise ExternalAgentError(
                    f"External cleanup failed ({type(settlement_error).__name__})."
                ) from None
        if stopped and own_stop is None:
            raise failure from None
        if operator_interrupted:
            raise ExternalAgentError("External session was interrupted by its operator.") from None
        if task_stopped:
            raise ExternalAgentError(_TASK_STOPPED) from None
        if own_stop is not None and own_stop != _ACCESS_REVOKED:
            raise ExternalAgentError(own_stop) from None
        if type(failure) is ExecutionDeadlineExceeded:
            cause = failure.__cause__
            if cause is not None:
                cause.__context__ = None  # What the adapter was handling may hold guest text.
            raise failure from cause
        if isinstance(failure, ExternalAgentError):
            raise failure from None
        raise ExternalAgentError(f"External harness failed ({type(failure).__name__}).") from None
    finally:
        if run.handler is not None:
            run.handler.can_leave.clear()
        try:
            await despite_a_closing_loop(release)
        finally:
            app._session_control.unregister_active_control_task(session_id, owner)
            _deactivate_session_run_fence(session_id)
            release_run(app, session_id)
            try:
                await access.aclose()
            finally:
                if kept is not None:
                    try:
                        if ending is not _Ending.KEPT:
                            await despite_a_closing_loop(partial(kept.discard, app.session_store))
                    except Exception as exc:
                        # The run has ended all the same. Recovering it deletes them.
                        _LOGGER.warning(
                            "The files of a kept run were left behind: session_id=%s error_type=%s",
                            session_id,
                            type(exc).__name__,
                        )
                    finally:
                        if kept.joins_sandbox is not None or kept.started_by_sandbox is not None:
                            with suppress(Exception):
                                await despite_a_closing_loop(kept.release_sandbox_resources)
                        # The claim of a run that is left ends with this process: only then may
                        # the next one have the run.
                        if run.handler is None or run.handler.left is None:
                            kept.release()
