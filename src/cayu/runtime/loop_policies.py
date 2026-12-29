from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from sys import maxsize
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cayu._validation import (
    canonical_durable_json_bytes,
    copy_durable_metadata,
    copy_json_value,
    require_clean_nonblank,
)
from cayu.messages import (
    Message,
    MessageRole,
    ToolCallPart,
    ToolResultPart,
    copy_message,
    detach_message,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.plans import UPDATE_PLAN_TOOL_NAME, Plan, current_plan, render_plan_as_data
from cayu.tools.outcomes import tool_result_held
from cayu.vaults import contains_redacted_secret

if TYPE_CHECKING:
    from cayu.runtime.model_steps import AssistantStepResult, StepClassification
    from cayu.sessions.records import Session


class BeforeStopAction(StrEnum):
    COMPLETE = "complete"
    CONTINUE = "continue"
    INTERRUPT = "interrupt"
    FAIL = "fail"


class BeforeStopDecision(BaseModel):
    """Control decision returned before Cayu marks a no-tool-call step complete."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    action: BeforeStopAction = BeforeStopAction.COMPLETE
    reason: str = "complete"
    message: Message | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    accept_output_limit: bool = False
    """Complete even though the step stopped at its output token limit.

    Without it, a step with no tool calls whose finish reason is ``length`` fails
    the run with ``failure_code="model_output_limit"``.
    """

    @classmethod
    def complete(cls, reason: str = "complete", **metadata: Any) -> BeforeStopDecision:
        return cls(action=BeforeStopAction.COMPLETE, reason=reason, metadata=metadata)

    @classmethod
    def accept_truncated(
        cls,
        reason: str = "accept truncated answer",
        *,
        metadata: dict[str, Any] | None = None,
    ) -> BeforeStopDecision:
        """Complete with an answer that the model's output token limit cut off."""

        return cls(
            action=BeforeStopAction.COMPLETE,
            reason=reason,
            metadata={} if metadata is None else metadata,
            accept_output_limit=True,
        )

    @classmethod
    def continue_with(
        cls,
        message: Message,
        *,
        reason: str = "continue",
        metadata: dict[str, Any] | None = None,
    ) -> BeforeStopDecision:
        return cls(
            action=BeforeStopAction.CONTINUE,
            reason=reason,
            message=message,
            metadata={} if metadata is None else metadata,
        )

    @classmethod
    def interrupt(
        cls,
        reason: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> BeforeStopDecision:
        return cls(
            action=BeforeStopAction.INTERRUPT,
            reason=reason,
            metadata={} if metadata is None else metadata,
        )

    @classmethod
    def fail(
        cls,
        reason: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> BeforeStopDecision:
        return cls(
            action=BeforeStopAction.FAIL,
            reason=reason,
            metadata={} if metadata is None else metadata,
        )

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str, info) -> str:
        return require_clean_nonblank(value, info.field_name)

    @field_validator("message")
    @classmethod
    def copy_message(cls, value: Message | None) -> Message | None:
        if value is None:
            return None
        return copy_message(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @model_validator(mode="after")
    def validate_action_payload(self) -> BeforeStopDecision:
        if self.action == BeforeStopAction.CONTINUE:
            if self.message is None:
                raise ValueError("Continue before-stop decisions require a message.")
            if self.message.role != MessageRole.USER:
                raise ValueError("Continue before-stop decisions require a user message.")
        elif self.message is not None:
            raise ValueError("Only continue before-stop decisions can include a message.")
        if self.accept_output_limit and self.action != BeforeStopAction.COMPLETE:
            raise ValueError("Only complete before-stop decisions can accept an output limit.")
        return self


class BeforeStopContext:
    """Immutable context passed to loop policies at the before-stop boundary."""

    def __init__(
        self,
        *,
        session: Session,
        step_result: AssistantStepResult,
        classification: StepClassification,
        step: int,
        max_steps: int | None,
        metadata: dict[str, Any],
        messages: Sequence[Message] = (),
        continuation_message_indices: Iterable[int] = (),
        _withheld_tool_names: Iterable[str] = (),
    ) -> None:
        self._session = session.model_copy(deep=True)
        self._messages = tuple(messages)
        # Tools registered to the agent that this session's tool capability
        # ceiling leaves out, so the model cannot call them in this session.
        self._withheld_tool_names = frozenset(_withheld_tool_names)
        self._continuation_message_indices = frozenset(continuation_message_indices)
        if any(
            type(index) is not int or not 0 <= index < len(self._messages)
            for index in self._continuation_message_indices
        ):
            raise ValueError("Continuation message indices must address context messages.")
        self._step_result = step_result
        self._classification = classification
        self._step = step
        self._max_steps = max_steps
        self._metadata = copy_json_value(metadata, "metadata")

    @property
    def session(self) -> Session:
        return self._session.model_copy(deep=True)

    @property
    def step_result(self) -> AssistantStepResult:
        return self._step_result

    @property
    def classification(self) -> StepClassification:
        return self._classification

    @property
    def step(self) -> int:
        return self._step

    @property
    def max_steps(self) -> int | None:
        return self._max_steps

    @property
    def metadata(self) -> dict[str, Any]:
        return copy_json_value(self._metadata, "metadata")

    @property
    def messages(self) -> tuple[Message, ...]:
        """Durable conversation messages at this boundary, oldest first.

        Includes tool results and runtime-authored continuation messages. An
        empty model step that produced nothing is not a message and is absent.
        """

        return tuple(detach_message(message) for message in self._messages)

    @property
    def continuation_message_indices(self) -> frozenset[int]:
        """Positions of this policy's retained, durably appended continuation sequence."""

        return self._continuation_message_indices


class BeforeToolRoundDecision(BaseModel):
    """What a loop policy decides about the tool calls the model just asked for."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    action: Literal["proceed", "answer", "interrupt"] = "proceed"
    reason: str = "proceed"
    message: str | None = None
    tool_call_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def proceed(cls) -> BeforeToolRoundDecision:
        """Run the calls."""

        return cls()

    @classmethod
    def answer(
        cls,
        message: str,
        *,
        tool_call_ids: Iterable[str] = (),
        reason: str = "answered",
        metadata: dict[str, Any] | None = None,
    ) -> BeforeToolRoundDecision:
        """Answer the calls with ``message`` instead of running them; the run goes on.

        With ``tool_call_ids``, ``message`` answers only those. The others don't
        run either: the model reads that they didn't fail and can be asked for again.
        """

        return cls(
            action="answer",
            reason=reason,
            message=message,
            tool_call_ids=tuple(tool_call_ids),
            metadata=metadata or {},
        )

    @classmethod
    def interrupt(
        cls, reason: str, *, metadata: dict[str, Any] | None = None
    ) -> BeforeToolRoundDecision:
        """End the run without running any of the calls."""

        return cls(action="interrupt", reason=reason, metadata=metadata or {})

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @model_validator(mode="after")
    def validate_decision(self) -> BeforeToolRoundDecision:
        require_clean_nonblank(self.reason, "reason")
        if self.message is not None:
            require_clean_nonblank(self.message, "message")
        if (self.message is not None) != (self.action == "answer"):
            raise ValueError("An answer, and only an answer, needs a message.")
        if self.tool_call_ids and self.message is None:
            raise ValueError("Only an answer names tool calls.")
        return self


@dataclass(frozen=True, kw_only=True)
class BeforeToolRoundContext:
    """What a loop policy sees before a response's tool calls run: its own copies."""

    session: Session
    #: Every call of the model's response, in the order the model wrote them.
    tool_calls: tuple[ToolCallPart, ...]
    step: int
    max_steps: int | None
    metadata: dict[str, Any]
    _messages: tuple[Message, ...] = field(default=(), repr=False)
    #: What the run remembers of its latest responses, this one last: a key per tool call id.
    _asked: tuple[Mapping[str, object], ...] = field(default=(), repr=False)
    #: How many responses before this one are known to follow each other.
    _consecutive: int = field(default=maxsize, repr=False)

    @property
    def messages(self) -> tuple[Message, ...]:
        """The current turn's messages before this response, oldest first.

        A turn that was interrupted or failed goes on when the session is
        resumed. It is over once it completed or a policy ended the run.
        """

        return tuple(detach_message(message) for message in self._messages)


class LoopPolicy:
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def adoption_replay_identity(self) -> str | None:
        """Return stable, versioned identity for explicit profile-adoption replay.

        Stateful request policies must override this property when they can be
        used with ``ResumeRequest.profile_adoption``. The identity must change
        whenever configuration that can affect policy behavior changes. A
        missing identity fails that combination closed without affecting
        ordinary run or resume requests.
        """

        return None

    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        """Run when the model step has no tool calls and Cayu is about to complete."""

        return BeforeStopDecision.complete()

    async def before_tool_round(self, context: BeforeToolRoundContext) -> BeforeToolRoundDecision:
        """Run when the model asked for tool calls and none of them has started.

        An exception fails the run, and none of the calls runs.
        """

        return BeforeToolRoundDecision.proceed()


class RequireFinalTool(LoopPolicy):
    """Keep a turn going until one of ``tool_names`` has returned without error.

    Some agents must end every turn through a specific tool, for example a
    clarification question or a recorded proposal. Models occasionally stop
    before calling one, sometimes with an empty step. This policy appends a
    reminder and lets the model continue, up to ``max_reminders`` times, and then
    interrupts (or fails) the session with a reason instead of completing it.

    The turn is read from the durable conversation: messages after the latest
    user message other than this policy's own durably receipted reminder. Matching
    reminder text in a real user message still starts a new turn. A tool result counts
    when its ``tool_name`` is listed and ``is_error`` is false, so tools should
    return ``is_error=True`` for failures. The policy keeps no state between
    calls; continuation provenance is checkpointed with each reminder so counts
    survive restarts and recovery.

    The policy is not enforced where it cannot be met. When every listed tool is
    registered to the agent but left out of the session's tool capability
    ceiling, as in a fork whose ceiling holds none of the agent's tools, the
    turn completes with the model's answer, without reminders, and the
    decision's metadata carries ``final_tool_available: false``. A listed name
    that isn't registered to the agent at all is still enforced, so a
    misconfigured policy keeps interrupting instead of passing silently.
    """

    def __init__(
        self,
        tool_names: Iterable[str],
        *,
        reminder: str | None = None,
        max_reminders: int = 2,
        on_exhausted: BeforeStopAction = BeforeStopAction.INTERRUPT,
    ) -> None:
        if isinstance(tool_names, (str, bytes)):
            raise TypeError("tool_names must be an iterable of tool names.")
        names = tuple(require_clean_nonblank(name, "tool_names") for name in tool_names)
        if not names:
            raise ValueError("tool_names must name at least one tool.")
        if len(set(names)) != len(names):
            raise ValueError("tool_names must not contain duplicates.")
        if type(max_reminders) is not int or max_reminders < 0:
            raise ValueError("max_reminders must be a non-negative integer.")
        on_exhausted = BeforeStopAction(on_exhausted)
        if on_exhausted not in (BeforeStopAction.INTERRUPT, BeforeStopAction.FAIL):
            raise ValueError("on_exhausted must be interrupt or fail.")
        listed = ", ".join(names)
        self._tool_names = names
        self._reminder = require_clean_nonblank(
            reminder
            if reminder is not None
            else f"You have not finished this turn. End it by calling one of: {listed}.",
            "reminder",
        )
        self._max_reminders = max_reminders
        self._on_exhausted = on_exhausted
        material = "\0".join((*names, self._reminder, str(max_reminders), on_exhausted.value))
        self._digest = sha256(material.encode("utf-8")).hexdigest()

    @property
    def tool_names(self) -> tuple[str, ...]:
        return self._tool_names

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="cayu.loop.require_final_tool",
            behavior_version="1",
            implementation_version=f"sha256:{self._digest}",
        )

    @property
    def adoption_replay_identity(self) -> str:
        return f"cayu.loop.require_final_tool:1:sha256:{self._digest}"

    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        reminders = 0
        for index in range(len(context._messages) - 1, -1, -1):
            message = context._messages[index]
            for part in message.content:
                if (
                    type(part) is ToolResultPart
                    and part.tool_name in self._tool_names
                    and (not part.is_error or tool_result_held(part.structured))
                ):
                    return BeforeStopDecision.complete(
                        "final tool held for a person" if part.is_error else "final tool returned",
                        tool_name=part.tool_name,
                    )
            if message.role != MessageRole.USER or any(
                type(part) is ToolResultPart for part in message.content
            ):
                continue
            # Provenance binds the durable message to this policy's configuration.
            # Its text may have been redacted before publication.
            if index in context.continuation_message_indices:
                reminders += 1
                continue
            break
        if all(name in context._withheld_tool_names for name in self._tool_names):
            return BeforeStopDecision.complete(
                "final tool not available",
                final_tool_available=False,
                tool_names=list(self._tool_names),
            )
        if reminders < self._max_reminders:
            return BeforeStopDecision.continue_with(
                Message.text("user", self._reminder),
                reason="final tool required",
                metadata={"reminder": reminders + 1, "tool_names": list(self._tool_names)},
            )
        reason = (
            f"Turn ended without a successful call to one of: {', '.join(self._tool_names)} "
            f"after {reminders} reminder(s)."
        )
        metadata = {"reminders": reminders, "tool_names": list(self._tool_names)}
        if self._on_exhausted == BeforeStopAction.FAIL:
            return BeforeStopDecision.fail(reason, metadata=metadata)
        return BeforeStopDecision.interrupt(reason, metadata=metadata)


class RequirePlanDone(LoopPolicy):
    """Keep a session from completing while the model's plan has open steps.

    The plan is the one ``PlanTool`` records (see :func:`cayu.runtime.current_plan`).
    A step is open while it is ``pending`` or ``in_progress``. When the model stops
    with open steps, this policy appends a reminder that lists the open steps, as
    escaped data under the same "your own notes" notice as every plan the model
    is shown, and lets the model continue, up to ``max_reminders`` times in one
    turn, and then interrupts (or fails) the session with a reason. A session with no plan, or whose steps
    are all ``done`` or ``skipped``, completes as usual.

    Reminders are counted the way ``RequireFinalTool`` counts them: from this
    policy's durably receipted reminders since the latest real user message, so
    counts survive restarts and recovery. The policy keeps no state of its own.
    """

    def __init__(
        self,
        *,
        tool_name: str = UPDATE_PLAN_TOOL_NAME,
        # The same default as RequireFinalTool, so the two before-stop policies agree.
        max_reminders: int = 2,
        on_exhausted: BeforeStopAction = BeforeStopAction.INTERRUPT,
    ) -> None:
        tool_name = require_clean_nonblank(tool_name, "tool_name")
        if type(max_reminders) is not int or max_reminders < 0:
            raise ValueError("max_reminders must be a non-negative integer.")
        on_exhausted = BeforeStopAction(on_exhausted)
        if on_exhausted not in (BeforeStopAction.INTERRUPT, BeforeStopAction.FAIL):
            raise ValueError("on_exhausted must be interrupt or fail.")
        self._tool_name = tool_name
        self._max_reminders = max_reminders
        self._on_exhausted = on_exhausted
        material = "\0".join((tool_name, str(max_reminders), on_exhausted.value))
        self._digest = sha256(material.encode("utf-8")).hexdigest()

    @property
    def tool_name(self) -> str:
        return self._tool_name

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="cayu.loop.require_plan_done",
            behavior_version="1",
            implementation_version=f"sha256:{self._digest}",
        )

    @property
    def adoption_replay_identity(self) -> str:
        return f"cayu.loop.require_plan_done:1:sha256:{self._digest}"

    async def before_stop(self, context: BeforeStopContext) -> BeforeStopDecision:
        plan = current_plan(context._messages, tool_name=self._tool_name)
        if plan is None or not plan.open_steps:
            return BeforeStopDecision.complete("plan done")
        open_steps = plan.open_steps
        reminders = 0
        for index in range(len(context._messages) - 1, -1, -1):
            message = context._messages[index]
            if message.role != MessageRole.USER or any(
                type(part) is ToolResultPart for part in message.content
            ):
                continue
            if index in context.continuation_message_indices:
                reminders += 1
                continue
            break
        open_numbers = [number for number, step in enumerate(plan.steps, start=1) if step.open]
        if reminders < self._max_reminders:
            message, listed = self._reminder(plan, open_numbers)
            return BeforeStopDecision.continue_with(
                message,
                reason="plan has open steps",
                # Counts and a step number only: the decision's metadata stays small
                # whatever the plan's size, inside the durable metadata limit.
                metadata={
                    "reminder": reminders + 1,
                    "open_step_count": len(open_numbers),
                    "listed_open_step_count": listed,
                    "first_open_step": open_numbers[0],
                    "plan_tool_name": self._tool_name,
                },
            )
        metadata = {
            "open_step_count": len(open_numbers),
            "first_open_step": open_numbers[0],
            "plan_tool_name": self._tool_name,
        }
        reason = (
            f"Turn ended with {len(open_steps)} open plan step(s) after {reminders} reminder(s)."
        )
        metadata = {"reminders": reminders, **metadata}
        if self._on_exhausted == BeforeStopAction.FAIL:
            return BeforeStopDecision.fail(reason, metadata=metadata)
        return BeforeStopDecision.interrupt(reason, metadata=metadata)

    def _reminder(self, plan: Plan, open_numbers: list[int]) -> tuple[Message, int]:
        """Return the reminder listing as many open steps as one message holds.

        The reminder is a transcript message, held to the durable document limit.
        It lists every open step whenever that fits, which any plan the tool's
        result admits does; otherwise it lists the first ones and says how many
        more there are, so it never overruns the limit or claims more than it shows.
        """

        def build(count: int) -> Message:
            rest = len(open_numbers) - count
            text = (
                f"Your plan still has {len(open_numbers)} open step(s). Finish them, or call "
                f"{self._tool_name} to mark each one done or skipped, before you stop."
            )
            if rest:
                text += (
                    f" {rest} of them are not listed below: listing them would exceed the "
                    f"durable document limit of one message. Your latest {self._tool_name} "
                    "result lists every step."
                )
            listed = render_plan_as_data(
                plan, tool_name=self._tool_name, numbers=open_numbers[:count]
            )
            return Message.text("user", f"{text}\n{listed}")

        def fits(count: int) -> Message | None:
            try:
                return build(count)
            except ValueError:
                return None

        message = fits(len(open_numbers))
        if message is not None:
            return message, len(open_numbers)
        low, high = 0, len(open_numbers)
        while low < high - 1:
            middle = (low + high) // 2
            low, high = (middle, high) if fits(middle) is not None else (low, middle)
        return build(low), low


LOOP_POLICY_ANSWERED = "loop_policy_answered"
REPEATED_TOOL_CALL_REASON = "repeated_tool_call"


class RepeatedToolCallPolicy(LoopPolicy):
    """End a run whose model keeps asking for the same tool call.

    Two calls are the same when they name the same tool with equal arguments. The
    count of a call is how often the model asked for it in a row, whatever became
    of it: a call that failed, was denied or was answered by this policy counts
    like one that ran. A response continues the row when it asks for the same calls
    as the response before it, in any order and number. A response with another
    call, or with none, starts a new row, and so does a new turn. Only calls that are
    known to be the same, in responses known to follow each other, are counted.

    The first response of a row that brings a call to ``warn_at`` is answered with
    ``warning`` instead of run. The one that brings a call to ``stop_at`` ends the
    run with ``REPEATED_TOOL_CALL_REASON``. Every other response runs.

    Calls to ``ignore_tools``, such as a tool that polls, are never counted.
    """

    def __init__(
        self,
        *,
        warn_at: int,
        stop_at: int,
        ignore_tools: Iterable[str] = (),
        warning: str | None = None,
    ) -> None:
        if type(warn_at) is not int or warn_at < 2:
            raise ValueError("warn_at must be an integer of at least 2.")
        if type(stop_at) is not int or stop_at <= warn_at:
            raise ValueError("stop_at must be an integer greater than warn_at.")
        if isinstance(ignore_tools, (str, bytes)):
            raise TypeError("ignore_tools must be an iterable of tool names.")
        self._warn_at = warn_at
        self._stop_at = stop_at
        self._ignore_tools = frozenset(
            require_clean_nonblank(name, "ignore_tools") for name in ignore_tools
        )
        self._warning = None if warning is None else require_clean_nonblank(warning, "warning")
        material = canonical_durable_json_bytes(
            [warn_at, stop_at, sorted(self._ignore_tools), self._warning], "repeated_tool_call"
        )
        self._digest = sha256(material).hexdigest()

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="cayu.loop.repeated_tool_call",
            behavior_version="1",
            implementation_version=f"sha256:{self._digest}",
        )

    @property
    def adoption_replay_identity(self) -> str:
        return f"cayu.loop.repeated_tool_call:1:sha256:{self._digest}"

    async def before_tool_round(self, context: BeforeToolRoundContext) -> BeforeToolRoundDecision:
        remembered = list(context._asked)
        keys = remembered.pop() if remembered else {}
        asked = [
            (keys.get(call.tool_call_id) or _transcript_key(call), call)
            for call in context.tool_calls
        ]
        watched = [(key, call) for key, call in asked if call.tool_name not in self._ignore_tools]
        if not watched:
            return BeforeToolRoundDecision.proceed()
        counts = Counter(key for key, _ in asked)
        warned = answered = False
        consecutive = context._consecutive
        # Back over the row only, however long the turn is.
        for message in reversed(context._messages):
            if message.role == MessageRole.TOOL:
                answered = any(
                    type(part) is ToolResultPart
                    and (part.structured or {}).get("reason") == LOOP_POLICY_ANSWERED
                    and (part.structured or {}).get("policy_reason") == REPEATED_TOOL_CALL_REASON
                    for part in message.content
                )
            elif message.role == MessageRole.ASSISTANT:
                if consecutive == 0:
                    break
                consecutive -= 1
                keys = remembered.pop() if remembered else {}
                before = Counter(
                    keys.get(part.tool_call_id) or _transcript_key(part)
                    for part in message.content
                    if type(part) is ToolCallPart
                )
                if before.keys() != counts.keys():
                    break
                counts += before
                warned = warned or answered
        most, call = max(watched, key=lambda item: counts[item[0]])
        count = counts[most]
        metadata = {"tool_name": call.tool_name, "count": count, "stop_at": self._stop_at}
        if count >= self._stop_at:
            return BeforeToolRoundDecision.interrupt(REPEATED_TOOL_CALL_REASON, metadata=metadata)
        if count < self._warn_at or warned:
            return BeforeToolRoundDecision.proceed()
        return BeforeToolRoundDecision.answer(
            self._warning
            or f"This call was not run. You have asked for {call.tool_name} with the same "
            f"arguments {count} times in a row. Use the results you already have, change the "
            f"arguments, use another tool, or finish. The run ends at {self._stop_at} times.",
            tool_call_ids=[call.tool_call_id for key, call in asked if key == most],
            reason=REPEATED_TOOL_CALL_REASON,
            metadata=metadata,
        )


def tool_call_key(tool_name: str, arguments: dict[str, Any]) -> object:
    """Equal for two calls of one tool with the same arguments, which it doesn't hold.

    Redacted arguments get a key that equals no other: different secrets, or different
    tools behind a gateway, look the same.
    """

    if contains_redacted_secret(arguments):
        return object()
    material = canonical_durable_json_bytes(arguments, "tool_call.arguments")
    return tool_name, sha256(material).hexdigest()


def _transcript_key(call: ToolCallPart) -> object:
    if call.arguments_state != "finalized":
        return object()
    return tool_call_key(call.tool_name, call.arguments)


def copy_before_stop_decision(decision: BeforeStopDecision) -> BeforeStopDecision:
    """Return an owned copy of a policy-provided decision.

    `BeforeStopDecision` is frozen and `Message` owns its payloads, so the only
    live reference the policy can still mutate is the `metadata` dict — copy
    just that at this trust boundary instead of rebuilding every field.
    """
    if type(decision) is not BeforeStopDecision:
        raise TypeError("Loop policies must return BeforeStopDecision instances.")
    return decision.model_copy(update={"metadata": copy_json_value(decision.metadata, "metadata")})


def validate_loop_policies(
    policies: Iterable[LoopPolicy] | None,
    *,
    field_name: str,
) -> tuple[LoopPolicy, ...]:
    if policies is None:
        return ()
    if isinstance(policies, (str, bytes)):
        raise TypeError(f"{field_name} must be an iterable of LoopPolicy instances.")
    try:
        copied = tuple(policies)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable of LoopPolicy instances.") from exc
    for policy in copied:
        if not isinstance(policy, LoopPolicy):
            raise TypeError(f"{field_name} must contain LoopPolicy instances.")
        require_clean_nonblank(policy.name, f"{field_name}.name")
    return copied
