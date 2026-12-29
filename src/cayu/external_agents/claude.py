"""Run Claude Code through an owned launcher.

See ``cayu guide external-agents`` for setup and examples.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, aclosing, suppress
from dataclasses import dataclass
from decimal import Decimal
from importlib import import_module
from typing import Any, Literal, get_args

from jsonschema import Draft202012Validator

from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.external_agents._cleanup import close_external_guest
from cayu.external_agents._process_exit import (
    exit_observation,
    natural_exit,
    require_successful_exit,
)
from cayu.external_agents.base import (
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentEvent,
    ExternalAgentLaunch,
    cli_ended_error,
    failure_codes,
    used_up_quota,
)
from cayu.external_agents.environment import join_cleanup, scrub_external_environment

_COUNTERS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


@dataclass(frozen=True)
class _RawEvent:
    event: dict[str, Any]


class _MessageTracker:
    """Track CLI frames from SDK receipt until the recorder finishes storing them."""

    def __init__(self) -> None:
        self.enqueued = 0
        self.finished = 0
        self.closed = False
        self.tracked = False
        self._changed = asyncio.Event()

    def _wake(self) -> None:
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()

    def finish_one(self) -> None:
        self.finished += 1
        self._wake()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._wake()

    async def wait_recorded(self, target: int, deadline: ExecutionDeadline) -> bool:
        while not self.closed and self.finished < target:
            remaining = deadline.remaining_seconds()
            if remaining is not None and remaining <= 0:
                return False
            changed = self._changed
            try:
                await asyncio.wait_for(changed.wait(), timeout=remaining)
            except TimeoutError:
                post = deadline.remaining_seconds()
                if post is not None and post <= 0:
                    return False
        return not self.closed


class _TrackedSendStream:
    """Count non-sentinel frames as the SDK enqueues them before direct handoff."""

    def __init__(self, inner: Any, tracker: _MessageTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    async def send(self, item: dict[str, Any]) -> None:
        tracked = item.get("type") not in {"end", "error"}
        if tracked:
            self._tracker.enqueued += 1
        try:
            await self._inner.send(item)
        except BaseException:
            if tracked:
                self._tracker.enqueued -= 1
            raise

    def send_nowait(self, item: dict[str, Any]) -> None:
        self._inner.send_nowait(item)
        if item.get("type") not in {"end", "error"}:
            self._tracker.enqueued += 1

    def close(self) -> None:
        self._inner.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)


def _tracked_client(sdk: Any, tracker: _MessageTracker, *, raw_events: bool) -> Any:
    """The SDK's client, tracking every CLI frame until its observations are recorded."""

    base = sdk.ClaudeSDKClient
    overrides: dict[str, Any] = {}

    def set_attribute(self: Any, name: str, value: Any) -> None:
        # The SDK assigns the query before starting its reader. By the time
        # connect returns a send may already be in flight, invisible to both
        # buffer statistics and any wrapper installed after initialization.
        if name == "_query" and value is not None:
            if not isinstance(value._message_send, _TrackedSendStream):
                value._message_send = _TrackedSendStream(value._message_send, tracker)
            tracker.tracked = True
        base.__setattr__(self, name, value)

    overrides["__setattr__"] = set_attribute

    if hasattr(base, "receive_messages"):

        async def receive_messages(self: Any) -> AsyncGenerator[Any]:
            if getattr(self, "_query", None) is None:
                async for message in base.receive_messages(self):
                    yield message
                return
            parse_message = import_module("claude_agent_sdk._internal.message_parser").parse_message
            try:
                while (event := await self._query.receive_frame()) is not None:
                    if not (
                        event.get("type") == "system"
                        and event.get("subtype") == "session_state_changed"
                        and event.get("sdk_host_only") is True
                    ):
                        # Partial messages are pieces of an `assistant` event that follows. A
                        # secret split across two pieces couldn't be recognized in either.
                        if raw_events and event.get("type") != "stream_event":
                            yield _RawEvent(event)
                        message = parse_message(event)
                        if message is not None:
                            yield message
                    tracker.finish_one()
            finally:
                tracker.close()

        overrides["receive_messages"] = receive_messages

    return type("Client", (base,), overrides)


async def _owned_messages(
    client_type: Any, options: Any, prompt: Any, tracker: _MessageTracker
) -> AsyncGenerator[Any]:
    """Keep SDK task-group ownership and disconnect in one explicitly joined task."""
    queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    accepted = asyncio.Event()

    async def receive() -> None:
        process = None
        exited = False
        try:
            async with client_type(options=options) as client:
                await client.query(prompt)
                try:
                    async for message in client.receive_response():
                        await queue.put(message)
                        await accepted.wait()
                        accepted.clear()
                finally:
                    tracker.close()
                process = getattr(getattr(client, "_transport", None), "_process", None)
                exited = await natural_exit(process, synchronous=False)
        finally:
            tracker.close()
        await queue.put(exit_observation(process, exited))
        await accepted.wait()

    owner = asyncio.create_task(receive())
    pending = None
    try:
        while True:
            pending = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait((pending, owner), return_when=asyncio.FIRST_COMPLETED)
            if pending not in done:
                await owner
                return
            message = pending.result()
            pending = None
            yield message
            accepted.set()
    finally:

        async def close() -> None:
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            if not owner.done():
                owner.cancel()
            with suppress(asyncio.CancelledError):
                await owner

        await join_cleanup(close())


def _quota_codes(info: Any) -> dict[str, Any]:
    """The used-up window from Claude Code's latest ``rate_limit_event``, if any."""

    if info is None:
        return {}
    # Past its window a login may go on at extra cost; then the quota didn't end the run.
    if info.status != "rejected" or info.overage_status in {"allowed", "allowed_warning"}:
        return {}
    return used_up_quota([(info.rate_limit_type or "unknown", info.resets_at)])


def _usage(value: dict[str, Any]) -> dict[str, int]:
    aliases = {
        "input_tokens": "inputTokens",
        "output_tokens": "outputTokens",
        "cache_read_input_tokens": "cacheReadInputTokens",
        "cache_creation_input_tokens": "cacheCreationInputTokens",
    }
    result = {key: value.get(key, value.get(alias, 0)) for key, alias in aliases.items()}
    if any(type(item) is not int or item < 0 for item in result.values()):
        raise ExternalAgentError("Claude returned invalid token usage.")
    return result


# The Agent SDK's own names.
_SettingSource = Literal["user", "project", "local"]
_SETTING_SOURCES = get_args(_SettingSource)


class ClaudeAgentAdapter:
    """Run Claude Code as a Cayu session. See ``cayu guide external-agents``."""

    name = "claude-agent-sdk"
    provider_name = "anthropic"

    def __init__(
        self,
        *,
        model: str | None,
        launch: Callable[[ExternalAgentContext], AbstractAsyncContextManager[ExternalAgentLaunch]],
        effort: str | None = None,
        tools: tuple[str, ...] = ("Read", "Grep", "Glob"),
        mcp_servers: dict[str, Any] | None = None,
        fail_on_nonzero_exit: bool = False,
        raw_events: bool = False,
        setting_sources: tuple[_SettingSource, ...] = (),
    ) -> None:
        """``model=None`` runs the model Claude Code picks for its login and records it.

        ``setting_sources`` names the settings Claude Code reads as it does for a person:
        ``"project"`` (the folder's ``CLAUDE.md``, settings and hooks), ``"user"`` and
        ``"local"``. None by default.

        ``raw_events=True`` also records each event as Claude Code wrote it, except
        partial messages.
        """
        if isinstance(setting_sources, str) or any(
            name not in _SETTING_SOURCES for name in setting_sources
        ):
            raise ValueError(f"setting_sources takes a tuple of {', '.join(_SETTING_SOURCES)}.")
        self.setting_sources = setting_sources
        self.raw_events = raw_events
        self.fail_on_nonzero_exit = fail_on_nonzero_exit
        self.model = model
        self.launch = launch
        self.effort = effort
        self.tools = tools
        self.mcp_servers = mcp_servers or {}

    def kept_settings(self, output_schema: dict[str, Any] | None) -> dict[str, Any]:
        """What a kept run was started with: only the same settings may rejoin it."""

        return {
            "adapter": self.name,
            "model": self.model,
            "effort": self.effort,
            "tools": self.tools,
            "mcp_servers": self.mcp_servers,
            "fail_on_nonzero_exit": self.fail_on_nonzero_exit,
            "raw_events": self.raw_events,
            "setting_sources": self.setting_sources,
            "output_schema": output_schema,
        }

    async def stream(self, context: ExternalAgentContext) -> AsyncGenerator[ExternalAgentEvent]:
        try:
            sdk = import_module("claude_agent_sdk")
        except ImportError:
            raise ImportError("Install cayu[claude-agent-sdk] to use ClaudeAgentAdapter.") from None
        decisions: dict[str, tuple[str, dict[str, Any], bool]] = {}
        tracker = _MessageTracker()

        async def drain_observations() -> None:
            if not await tracker.wait_recorded(tracker.enqueued, context.execution_deadline):
                if tracker.closed:
                    raise ExternalAgentError("External observation stream has closed.")
                context.execution_deadline.require_admission("external budget check")
                raise ExecutionDeadlineExceeded(context.execution_deadline, "external budget check")

        async def authorize(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            if not await tracker.wait_recorded(tracker.enqueued, context.execution_deadline):
                raise asyncio.CancelledError
            withhold_on_deadline = tracker.tracked or context.ends_run is not None
            if withhold_on_deadline and context.execution_deadline.expired:
                raise asyncio.CancelledError
            previous = decisions.get(call_id)
            if previous is not None:
                if previous[:2] != (name, arguments):
                    return False
                return previous[2]
            try:
                allowed = await decide(name, arguments, call_id)
            except Exception as error:
                if (
                    tracker.closed
                    or (context.ends_run is not None and context.ends_run(error))
                    or (withhold_on_deadline and context.execution_deadline.expired)
                ):
                    # The SDK would send the error as the answer, and the CLI goes on with one.
                    raise asyncio.CancelledError from None
                raise
            if tracker.closed or (withhold_on_deadline and context.execution_deadline.expired):
                raise asyncio.CancelledError
            decisions[call_id] = name, dict(arguments), allowed
            return allowed

        async def decide(name: str, arguments: dict[str, Any], call_id: str) -> bool:
            if name == "StructuredOutput" and context.output_schema is not None:
                # The SDK injects this result carrier independently of the
                # caller's executable tool allowlist. Its payload still crosses
                # the run's deadline, secret, budget and access boundaries.
                context.execution_deadline.require_admission("external structured output")
                allowed = not (
                    context.contains_secret is not None
                    and context.contains_secret(
                        {"name": name, "arguments": arguments, "id": call_id}
                    )
                )
                if allowed and context.check_budget is not None:
                    await context.check_budget()
                allowed = allowed and Draft202012Validator(context.output_schema).is_valid(
                    arguments
                )
            else:
                try:
                    allowed = await context.allow_tool(name, arguments, call_id)
                finally:
                    if kept is not None and kept.keeps_on_stop and kept.process_ends():
                        # The next process asks again. What the callback made of the
                        # cancellation isn't an answer.
                        raise asyncio.CancelledError
            return allowed

        async def pre_tool(data, tool_use_id, hook_context):
            del hook_context
            allowed = await authorize(
                data["tool_name"], data["tool_input"], tool_use_id or "missing"
            )
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "allow" if allowed else "deny",
                }
            }

        async def permission(name, arguments, permission_context):
            call_id = getattr(permission_context, "tool_use_id", None)
            allowed = call_id is not None and await authorize(name, arguments, call_id)
            return (
                sdk.PermissionResultAllow(updated_input=arguments)
                if allowed
                else sdk.PermissionResultDeny(message="Cayu tool authorization denied.")
            )

        async def prompt():
            yield {"type": "user", "message": {"role": "user", "content": context.prompt}}

        totals: dict[str, dict[str, int]] = {}
        messages: dict[str, dict[str, int]] = {}
        streams: dict[str | None, tuple[str, str, dict[str, Any]]] = {}
        final_usage: set[str | None] = set()
        kept = context.kept
        # Only a run's first controller asks the launcher for a CLI; a later one joins it.
        joining = kept is not None and (kept.joins is not None or kept.joins_sandbox is not None)
        async with kept.rejoin() if joining else self.launch(context) as launch:
            # The latest quota state the CLI reported, for the reset time if it ends the run.
            rate_limit: Any = None
            answered = ended = False
            try:
                launch.protect_secrets(context.protect_secret)
                executable = launch.executable
                mcp_servers = {**self.mcp_servers, **launch.mcp_servers}
                if launch.keep is not None:
                    if any(server.get("type") == "sdk" for server in mcp_servers.values()):
                        # A call this process died in would have an unknown outcome.
                        raise ExternalAgentError(
                            "keep_in doesn't support an MCP server in this process."
                        )
                    settings = self.kept_settings(context.output_schema)
                    started = launch.keep.begin(context, settings)
                    executable = str(await started) if inspect.isawaitable(started) else started
                options = sdk.ClaudeAgentOptions(
                    model=self.model,
                    cwd=launch.cwd,
                    cli_path=executable,
                    system_prompt={"type": "preset", "preset": "claude_code"},
                    tools=list(self.tools),
                    permission_mode="default",
                    allowed_tools=[],
                    can_use_tool=permission,
                    # Without a timeout Claude Code gives up on the hook after ten minutes and
                    # refuses the call, although a person may still be deciding.
                    hooks={
                        "PreToolUse": [
                            sdk.HookMatcher(
                                hooks=[pre_tool],
                                timeout=context.execution_deadline.remaining_seconds(),
                            )
                        ]
                    },
                    setting_sources=list(self.setting_sources),
                    include_partial_messages=True,
                    # Guest diagnostics bypass recorder policy and can contain
                    # scoped capabilities or private tool data. Never publish them.
                    stderr=lambda _line: None,
                    strict_mcp_config=True,
                    mcp_servers=mcp_servers,
                    env=scrub_external_environment(launch.environment),
                    effort=self.effort,
                    output_format=None
                    if context.output_schema is None
                    else {"type": "json_schema", "schema": context.output_schema},
                    extra_args={"no-session-persistence": None},
                )
                client_type = _tracked_client(sdk, tracker, raw_events=self.raw_events)
                model_reported = self.model is not None
                sequence = 0
                raw_sequence = 0
                context._drain_observations.append(drain_observations)
                async with aclosing(
                    _owned_messages(client_type, options, prompt(), tracker)
                ) as stream:
                    async for message in stream:
                        if isinstance(message, _RawEvent):
                            raw_sequence += 1
                            yield ExternalAgentEvent(
                                "raw", {"event": message.event}, f"raw:{raw_sequence}"
                            )
                            continue
                        sequence += 1
                        if not model_reported and isinstance(message, sdk.SystemMessage):
                            chosen = message.data.get("model")
                            if message.subtype == "init" and isinstance(chosen, str) and chosen:
                                model_reported = True
                                yield ExternalAgentEvent(
                                    "model", {"model": chosen}, "init:model", chosen
                                )
                        elif isinstance(message, sdk.RateLimitEvent):
                            rate_limit = message.rate_limit_info
                        elif isinstance(message, ExternalAgentEvent):
                            yield message
                            require_successful_exit(message, enabled=self.fail_on_nonzero_exit)
                        elif isinstance(message, sdk.AssistantMessage):
                            for index, block in enumerate(message.content):
                                event_id = f"{message.uuid or sequence}:block:{index}"
                                if isinstance(block, sdk.TextBlock):
                                    yield ExternalAgentEvent("text", {"text": block.text}, event_id)
                                elif isinstance(block, sdk.ToolUseBlock):
                                    yield ExternalAgentEvent(
                                        "tool_call",
                                        {
                                            "name": block.name,
                                            "arguments": block.input,
                                            "call_id": block.id,
                                        },
                                        event_id,
                                    )
                        elif isinstance(message, sdk.StreamEvent):
                            event = message.event
                            key = message.parent_tool_use_id
                            kind = event.get("type")
                            if kind == "message_start":
                                raw = event["message"]
                                final_usage.discard(key)
                                streams[key] = (
                                    raw["id"],
                                    raw["model"],
                                    dict(raw.get("usage") or {}),
                                )
                            elif kind == "message_delta" and key in streams:
                                streams[key][2].update(event.get("usage") or {})
                                if "output_tokens" in (event.get("usage") or {}):
                                    final_usage.add(key)
                            elif kind == "message_stop" and key in streams:
                                identity, model, raw = streams.pop(key)
                                if key not in final_usage:
                                    yield ExternalAgentEvent(
                                        "usage", {}, f"{identity}:unknown", model
                                    )
                                    continue
                                final_usage.discard(key)
                                current = _usage(raw)
                                previous = messages.get(identity)
                                if previous is not None:
                                    if previous != current:
                                        raise ExternalAgentError(
                                            "Claude final message usage conflicts."
                                        )
                                    continue
                                messages[identity] = current
                                total = totals.setdefault(model, dict.fromkeys(_COUNTERS, 0))
                                for counter in _COUNTERS:
                                    total[counter] += current[counter]
                                yield ExternalAgentEvent(
                                    "usage", current, f"{identity}:usage", model
                                )
                        elif isinstance(message, sdk.UserMessage):
                            if isinstance(message.content, list):
                                for index, block in enumerate(message.content):
                                    if isinstance(block, sdk.ToolResultBlock):
                                        yield ExternalAgentEvent(
                                            "tool_result",
                                            {
                                                "call_id": block.tool_use_id,
                                                "content": block.content,
                                                "is_error": block.is_error,
                                            },
                                            f"result:{sequence}:{index}",
                                        )
                        elif isinstance(message, sdk.ResultMessage):
                            answered = True
                            # SDK total keys may alias API message model IDs.
                            # Reconcile aggregate counters first so a model alias
                            # cannot charge the same completed calls twice.
                            if message.model_usage:
                                final = {
                                    model: _usage(raw) for model, raw in message.model_usage.items()
                                }
                                current = {
                                    key: sum(value[key] for value in final.values())
                                    for key in _COUNTERS
                                }
                                previous = {
                                    key: sum(value[key] for value in totals.values())
                                    for key in _COUNTERS
                                }
                                if any(current[key] < previous[key] for key in _COUNTERS):
                                    raise ExternalAgentError(
                                        "Claude final usage conflicts with step usage."
                                    )
                                residual = {key: current[key] - previous[key] for key in _COUNTERS}
                                if any(residual.values()):
                                    if len(final) == 1:
                                        model = next(iter(final))
                                        yield ExternalAgentEvent(
                                            "usage",
                                            residual,
                                            "final:usage",
                                            model,
                                            # The rest of calls already recorded, under
                                            # whatever name the total gives the model.
                                            counts_as_request=not totals,
                                        )
                                    elif set(totals).issubset(final):
                                        for model, value in final.items():
                                            seen = totals.get(model, dict.fromkeys(_COUNTERS, 0))
                                            delta = {
                                                key: value[key] - seen[key] for key in _COUNTERS
                                            }
                                            if any(amount < 0 for amount in delta.values()):
                                                raise ExternalAgentError(
                                                    "Claude model usage counters conflict."
                                                )
                                            if any(delta.values()):
                                                yield ExternalAgentEvent(
                                                    "usage",
                                                    delta,
                                                    f"final:{model}",
                                                    model,
                                                    # Every streamed name is in the total, so
                                                    # another one made calls of its own.
                                                    counts_as_request=model not in totals,
                                                )
                                    elif not message.is_error:
                                        # Partial multi-model receipts with aliases
                                        # cannot be priced without guessing which
                                        # model incurred the missing calls.
                                        yield ExternalAgentEvent(
                                            "usage", {}, "final:ambiguous-model-usage", self.model
                                        )
                            elif not messages and message.usage:
                                yield ExternalAgentEvent(
                                    "usage", _usage(message.usage), "final:usage", self.model
                                )
                            elif not messages and not message.is_error:
                                # A failed run settles its unknown usage with its
                                # failure codes, which a budget stop here would hide.
                                yield ExternalAgentEvent(
                                    "usage", {}, "final:missing-usage", self.model
                                )
                            if message.total_cost_usd is not None:
                                cost = Decimal(str(message.total_cost_usd))
                                if not cost.is_finite() or not 0 <= cost < Decimal("100000000"):
                                    raise ExternalAgentError(
                                        "Claude returned invalid reported cost."
                                    )
                                yield ExternalAgentEvent(
                                    "usage",
                                    {
                                        "input_tokens": 0,
                                        "output_tokens": 0,
                                        "cost": f"{cost:.9f}",
                                        "cost_currency": "USD",
                                        "cost_status": "reported",
                                    },
                                    "final:reported-cost",
                                    self.model,
                                    counts_as_request=False,
                                )
                            if message.is_error:
                                raise ExternalAgentError(
                                    "Claude harness returned an error result.",
                                    codes=failure_codes(
                                        context,
                                        {
                                            "subtype": message.subtype,
                                            "terminal_reason": message.terminal_reason,
                                            "api_error_status": message.api_error_status,
                                            **_quota_codes(rate_limit),
                                        },
                                    ),
                                )
                            if (
                                context.output_schema is not None
                                and message.structured_output is None
                            ):
                                raise ExternalAgentError("Claude returned no structured output.")
                            yield ExternalAgentEvent(
                                "result",
                                {
                                    "output": message.structured_output
                                    if context.output_schema is not None
                                    else message.result
                                },
                                "final:result",
                            )
                with suppress(ValueError):
                    context._drain_observations.remove(drain_observations)
                ended = True
                if not answered:
                    raise ExternalAgentError("Claude exited without a result.")
            except Exception as failure:
                quota = {}
                if not answered and (ended or isinstance(failure, sdk.ProcessError)):
                    # Claude Code died before its result, so it never said why.
                    quota = failure_codes(context, _quota_codes(rate_limit))
                error = cli_ended_error(failure, launch, quota)
                if error is failure:
                    raise
                raise error from None
            finally:
                with suppress(ValueError):
                    context._drain_observations.remove(drain_observations)
                await close_external_guest(launch.close)
