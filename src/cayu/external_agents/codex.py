"""Run Codex through an owned launcher.

See ``cayu guide external-agents`` for setup and examples.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, suppress
from functools import partial
from importlib import import_module
from typing import Any

from cayu._task_wait import await_shielded_task_outcome
from cayu.external_agents._authority import note_closing_loop
from cayu.external_agents._cleanup import ExternalCleanupIncomplete, close_external_guest
from cayu.external_agents._codex_transport import BoundedCodexTransport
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
from cayu.external_agents.environment import (
    CODEX_PROXY_PROVIDER,
    codex_proxy_overrides,
    join_cleanup,
    scrub_external_environment,
)


async def _run_teardown_thread(func: Callable[[], None]) -> bool:
    """Run one blocking teardown call in a thread and wait for it even if the loop closes.

    Returns whether this task received a cancellation while waiting for the thread.
    """

    def run() -> BaseException | None:
        try:
            func()
            return None
        except BaseException as error:
            return error

    future = asyncio.get_running_loop().run_in_executor(None, run)
    outcome = await await_shielded_task_outcome(future)
    if outcome.cancellation is not None:
        note_closing_loop()
    failure = outcome.result if outcome.result is not None else outcome.error
    if failure is not None:
        raise failure
    return outcome.cancellation is not None


def _turn_codes(turn: dict[str, Any]) -> dict[str, Any]:
    """The turn's status, and Codex's error code with the HTTP status when it has one."""

    info = (turn.get("error") or {}).get("codexErrorInfo")
    status_code = None
    if isinstance(info, dict) and len(info) == 1:
        # `{"httpConnectionFailed": {"httpStatusCode": 502}}`
        [(info, details)] = info.items()
        if isinstance(details, dict):
            status_code = details.get("httpStatusCode")
    return {"status": turn["status"], "error_info": info, "http_status_code": status_code}


class CodexAgentAdapter:
    """Run Codex as a Cayu session. See ``cayu guide external-agents``."""

    name = "codex"
    provider_name = "openai"

    def __init__(
        self,
        *,
        model: str | None,
        launch: Callable[[ExternalAgentContext], AbstractAsyncContextManager[ExternalAgentLaunch]],
        base_url: str | None = None,
        effort: str | None = None,
        sandbox: str = "read-only",
        config_overrides: tuple[str, ...] = (),
        fail_on_nonzero_exit: bool = False,
        raw_events: bool = False,
        project_docs: bool = False,
        web_search: bool = False,
    ) -> None:
        """``base_url`` routes model calls through a Cayu gateway capability.

        Without it Codex uses its own provider configuration and credentials,
        for example an existing login with ``local_agent_launch``.

        ``model=None`` runs the model Codex picks for its login and records it.
        ``raw_events=True`` also records each app-server message as Codex wrote it,
        except deltas.

        ``project_docs=True`` lets Codex read the folder's ``AGENTS.md``, and
        ``web_search=True`` lets it search the live web. Both are off by default. The
        search runs at the model provider, and a Cayu gateway forwards no request that
        offers it, so ``web_search=True`` can't be used with ``base_url``, or with a launch
        that passes ``codex_proxy_overrides``.
        """
        self.web_search = web_search
        if base_url is not None:
            self._refuse_search_through_proxy(codex_proxy_overrides(base_url))
        self.raw_events = raw_events
        self.fail_on_nonzero_exit = fail_on_nonzero_exit
        self.model = model
        self.launch = launch
        self.effort = effort
        self.sandbox = sandbox
        self.overrides = (
            *(() if base_url is None else codex_proxy_overrides(base_url)),
            *(() if project_docs else ("project_doc_max_bytes=0",)),
            f'web_search="{"live" if web_search else "disabled"}"',
            *config_overrides,
        )

    def _refuse_search_through_proxy(self, overrides: tuple[str, ...]) -> None:
        if self.web_search and CODEX_PROXY_PROVIDER in overrides:
            raise ValueError(
                "web_search=True can't be used through the Cayu gateway, which refuses "
                "requests that offer the provider's own web search."
            )

    async def stream(self, context: ExternalAgentContext) -> AsyncGenerator[ExternalAgentEvent]:
        try:
            sdk = import_module("openai_codex.client")
        except ImportError:
            raise ImportError("Install cayu[codex] to use CodexAgentAdapter.") from None
        loop = asyncio.get_running_loop()
        closing = threading.Event()
        futures: set[Any] = set()
        futures_lock = threading.Lock()
        approval_tasks: set[asyncio.Task] = set()

        async def allow(name, arguments, call_id):
            if closing.is_set():
                return False
            task = asyncio.current_task()
            assert task is not None
            approval_tasks.add(task)
            try:
                return await context.allow_tool(name, arguments, call_id)
            finally:
                approval_tasks.discard(task)

        def approval(method, parameters):
            params = parameters or {}
            names = {
                "item/commandExecution/requestApproval": "codex_command",
                "item/fileChange/requestApproval": "codex_file_change",
            }
            if closing.is_set() or method not in names:
                return {"decision": "decline"}
            call_id = str(params.get("itemId") or params.get("callId") or "missing")
            future = asyncio.run_coroutine_threadsafe(allow(names[method], params, call_id), loop)
            with futures_lock:
                futures.add(future)
                if closing.is_set():
                    future.cancel()
            try:
                allowed = future.result(timeout=context.execution_deadline.remaining_seconds())
            except BaseException:
                future.cancel()
                allowed = False
                if client is not None and context.execution_deadline.expired:
                    client.withhold_answers()
            finally:
                with futures_lock:
                    futures.discard(future)
            return {"decision": "accept" if allowed else "decline"}

        async with self.launch(context) as launch:
            if launch.keep is not None:
                raise ExternalAgentError(
                    "A Codex run can't be kept and rejoined yet, only a Claude Code run. "
                    "Use the launcher without keep_in: Codex then ends with this process."
                )
            client = None
            process = None
            exited = turn_ended = False
            raw_frames: deque[dict[str, Any]] = deque()
            raw_sequence = 0

            def raw_observations() -> Iterator[ExternalAgentEvent]:
                nonlocal raw_sequence
                while raw_frames:
                    raw_sequence += 1
                    yield ExternalAgentEvent(
                        "raw", {"event": raw_frames.popleft()}, f"raw:{raw_sequence}"
                    )
                if client is not None:
                    client.took()

            pending: asyncio.Future[Any] | None = None
            # Of its own: a call waits for frames that are read on only once the ones before
            # were stored, and a store may need the loop's default executor for that.
            sdk_thread = ThreadPoolExecutor(1, thread_name_prefix="cayu-codex")
            raw_ready = asyncio.Event()
            try:
                launch.protect_secrets(context.protect_secret)
                self._refuse_search_through_proxy(launch.codex_config_overrides)

                class Client(BoundedCodexTransport, sdk.CodexClient):
                    pass

                client = Client(
                    sdk.CodexConfig(
                        codex_bin=launch.executable,
                        config_overrides=(*self.overrides, *launch.codex_config_overrides),
                        cwd=launch.cwd,
                        env=scrub_external_environment(launch.environment),
                    ),
                    approval_handler=approval,
                )
                if self.raw_events:
                    client.raw_frames = raw_frames

                    def wake() -> None:
                        loop.call_soon_threadsafe(raw_ready.set)

                    client.on_raw_frame = wake

                # start() only spawns the local stdio tunnel. Keep it on the owning
                # thread so cancellation cannot race a later process creation.
                def call(function, *args) -> asyncio.Future[Any]:
                    nonlocal pending
                    pending = asyncio.ensure_future(
                        loop.run_in_executor(sdk_thread, partial(function, *args))
                    )
                    return pending

                async def raw_before(answer: asyncio.Future[Any]) -> bool:
                    """Wait for raw frames (true) or, once none is left, for the answer.

                    Codex is read no further until they are taken, the answer included.
                    """
                    if not self.raw_events:
                        await asyncio.shield(answer)
                    while not raw_frames:
                        if answer.done():
                            return False
                        raw_ready.clear()
                        if raw_frames:
                            break
                        ready = asyncio.create_task(raw_ready.wait())
                        try:
                            await asyncio.wait((answer, ready), return_when=asyncio.FIRST_COMPLETED)
                        finally:
                            ready.cancel()
                    return True

                client.start()
                answer = call(client.initialize)
                while await raw_before(answer):
                    for raw in raw_observations():
                        yield raw
                answer.result()
                answer = call(
                    client.thread_start,
                    {
                        **({} if self.model is None else {"model": self.model}),
                        "cwd": launch.cwd,
                        "ephemeral": True,
                        "approvalPolicy": "untrusted",
                        "sandbox": "danger-full-access"
                        if self.sandbox == "external"
                        else self.sandbox,
                    },
                )
                while await raw_before(answer):
                    for raw in raw_observations():
                        yield raw
                thread = answer.result()
                model = self.model
                if model is None:
                    model = thread.model
                    yield ExternalAgentEvent("model", {"model": model}, "thread:model", model)
                parameters: dict[str, Any] = {}
                if self.sandbox == "external":
                    # The launcher owns filesystem and network containment.
                    # Do not nest an unavailable bwrap sandbox inside it.
                    parameters["sandboxPolicy"] = {
                        "type": "externalSandbox",
                        "networkAccess": "enabled",
                    }
                if self.effort is not None:
                    parameters["effort"] = self.effort
                if context.output_schema is not None:
                    parameters["outputSchema"] = context.output_schema
                answer = call(client.turn_start, thread.thread.id, context.prompt, parameters)
                while await raw_before(answer):
                    for raw in raw_observations():
                        yield raw
                turn = answer.result()
                counters: dict[str, int] = {}
                final_text: str | None = None
                fallback_text: str | None = None
                sequence = 0
                while True:
                    answer = call(client.next_turn_notification, turn.turn.id)
                    while await raw_before(answer):
                        for raw in raw_observations():
                            yield raw
                    notification = answer.result()
                    if not hasattr(notification.payload, "model_dump"):
                        # A notification newer than the SDK; only its raw frame is known.
                        continue
                    payload = notification.payload.model_dump(mode="json", by_alias=True)
                    method = notification.method
                    sequence += 1
                    if method == "thread/tokenUsage/updated":
                        total = payload["tokenUsage"]["total"]
                        current = {
                            "input_tokens": total["inputTokens"],
                            "output_tokens": total["outputTokens"],
                            "cached_input_tokens": total.get("cachedInputTokens", 0),
                            "cache_write_input_tokens": total.get("cacheWriteInputTokens") or 0,
                            "reasoning_output_tokens": total.get("reasoningOutputTokens", 0),
                        }
                        if any(
                            type(value) is not int or value < counters.get(key, 0)
                            for key, value in current.items()
                        ):
                            raise ExternalAgentError(
                                "Codex token counters regressed or were invalid."
                            )
                        delta = {
                            key: value - counters.get(key, 0) for key, value in current.items()
                        }
                        counters = current
                        yield ExternalAgentEvent(
                            "usage",
                            {
                                "input_tokens": delta["input_tokens"],
                                "output_tokens": delta["output_tokens"],
                                "input_tokens_details": {
                                    "cached_tokens": delta["cached_input_tokens"],
                                    "cache_write_tokens": delta["cache_write_input_tokens"],
                                },
                                "output_tokens_details": {
                                    "reasoning_tokens": delta["reasoning_output_tokens"]
                                },
                            },
                            f"usage:{sequence}",
                            model,
                        )
                    elif method == "item/agentMessage/delta":
                        yield ExternalAgentEvent(
                            "text", {"text": payload["delta"]}, f"text:{sequence}"
                        )
                    elif method in {"item/started", "item/completed"}:
                        item = payload["item"]
                        if method == "item/completed" and item.get("type") == "agentMessage":
                            if item.get("phase") == "final_answer":
                                final_text = item["text"]
                            elif item.get("phase") is None:
                                fallback_text = item["text"]
                        if item.get("type") in {
                            "commandExecution",
                            "fileChange",
                            "mcpToolCall",
                            "dynamicToolCall",
                        }:
                            yield ExternalAgentEvent(
                                "tool_call" if method == "item/started" else "tool_result",
                                item,
                                f"item:{sequence}",
                            )
                    elif method == "turn/completed":
                        turn_ended = True
                        client.release()
                        if payload["turn"]["status"] != "completed":
                            codes = _turn_codes(payload["turn"])
                            if codes["error_info"] == "usageLimitExceeded":
                                codes |= used_up_quota(client.used_up_windows())
                            raise ExternalAgentError(
                                "Codex turn did not complete.",
                                codes=failure_codes(context, codes),
                            )
                        if not counters:
                            yield ExternalAgentEvent("usage", {}, "final:missing-usage", model)
                        output = final_text if final_text is not None else fallback_text
                        if output is None:
                            raise ExternalAgentError("Codex returned no final response.")
                        if context.output_schema is not None:
                            try:
                                output = json.loads(output)
                            except ValueError:
                                raise ExternalAgentError(
                                    "Codex returned invalid structured output."
                                ) from None
                        yield ExternalAgentEvent("result", {"output": output}, "final:result")
                        process = client._proc
                        exited = await natural_exit(process, synchronous=True)
                        break
            except Exception as failure:
                # What Codex said before the failure explains it.
                for raw in raw_observations():
                    yield raw
                quota = {}
                if client is not None and client.guest_ended and not turn_ended:
                    # Codex died without ending its turn, so it never said why.
                    quota = failure_codes(context, used_up_quota(client.used_up_windows()))
                error = cli_ended_error(failure, launch, quota)
                if error is failure:
                    raise
                raise error from None
            finally:

                async def close() -> None:
                    if client is not None:
                        client.withhold_answers()
                    closing.set()
                    if client is not None:
                        # Nobody takes frames now, and a launcher may close only once what
                        # the CLI wrote was read.
                        client.release()
                    with futures_lock:
                        for future in tuple(futures):
                            future.cancel()
                    try:
                        # Cancelling the SDK future also cancels its approval task,
                        # even if the SDK thread registers it after closing starts.
                        # A second cancellation can interrupt the callback's cleanup.
                        await asyncio.gather(*approval_tasks, return_exceptions=True)
                    finally:
                        cleanup_failure: ExternalCleanupIncomplete | None = None
                        try:
                            # Removing the guest releases blocked stdin writers before
                            # the SDK closes that same buffered pipe and joins them.
                            await close_external_guest(launch.close)
                        except ExternalCleanupIncomplete as exc:
                            cleanup_failure = exc
                            raise
                        finally:
                            try:
                                if client is not None:
                                    try:
                                        if (
                                            await _run_teardown_thread(client.stop_transport)
                                            and cleanup_failure is not None
                                        ):
                                            cleanup_failure.interrupted = True
                                    finally:
                                        try:
                                            with suppress(BrokenPipeError):
                                                if (
                                                    await _run_teardown_thread(client.close)
                                                    and cleanup_failure is not None
                                                ):
                                                    cleanup_failure.interrupted = True
                                        finally:
                                            if pending is not None:
                                                await asyncio.gather(
                                                    pending, return_exceptions=True
                                                )
                            finally:
                                sdk_thread.shutdown(wait=False)

                await join_cleanup(close())
            for raw in raw_observations():
                yield raw
            observation = exit_observation(process, exited)
            yield observation
            try:
                require_successful_exit(observation, enabled=self.fail_on_nonzero_exit)
            except ExternalAgentError as failure:
                raise cli_ended_error(failure, launch, {}) from None
