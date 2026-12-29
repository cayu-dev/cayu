"""Vendor harness runs, separate from Cayu's model-step provider interface."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol

from cayu.deadlines import ExecutionDeadline
from cayu.tasks.handler_cancellation import _captured_task_cancellation

if TYPE_CHECKING:
    from cayu.external_agents._kept import Keep, KeptRun
    from cayu.external_agents._sandbox_kept import SandboxKeepBase


@dataclass(frozen=True)
class ExternalAgentEvent:
    """One SDK observation. Usage is incremental, never a cumulative total.

    ``model`` names the model a CLI chose itself (``{"model": name}``). ``raw`` carries
    one of the CLI's own events, unchanged, as ``{"event": event}``. ``counts_as_request``
    is false for usage that is no model request of its own, such as a run's cost total
    beside the usage of each call.
    """

    kind: Literal[
        "text", "tool_call", "tool_result", "usage", "result", "process_exit", "model", "raw"
    ]
    payload: dict[str, Any]
    id: str
    model: str | None = None
    usage_dialect: Literal["anthropic", "openai"] | None = None
    counts_as_request: bool = True

    def __post_init__(self) -> None:
        if self.kind not in {
            "text",
            "tool_call",
            "tool_result",
            "usage",
            "result",
            "process_exit",
            "model",
            "raw",
        }:
            raise ValueError("Unknown external observation kind.")
        if not isinstance(self.id, str) or not self.id or len(self.id) > 4096:
            raise ValueError("External observation requires a bounded identity.")
        if not isinstance(self.payload, dict):
            raise ValueError("External observation payload must be an object.")
        if self.usage_dialect is not None and (
            self.kind != "usage" or self.usage_dialect not in {"anthropic", "openai"}
        ):
            raise ValueError("Usage dialect requires a supported usage observation.")


@dataclass(frozen=True)
class ExternalAgentContext:
    session_id: str
    prompt: str
    execution_deadline: ExecutionDeadline
    output_schema: dict[str, Any] | None = None
    authorize: Callable[[str, dict[str, Any], str], Awaitable[bool]] | None = None
    check_budget: Callable[[], Awaitable[None]] | None = None
    protect_secret: Callable[[str], None] | None = None
    contains_secret: Callable[[Any], bool] | None = None
    record_model_usage: Callable[[ExternalAgentEvent], Awaitable[None]] | None = None
    claim_model_usage: Callable[[], None] | None = None
    model_request_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    pending_model_usage: dict[str, ExternalAgentEvent] = field(default_factory=dict, repr=False)
    # The task handler this run belongs to, for requests a gateway serves elsewhere.
    _inside_task_handler: Callable[[], AbstractContextManager[None]] = field(
        default_factory=_captured_task_cancellation, init=False, repr=False
    )
    # Drains buffered CLI observations before checking budget outside the adapter's loop.
    _drain_observations: list[Callable[[], Awaitable[None]]] = field(
        default_factory=list, init=False, repr=False
    )
    # Whether what ``check_budget`` raised ends the run by itself.
    ends_run: Callable[[Exception], bool] | None = field(default=None, repr=False)
    # For a launcher with ``keep_in``; None when the run can't be kept.
    kept: KeptRun | None = field(default=None, repr=False)

    async def allow_tool(self, name: str, arguments: dict[str, Any], call_id: str) -> bool:
        self.execution_deadline.require_admission("external tool authorization")
        if self.authorize is None or (
            self.contains_secret is not None
            and self.contains_secret({"name": name, "arguments": arguments, "id": call_id})
        ):
            return False
        if self.check_budget is not None:
            await self.check_budget()
        return await self.authorize(name, arguments, call_id) is True


class ExternalAgentAdapter(Protocol):
    """A whole vendor loop. Closing the stream must join its process cleanup."""

    name: str
    provider_name: str
    # None runs the model the CLI picks; the adapter then yields a ``model`` observation.
    model: str | None

    def stream(self, context: ExternalAgentContext) -> AsyncGenerator[ExternalAgentEvent]: ...


@dataclass(frozen=True)
class ExternalAgentResult:
    session_id: str
    task_id: str
    output: Any


@dataclass(frozen=True)
class ExternalAgentLaunch:
    """Prepared sandbox stdio launcher and its complete cleanup authority.

    The launcher executes the *whole CLI* inside a separately owned sandbox.
    ``close`` must stop and join all guest descendants, not just its stdio client.
    Model keys belong to the service proxy; ``environment`` contains only guest
    configuration and narrowly scoped proxy/MCP capabilities.
    """

    executable: str
    cwd: str
    close: Callable[[], Awaitable[None]]
    environment: Mapping[str, str] = field(default_factory=dict)
    secret_values: tuple[str, ...] = ()
    mcp_servers: Mapping[str, Any] = field(default_factory=dict)
    codex_config_overrides: tuple[str, ...] = ()
    # Install before the SDK starts the CLI so launchers can register credentials
    # created by individual processes before forwarding their output.
    bind_secret_protector: Callable[[Callable[[str], None]], None] | None = None
    # Why the sandbox's host stopped a guest process, if it did
    # (``RunnerInteractiveProcess.interrupted``). None: the launcher can't tell.
    interrupted: Callable[[], str | None] | None = None
    # Set by a launcher with ``keep_in`` or ``keep=True``: its ``begin`` returns the
    # program to start in place of ``executable``.
    keep: Keep | SandboxKeepBase | None = None

    def protect_secrets(self, protector: Callable[[str], None] | None) -> None:
        if protector is not None:
            for secret in self.secret_values:
                protector(secret)
            if self.bind_secret_protector is not None:
                self.bind_secret_protector(protector)


class ExternalAgentError(RuntimeError):
    """Content-free external harness failure; raw SDK exceptions stay private.

    ``codes`` holds the CLI's own codes for why a run failed, such as Claude Code's
    result ``subtype`` or Codex's turn ``status``. They are names and numbers, never
    the CLI's error text, and are empty when the CLI gave none.
    """

    def __init__(self, *args: object, codes: Mapping[str, str | int] | None = None) -> None:
        super().__init__(*args)
        self.codes: dict[str, str | int] = dict(codes or {})

    @property
    def retry_at(self) -> datetime | None:
        """When the login's used-up quota window resets, if that is why the run ended.

        It is the CLI's own report (``quota_resets_at``, in Unix seconds): schedule
        the next attempt for then, for example as a task's ``available_at``.
        """

        return _reset_time(self.codes.get("quota_resets_at"))


def failure_codes(context: ExternalAgentContext, reported: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the reported values that are codes: integers and identifier-shaped names.

    A guest writes them, so prose and anything holding a protected secret is dropped.
    """

    return {
        key: value
        for key, value in reported.items()
        if (type(value) is int or (type(value) is str and value.isidentifier()))
        and not (context.contains_secret is not None and context.contains_secret(value))
    }


def cli_ended_error(
    error: Exception, launch: ExternalAgentLaunch, quota: Mapping[str, Any]
) -> Exception:
    """``error`` with what is known of why the CLI ended, or ``error`` itself.

    A CLI that dies says nothing of its own. ``quota`` holds the codes of a quota window it
    had reported used up, and the launch knows whether the sandbox's host stopped it.
    """

    reason = None if launch.interrupted is None else launch.interrupted()
    if reason is None and not quota:
        return error
    if isinstance(error, ExternalAgentError):
        if type(error) is not ExternalAgentError:
            return error
        codes = {**error.codes, **quota}
        message = str(error)
    else:
        codes = dict(quota)
        message = f"External harness failed ({type(error).__name__})."
    if reason is not None:
        codes["interrupted"] = reason
        message = f"The sandbox's host stopped the CLI ({reason}); the run can be started again."
    return ExternalAgentError(message, codes=codes)


def _reset_time(value: Any) -> datetime | None:
    """A CLI's reset time, or None when it isn't one: the guest writes it."""

    if type(value) is not int or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def used_up_quota(windows: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """Codes for the used-up quota windows a CLI reported, each a name and a reset time.

    With several used up, the run can go on only once the last of them resets.
    """

    resets = [
        (resets_at, name) for name, resets_at in windows if _reset_time(resets_at) is not None
    ]
    if not resets:
        return {}
    resets_at, name = max(resets)
    return {"quota_window": name, "quota_resets_at": resets_at}


class ExternalAgentBudgetExceeded(ExternalAgentError):
    pass
