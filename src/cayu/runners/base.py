from __future__ import annotations

import asyncio
import posixpath
import secrets
import threading
import traceback
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    ClassVar,
    Literal,
    LiteralString,
    NoReturn,
    ParamSpec,
    Self,
    TypeVar,
    cast,
)
from weakref import WeakKeyDictionary

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from cayu._exception_groups import iter_exception_tree
from cayu._exception_state import exception_state, set_exception_state
from cayu._task_wait import (
    CapturedAwaitableOutcome,
    await_shielded_task_outcome,
    capture_awaitable_outcome,
    redeliver_task_cancellation,
    restore_task_cancellation_requests,
)
from cayu._validation import (
    DurableValueError,
    copy_json_value,
    extract_durable_value_error,
    require_durable_clean_nonblank,
    require_durable_nonblank,
    require_durable_text,
    require_nonblank,
)
from cayu._work_areas import WorkArea, areas_of_key
from cayu.runners._adapter_identity import trusted_runner_adapter_name
from cayu.runners._cleanup import (
    RunnerCleanupPolicy,
    RunnerCleanupProgress,
    RunnerCleanupResult,
    RunnerFailureProgress,
    attach_runner_cancellation_failure,
    runner_cancellation_failure,
)
from cayu.runners._diagnostics import (
    runner_failure_fields,
    safe_runner_failure_fields,
    trusted_runner_error_type_name,
    trusted_runner_exception_type_name,
)
from cayu.runners._exit_cleanup import (
    forget_unsettled_terminal_lifecycle,
    track_unsettled_terminal_lifecycle,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity

if TYPE_CHECKING:
    from cayu.environments.admission import (
        ExecutionAdmissionCandidate,
        ExecutionEnvironmentAuthority,
        ExecutionRequirements,
    )
    from cayu.events import Event
    from cayu.vaults.redaction import SecretRedactor

DEFAULT_EXEC_OUTPUT_LIMIT_BYTES = 1024 * 1024
RunnerSystemExecutionMode = Literal["shared", "separate"]
RunnerLifecycleState = Literal["reusable", "fenced", "poisoned", "closing", "closed"]
# Keep cancellation-opaque cleanup alive after its bounded observer returns.
# A late result never grants reuse to an instance already poisoned by timeout.
_PENDING_RUNNER_CLEANUPS: set[asyncio.Task[Any]] = set()


def _contains_runner_fatal_signal(error: BaseException) -> bool:
    return any(
        not isinstance(leaf, (Exception, asyncio.CancelledError, BaseExceptionGroup))
        for leaf in iter_exception_tree(error)
    )


@dataclass(frozen=True, slots=True)
class RunnerWorkloadAuthority:
    """Runner-owned identity for one provisioned image workload.

    Higher layers may compare this value with an exact workload they support,
    but runners never need to import those higher-layer tools to declare what
    is installed in their selected image.
    """

    name: str
    image: str
    command: tuple[str, ...]
    protocol_version: str
    worker_version: str
    component_versions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        fields = {
            "name": self.name,
            "image": self.image,
            "protocol_version": self.protocol_version,
            "worker_version": self.worker_version,
        }
        for field_name, value in fields.items():
            owned = require_durable_clean_nonblank(value, field_name)
            if len(owned.encode("utf-8")) > 512:
                raise ValueError(f"{field_name} must not exceed 512 bytes.")
            object.__setattr__(self, field_name, owned)
        if type(self.command) is not tuple or not self.command or len(self.command) > 32:
            raise ValueError("command must contain between 1 and 32 entries.")
        command = tuple(
            require_durable_clean_nonblank(entry, f"command[{index}]")
            for index, entry in enumerate(self.command)
        )
        if any(len(entry.encode("utf-8")) > 1024 for entry in command):
            raise ValueError("command entries must not exceed 1024 bytes.")
        if type(self.component_versions) is not tuple or len(self.component_versions) > 16:
            raise ValueError("component_versions must be a tuple with at most 16 entries.")
        components: list[tuple[str, str]] = []
        for index, entry in enumerate(self.component_versions):
            if type(entry) is not tuple or len(entry) != 2:
                raise ValueError(f"component_versions[{index}] must be a name/version pair.")
            component_name = require_durable_clean_nonblank(
                entry[0], f"component_versions[{index}].name"
            )
            component_version = require_durable_clean_nonblank(
                entry[1], f"component_versions[{index}].version"
            )
            if any(
                len(value.encode("utf-8")) > 128 for value in (component_name, component_version)
            ):
                raise ValueError("component names and versions must not exceed 128 bytes.")
            components.append((component_name, component_version))
        if len({name for name, _ in components}) != len(components):
            raise ValueError("component_versions must not contain duplicate names.")
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "component_versions", tuple(components))


class RunnerWorkspaceCapability(ABC):
    """Narrow provider capability used by a first-party native workspace.

    Capability objects deliberately do not own runner lifecycle. A managed
    runner can therefore expose native filesystem behavior without exposing
    the raw provider runner or a second ``close()`` authority.
    """

    @property
    @abstractmethod
    def resource_key(self) -> tuple[object, ...]:
        """Stable identity of the sandbox that backs this capability."""


class RunnerBinaryStreamCapability(ABC):
    """Nominal runner capability for bounded binary standard-I/O transfers.

    Binary streams are control-plane transport inputs and outputs. Implementations
    consume from and write to the caller-owned objects without closing them and
    must settle every delegated read, write, and child process before returning,
    including after cancellation or timeout. Paths are deliberately not accepted:
    remote adapters receive bytes through their transport, never host filenames.
    """

    @abstractmethod
    async def exec_stream(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: BinaryIO | None = None,
        stdout: BinaryIO | None = None,
        stdout_limit_bytes: int | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        """Execute with optional binary stdin/stdout streams.

        ``stdout_limit_bytes`` is a hard capture limit for the binary channel.
        Bytes beyond it are drained but not written and set ``stdout_truncated``.
        Text stderr remains redacted and bounded by ``output_limit_bytes``.
        """


class RunnerInteractiveProcess(ABC):
    """One live guest process whose stdio streams while it runs.

    The caller owns the handle and must ``close`` it. ``close`` is the cleanup
    authority: it stops the process and returns only after confirming that the
    process and every descendant it started have exited, including descendants
    that left its process group. When that cannot be confirmed it raises, and the
    caller may retry it. It is idempotent once it has succeeded.
    """

    @property
    def secret_values(self) -> tuple[str, ...]:
        """Values in the process environment that its output must never publish."""

        return ()

    @abstractmethod
    async def write(self, data: bytes) -> None:
        """Deliver ``data`` to stdin in order. Raises ``BrokenPipeError`` once stdin is closed."""

    @abstractmethod
    async def close_stdin(self) -> None:
        """Signal end of input."""

    @abstractmethod
    async def read(self) -> bytes:
        """Return the next stdout bytes as they arrive, or ``b""`` at end of output."""

    @abstractmethod
    async def wait(self) -> int:
        """Wait for the process to exit and return its exit code."""

    @property
    def interrupted(self) -> str | None:
        """Once ``wait`` returned: why the runner's host stopped the process, if it did.

        ``"broker_handover"`` says another broker took the sandbox over, which stops its
        processes and keeps the sandbox: the work can be started again there. ``None``
        for a process that ended by itself, or when the runner can't tell.
        """

        return None

    @abstractmethod
    async def close(self) -> None:
        """Stop the process and confirm its whole process tree has exited."""


class RunnerInteractiveProcessCapability(ABC):
    """Nominal runner capability for interactive processes with streaming stdio.

    Like other capabilities it does not own the runner's lifecycle. Opening a
    process applies the runner's execution fences and environment overlay, as
    ``exec`` does. Stderr is not exposed: guest diagnostics are not a governed
    publication channel.
    """

    @staticmethod
    def retain_failed_start(error: BaseException, process: RunnerInteractiveProcess) -> None:
        """Transfer an unconfirmed start's cleanup handle with its original error.

        The caller must recover it with ``failed_start_process`` and retry
        ``close`` before reporting quiescence. Cancellation identity is preserved.
        """
        if not set_exception_state(error, "_cayu_interactive_start_cleanup", process):
            raise RuntimeError("Interactive process cleanup ownership could not be retained.")

    @staticmethod
    def failed_start_process(error: BaseException) -> RunnerInteractiveProcess | None:
        """Return the cleanup handle retained by an unsuccessful interactive start."""
        process = exception_state(error, "_cayu_interactive_start_cleanup")
        return process if isinstance(process, RunnerInteractiveProcess) else None

    @property
    def secret_values(self) -> tuple[str, ...]:
        """Values the runner places in every process environment that must stay private."""

        return ()

    @property
    def environment_in_arguments(self) -> bool:
        """Whether ``env`` values become command arguments, which other processes can read."""

        return False

    @abstractmethod
    async def open_interactive_process(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | None = None,
    ) -> RunnerInteractiveProcess:
        """Start ``command`` and return its live handle.

        ``timeout_s`` bounds the process lifetime in the guest, so a caller that
        disappears without closing the handle cannot leave it running forever.
        If a failed start cannot confirm cleanup, call ``retain_failed_start``
        before re-raising the original error, including cancellation.
        """


class RunnerPortForward(ABC):
    """A listening address inside the guest whose connections reach a host service.

    Guest processes connect to ``guest_host``:``guest_port``; each connection is
    carried over the runner's own authenticated control channel to a matching
    connection the host opens to the forward's target. Bytes pass unchanged in
    both directions. The caller owns the handle and must ``close`` it.
    """

    @property
    @abstractmethod
    def guest_host(self) -> str:
        """Address guest processes connect to. It is not reachable from outside the guest."""

    @property
    @abstractmethod
    def guest_port(self) -> int:
        """TCP port guest processes connect to."""

    @property
    def guest_url(self) -> str:
        """Plain-HTTP origin of the forward as guest processes see it."""

        return f"http://{self.guest_host}:{self.guest_port}"

    @abstractmethod
    async def close(self) -> None:
        """Stop the guest listener and end every relayed connection.

        Returns only once the guest confirmed the listener is closed. When that
        cannot be confirmed it raises, and the caller may retry it. It is
        idempotent once it has succeeded.
        """


class RunnerPortForwardCapability(ABC):
    """Nominal runner capability that relays guest TCP connections to a host service.

    The guest needs no route to the host and the host needs no inbound route to
    the guest: connections travel over the channel the runner already uses for
    commands. Like other capabilities it does not own the runner's lifecycle.
    The relay does not inspect or terminate the bytes, so a plain-HTTP target
    keeps the hop inside the guest and that channel, and TLS stays end to end
    when the target speaks it.
    """

    @staticmethod
    def retain_failed_open(error: BaseException, forward: RunnerPortForward) -> None:
        """Retain retryable cleanup on the original failed-open error or cancellation."""
        if not set_exception_state(error, "_cayu_forward_open_cleanup", forward):
            raise RuntimeError("Port forward cleanup ownership could not be retained.")

    @staticmethod
    def failed_open_forward(error: BaseException) -> RunnerPortForward | None:
        """Recover a failed open's handle and retry close before reporting closure."""
        forward = exception_state(error, "_cayu_forward_open_cleanup")
        return forward if isinstance(forward, RunnerPortForward) else None

    @abstractmethod
    async def open_port_forward(
        self,
        *,
        host: str,
        port: int,
        timeout_s: int | None = None,
    ) -> RunnerPortForward:
        """Open a guest listener whose connections reach ``host``:``port`` on the host.

        ``timeout_s`` bounds the listener's lifetime in the guest, so a caller
        that disappears without closing it cannot leave it open forever.
        If opening fails without confirmed closure, implementations retain the
        handle on the original error with ``retain_failed_open``. Recover it
        with ``failed_open_forward`` and retry ``close``.
        """


class RemoteWorkspaceBranchCapability(RunnerWorkspaceCapability):
    """Explicit provider proof for the durable guest branch protocol.

    Merely being able to execute Python or reconnect to a runner is not this
    capability. An exact runner adapter opts in only after verifying that its
    allocation filesystem retains branch state across Cayu process loss and
    supports the guest-side cooperative publication guard.
    """

    protocol_version = "cayu-runner-workspace-branch-v1"

    @property
    @abstractmethod
    def allocation_fingerprint(self) -> str:
        """Privacy-safe stable identity for the retained remote allocation."""


RunnerWorkspaceCapabilityT = TypeVar(
    "RunnerWorkspaceCapabilityT",
    bound=RunnerWorkspaceCapability,
)

_COMMAND_VALIDATION_TITLES = frozenset({"CommandRequest", "ExecCommand"})
_COMMAND_VALIDATION_LOCATIONS = frozenset(
    {
        "argv",
        "canonical_cwd",
        "command",
        "cwd",
        "env",
        "kind",
        "shell",
        "stdin",
        "timeout_s",
    }
)
_SAFE_COMMAND_SHAPE_MESSAGES = frozenset(
    {
        "Process commands require non-empty argv.",
        "Process argv entries must be strings.",
        "Process argv must start with a program name.",
        "Process commands cannot define shell script.",
        "Shell commands require a non-empty script.",
        "Shell commands cannot define argv.",
    }
)


def _safe_command_validation_failure(
    exc: ValidationError,
    *,
    title: str,
) -> ValidationError:
    """Return a fresh command error that cannot retain rejected input."""

    details = [_safe_command_error_detail(error) for error in exc.errors(include_input=False)]
    if not details:
        details = [_generic_command_error_detail(())]
    return ValidationError.from_exception_data(
        title if title in _COMMAND_VALIDATION_TITLES else "Runner command",
        details,
        hide_input=True,
    )


def _safe_command_error_detail(error: Mapping[str, Any]) -> InitErrorDetails:
    location = _safe_command_error_location(error.get("loc"))
    error_type = error.get("type")
    context = error.get("ctx")
    if error.get("msg") == "Runner command is invalid.":
        return _generic_command_error_detail(location, error_type=error_type)
    if error_type == "value_error" and type(context) is dict:
        safe_failure = _safe_command_value_failure(context.get("error"))
        return InitErrorDetails(
            type="value_error",
            loc=location,
            input=None,
            ctx={"error": safe_failure},
        )
    if type(error_type) is str and context is None:
        return InitErrorDetails(
            type=error_type,
            loc=location,
            input=None,
        )
    return _generic_command_error_detail(location, error_type=error_type)


def _safe_command_value_failure(value: object) -> ValueError:
    durable_failure = (
        extract_durable_value_error(value) if isinstance(value, BaseException) else None
    )
    if durable_failure is not None:
        return DurableValueError(
            durable_failure.code,
            durable_failure.field_name,
            path=durable_failure.path,
        )
    if type(value) is ValueError and len(value.args) == 1:
        message = value.args[0]
        if type(message) is str and message in _SAFE_COMMAND_SHAPE_MESSAGES:
            return ValueError(message)
    return ValueError("Runner command is invalid.")


def _safe_command_error_location(value: object) -> tuple[str | int, ...]:
    if type(value) not in {list, tuple}:
        return ()
    location: list[str | int] = []
    for item in cast("list[object] | tuple[object, ...]", value):
        if type(item) is int and item >= 0:
            location.append(item)
            continue
        if type(item) is str and item in _COMMAND_VALIDATION_LOCATIONS:
            location.append(item)
            continue
        location.append("invalid_input")
        break
    return tuple(location)


def _generic_command_error_detail(
    location: tuple[str | int, ...],
    *,
    error_type: object = "value_error",
) -> InitErrorDetails:
    raw_code = (
        error_type
        if type(error_type) is str
        and 0 < len(error_type) <= 128
        and all(
            character.isascii() and (character.isalnum() or character == "_")
            for character in error_type
        )
        else "value_error"
    )
    code = cast("LiteralString", raw_code)
    return InitErrorDetails(
        type=PydanticCustomError(code, "Runner command is invalid."),
        loc=location,
        input=None,
    )


def _raise_clean_command_validation_failure(error: ValidationError) -> NoReturn:
    """Raise a sanitized validation failure without retaining an old traceback."""

    error.__traceback__ = None
    raise error from None


def _clear_preflight_traceback_frames(error: BaseException) -> None:
    """Drop inactive validation-frame locals without changing the failure."""

    traceback.clear_frames(error.__traceback__)


_PreflightP = ParamSpec("_PreflightP")
_PreflightResultT = TypeVar("_PreflightResultT")


def _clean_runner_preflight(
    operation: Callable[_PreflightP, _PreflightResultT],
) -> Callable[_PreflightP, _PreflightResultT]:
    """Publish preflight failures without retaining rejected request locals."""

    @wraps(operation)
    def clean_preflight(
        *args: _PreflightP.args,
        **kwargs: _PreflightP.kwargs,
    ) -> _PreflightResultT:
        try:
            return operation(*args, **kwargs)
        except BaseException as error:
            _clear_preflight_traceback_frames(error)
            published_error = error
            del args, kwargs, error
            published_error.__traceback__ = None
            raise published_error from None

    return clean_preflight


_CommandValidationResultT = TypeVar("_CommandValidationResultT")
_COMMAND_VALIDATION_MISSING = object()


def _capture_command_validation(
    operation: Callable[[], _CommandValidationResultT],
    *,
    title: str,
) -> tuple[_CommandValidationResultT | object, ValidationError | None]:
    """Run one Pydantic entrance and detach any rejected input from its error."""

    try:
        return operation(), None
    except ValidationError as exc:
        return (
            _COMMAND_VALIDATION_MISSING,
            _safe_command_validation_failure(exc, title=title),
        )


class _CommandValidationModel(BaseModel):
    """Pydantic command model that never exposes rejected input."""

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        extra: Any = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        validate = [super().model_validate]
        result, validation_failure = _capture_command_validation(
            lambda: validate[0](
                obj,
                strict=strict,
                extra=extra,
                from_attributes=from_attributes,
                context=context,
                by_alias=by_alias,
                by_name=by_name,
            ),
            title=cls.__name__,
        )
        obj = None
        context = None
        validate.clear()
        if validation_failure is not None:
            _raise_clean_command_validation_failure(validation_failure)
        return cast("Self", result)

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: Any = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        validate = [super().model_validate_json]
        result, validation_failure = _capture_command_validation(
            lambda: validate[0](
                json_data,
                strict=strict,
                extra=extra,
                context=context,
                by_alias=by_alias,
                by_name=by_name,
            ),
            title=cls.__name__,
        )
        json_data = ""
        context = None
        validate.clear()
        if validation_failure is not None:
            _raise_clean_command_validation_failure(validation_failure)
        return cast("Self", result)

    @classmethod
    def model_validate_strings(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        extra: Any = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        validate = [super().model_validate_strings]
        result, validation_failure = _capture_command_validation(
            lambda: validate[0](
                obj,
                strict=strict,
                extra=extra,
                context=context,
                by_alias=by_alias,
                by_name=by_name,
            ),
            title=cls.__name__,
        )
        obj = None
        context = None
        validate.clear()
        if validation_failure is not None:
            _raise_clean_command_validation_failure(validation_failure)
        return cast("Self", result)

    def __init__(self, **data: Any) -> None:
        initialize = [super().__init__]
        _, validation_failure = _capture_command_validation(
            lambda: initialize[0](**data),
            title=type(self).__name__,
        )
        data.clear()
        initialize.clear()
        if validation_failure is not None:
            _raise_clean_command_validation_failure(validation_failure)


class RunnerClosedError(RuntimeError):
    """A command or file operation reached a runner that is closed, or closing."""


class RunnerUnavailableError(RuntimeError):
    """A runner cannot execute commands until it is reconnected or replaced."""

    def __init__(self, message: str, *, diagnostic: Mapping[str, Any]) -> None:
        copied = copy_json_value(dict(diagnostic), "diagnostic")
        self.diagnostic: dict[str, Any] = copied
        self.artifacts: list[dict[str, Any]] = [copy_json_value(self.diagnostic, "diagnostic")]
        super().__init__(require_nonblank(message, "message"))


# Raw runner failure text keyed by the detached error it explains. It never
# enters the error's message, attributes or traceback; the tool boundary
# redacts it with the workload redactor and only then bounds it.
_RUNNER_ERROR_TEXT: WeakKeyDictionary[BaseException, str] = WeakKeyDictionary()
_MAX_RUNNER_ERROR_SOURCE_CHARS = 64 * 1024


def runner_error_text(error: BaseException) -> str | None:
    """Return the unredacted source text of a detached runner failure, if any."""

    # Only detached failures are keys; some builtin exceptions are not weakref-able.
    return _RUNNER_ERROR_TEXT.get(error) if type(error) is RunnerExecutionError else None


def _source_error_text(error: BaseException) -> str | None:
    if type(error) is RunnerExecutionError:
        return _RUNNER_ERROR_TEXT.get(error)
    try:
        text = _builtin_error_text(error)
    except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
        # No application code runs above, so these are genuine interrupts.
        raise
    except BaseException:
        return None
    if type(text) is not str:
        return None
    # Kept exactly as raised: the tool boundary redacts registered secrets
    # before any whitespace or control normalization.
    if not text.strip() or len(text) > _MAX_RUNNER_ERROR_SOURCE_CHARS:
        # Never truncate before redaction: oversized text stays omitted.
        return None
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return text


def _builtin_error_text(error: BaseException) -> str | None:
    """Format *error* only when doing so cannot run application code.

    The type's own ``__str__`` must be the builtin ``BaseException``, ``OSError``,
    ``KeyError`` or ``ImportError`` slot, and every field that slot reads must be
    a plain ``str`` or ``int``. Anything else leaves the text omitted: a Python ``__str__``
    (``CalledProcessError`` formats its argv), an argument whose
    ``__str__``/``__repr__`` would run, or a builtin slot that reads assignable
    fields of any type (``SyntaxError.msg``, ``UnicodeError.reason`` and
    similar).
    """

    mro = type.__getattribute__(type(error), "__mro__")
    namespaces = [_TYPE_NAMESPACE.__get__(cls, type) for cls in mro]
    formatter = next(
        (namespace["__str__"] for namespace in namespaces if "__str__" in namespace), None
    )
    if formatter is None or not any(formatter is allowed for allowed in _PLAIN_FIELD_FORMATTERS):
        return None
    args = _BASE_EXCEPTION_ARGS.__get__(error, type(error))
    if type(args) is not tuple or not all(type(arg) in {str, int} for arg in args):
        return None
    if isinstance(error, OSError):
        # OSError.__str__ also reads these fields, which can be assigned later.
        fields = [descriptor.__get__(error, OSError) for descriptor in _OS_ERROR_FIELDS]
        if not all(field is None or type(field) in {str, int} for field in fields):
            return None
    return formatter(error)


_TYPE_NAMESPACE = type.__dict__["__dict__"]
# Builtin __str__ slots that read only args (and, for OSError, the checked
# fields). ImportError's slot returns ``msg`` only when it is exactly a str and
# otherwise formats args; ``name`` and ``path`` are never read.
_PLAIN_FIELD_FORMATTERS = tuple(
    error_type.__dict__["__str__"] for error_type in (BaseException, OSError, KeyError, ImportError)
)
_BASE_EXCEPTION_ARGS = BaseException.__dict__["args"]
_OS_ERROR_FIELDS = tuple(
    OSError.__dict__[name] for name in ("errno", "strerror", "filename", "filename2")
)


class RunnerExecutionError(RuntimeError):
    """A fixed-message command failure with typed, secret-safe evidence."""

    def __init__(self, *, diagnostic: dict[str, Any]) -> None:
        copied = _safe_runner_execution_diagnostic(diagnostic)
        self.diagnostic: dict[str, Any] = copied
        self.artifacts: list[dict[str, Any]] = [copy_json_value(copied, "diagnostic")]
        super().__init__("Runner command execution failed.")


def runner_execution_error(
    error: BaseException,
    *,
    adapter: str,
    stdout_bytes: int | None = None,
    stderr_bytes: int | None = None,
) -> RunnerExecutionError:
    """Detach an opaque runner failure from its raw message and traceback."""

    adapter = trusted_runner_adapter_name(adapter)
    error_type = trusted_runner_exception_type_name(error)
    failure_fields = runner_failure_fields(error)
    source_diagnostic = _base_exception_namespace_value(error, "diagnostic")
    if type(source_diagnostic) is dict:
        source_diagnostic = {
            key: value for key, value in dict.items(source_diagnostic) if type(key) is str
        }
        if type(error) is RunnerExecutionError:
            failure_fields = safe_runner_failure_fields(
                source_diagnostic.get("errno"), source_diagnostic.get("execution_phase")
            )
        source_type = trusted_runner_error_type_name(source_diagnostic.get("error_type"))
        if source_type is not None:
            error_type = source_type
        if stdout_bytes is None:
            candidate = source_diagnostic.get("stdout_bytes")
            if type(candidate) is int and candidate >= 0:
                stdout_bytes = candidate
        if stderr_bytes is None:
            candidate = source_diagnostic.get("stderr_bytes")
            if type(candidate) is int and candidate >= 0:
                stderr_bytes = candidate
    diagnostic: dict[str, Any] = {
        "type": "cayu.runner_execution_error.v1",
        "adapter": adapter,
        "status": "failed",
        "error_type": error_type,
        **failure_fields,
        "timed_out": False,
        "cancelled": False,
    }
    if type(stdout_bytes) is int and stdout_bytes >= 0:
        diagnostic["stdout_bytes"] = stdout_bytes
    if type(stderr_bytes) is int and stderr_bytes >= 0:
        diagnostic["stderr_bytes"] = stderr_bytes
    detached = RunnerExecutionError(diagnostic=diagnostic)
    text = _source_error_text(error)
    if text is not None and text != "Runner command execution failed.":
        _RUNNER_ERROR_TEXT[detached] = text
    return detached


def _safe_runner_execution_diagnostic(diagnostic: dict[str, Any]) -> dict[str, Any]:
    if type(diagnostic) is not dict:
        raise TypeError("Runner execution diagnostic must be a dict.")
    diagnostic = {key: value for key, value in dict.items(diagnostic) if type(key) is str}
    adapter = trusted_runner_adapter_name(diagnostic.get("adapter"))
    error_type = trusted_runner_error_type_name(diagnostic.get("error_type")) or "Exception"
    safe: dict[str, Any] = {
        "type": "cayu.runner_execution_error.v1",
        "adapter": adapter,
        "status": "failed",
        "error_type": error_type,
        **safe_runner_failure_fields(diagnostic.get("errno"), diagnostic.get("execution_phase")),
        "timed_out": diagnostic.get("timed_out") is True,
        "cancelled": diagnostic.get("cancelled") is True,
    }
    for field in ("stdout_bytes", "stderr_bytes"):
        value = diagnostic.get(field)
        if type(value) is int and value >= 0:
            safe[field] = value
    return safe


def _base_exception_namespace_value(error: BaseException, name: str) -> object:
    try:
        namespace = BaseException.__dict__["__dict__"].__get__(error, BaseException)
    except BaseException:
        return None
    if type(namespace) is dict:
        for key, value in dict.items(namespace):
            if type(key) is str and key == name:
                return value
    return None


def attach_cancellation_artifacts(
    exc: BaseException,
    artifacts: list[dict[str, Any]],
) -> None:
    """Attach runner cleanup diagnostics to a cancellation out-of-band.

    Substituting an exception subclass for the in-flight ``CancelledError``
    discards the exception instance asyncio saved for the awaiting task.
    Instead runners record diagnostics on the original exception's
    ``artifacts`` attribute and re-raise it unchanged; the runtime reads the
    attribute via ``getattr``.
    """

    copied = copy_json_value(artifacts, "artifacts")
    existing = getattr(exc, "artifacts", None)
    if isinstance(existing, list):
        existing.extend(copied)
        return
    exc.artifacts = copied  # type: ignore


def is_same_or_child(path: str, root: str) -> bool:
    """Return whether a normalized absolute POSIX path is ``root`` or inside it."""

    if root == "/":
        return posixpath.isabs(path)
    return path == root or path.startswith(f"{root.rstrip('/')}/")


class ExecCommand(_CommandValidationModel):
    """Command to execute.

    `argv` is the default safe process form. `shell` is reserved for explicit
    shell scripts where parsing, expansion, and quoting are intentional.
    The first `argv` entry names the program. Every later one reaches it
    unchanged, empty strings included, except in a brokered sandbox, which
    refuses empty and blank ones before it runs anything.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    kind: Literal["process", "shell"] = "process"
    argv: list[str] | None = None
    shell: str | None = None

    @field_validator("argv")
    @classmethod
    def copy_argv(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return list(value)

    @classmethod
    def process(cls, *argv: str) -> ExecCommand:
        validation_failure: ValidationError | None = None
        try:
            return cls(kind="process", argv=list(argv))
        except ValidationError as exc:
            validation_failure = exc
        argv = ()
        _raise_clean_command_validation_failure(validation_failure)

    @classmethod
    def bash(cls, script: str) -> ExecCommand:
        validation_failure: ValidationError | None = None
        try:
            return cls(kind="shell", shell=script)
        except ValidationError as exc:
            validation_failure = exc
        script = ""
        _raise_clean_command_validation_failure(validation_failure)

    @model_validator(mode="after")
    def validate_shape(self) -> ExecCommand:
        if self.kind == "process":
            if not self.argv:
                raise ValueError("Process commands require non-empty argv.")
            for item in self.argv:
                if type(item) is not str:
                    raise ValueError("Process argv entries must be strings.")
                require_durable_text(item, "Process argv entry")
            # Only the program needs a name; an empty argument is a value tools read.
            if not self.argv[0].strip():
                raise ValueError("Process argv must start with a program name.")
            if self.shell is not None:
                raise ValueError("Process commands cannot define shell script.")
        if self.kind == "shell":
            if self.shell is None:
                raise ValueError("Shell commands require a non-empty script.")
            if type(self.shell) is not str or not self.shell.strip():
                raise ValueError("Shell commands require a non-empty script.")
            require_durable_text(self.shell, "Shell command")
            if self.argv is not None:
                raise ValueError("Shell commands cannot define argv.")
        return self


def copy_exec_command(command: ExecCommand) -> ExecCommand:
    """Return a detached, revalidated exact ``ExecCommand`` snapshot."""

    if type(command) is not ExecCommand:
        raise TypeError("Runner command must be an ExecCommand.")
    validation_failure: ValidationError | None = None
    try:
        return ExecCommand.model_validate(command.model_dump(mode="python", warnings=False))
    except ValidationError as exc:
        validation_failure = exc
    del command
    _raise_clean_command_validation_failure(validation_failure)


class RunnerCommandRecord(BaseModel):
    """A backend's own record of one command, for a runner whose backend keeps one.

    ``id`` is the backend's id for the command, such as a sandbox broker's
    command id, so a command can be found in the backend's records.
    ``accepted_at`` is when the backend took the request, ``started_at``
    when it handed the command to the machine that runs it, and
    ``finished_at`` when the command ended; each is ``None`` when the backend
    doesn't report it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=256)
    accepted_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class CommandEndedBy(BaseModel):
    """Why a sandbox ended a command so that the sandbox itself kept running.

    ``kind`` is ``memory_watchdog`` when the sandbox's memory in use was above the
    watchdog's share of its limit (``used`` and ``limit`` in MiB), or
    ``process_watchdog`` when it ran more processes than the watchdog allows
    (``used`` and ``limit`` in processes). ``reason`` says so in a sentence.
    Fields a newer sandbox adds are ignored.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=1024)
    used: StrictInt = Field(ge=0)
    limit: StrictInt = Field(ge=0)

    @property
    def sentence(self) -> str:
        """What the Agent is told: that the sandbox ended the command, and why."""

        return f"The sandbox ended this command: {self.reason}."


class ExecResult(BaseModel):
    """Observed command outcome, including bounded capture and full byte totals.

    ``stdout`` and ``stderr`` are each cut at the call's ``output_limit_bytes``
    (1 MiB by default), or at the runner's own cap when that is lower. The exit
    code does not change, so a command whose output was cut can still return 0.
    Check ``stdout_truncated`` or ``stderr_truncated`` before trusting the text.

    ``runner_command`` is the backend's record of the command when the runner
    has one (see ``RunnerCommandRecord``). It stays in process: serializing a
    result leaves it out.

    ``ended_by`` is set when the sandbox ended the command to keep itself
    running (see ``CommandEndedBy``); the command then exits by SIGKILL. A result
    without it serializes as it did before the field existed.
    """

    model_config = ConfigDict(extra="forbid")

    stdout: str = ""
    stderr: str = ""
    exit_code: StrictInt = 0
    timed_out: StrictBool = False
    cancelled: StrictBool = False
    stdout_truncated: StrictBool = False
    stderr_truncated: StrictBool = False
    stdout_bytes: StrictInt | None = Field(default=None, ge=0)
    stderr_bytes: StrictInt | None = Field(default=None, ge=0)
    artifacts: list[dict] = Field(default_factory=list)
    ended_by: CommandEndedBy | None = Field(default=None, exclude_if=lambda value: value is None)
    runner_command: RunnerCommandRecord | None = Field(default=None, exclude=True)

    @field_validator("artifacts", mode="before")
    @classmethod
    def copy_artifacts(cls, value: list[dict]) -> list[dict]:
        return copy_json_value(value, "artifacts")


RunnerWorkspaceMutationSettlement = Literal[
    "complete",
    "runner_quiescent",
    "deferred",
    "uncertain",
]


def runner_workspace_mutation_settlement(
    *,
    result: ExecResult | None,
    error: BaseException | None,
) -> RunnerWorkspaceMutationSettlement:
    """Classify whether a returned command can still mutate its workspace."""

    completed_result = False
    raw_artifacts: object
    if result is not None:
        if type(result) is not ExecResult:
            return "uncertain"
        if type(result.timed_out) is not bool or type(result.cancelled) is not bool:
            return "uncertain"
        completed_result = not result.timed_out and not result.cancelled
        raw_artifacts = result.artifacts
    elif error is not None:
        raw_artifacts = exception_state(error, "artifacts")
    else:
        return "uncertain"
    if type(raw_artifacts) is not list:
        return "uncertain"
    cleanup_results: list[tuple[str, str]] = []
    for artifact in list(raw_artifacts):
        if type(artifact) is not dict:
            continue
        artifact_type: object | None = None
        action: object | None = None
        status: object | None = None
        artifact_type_present = False
        for key, value in dict.items(artifact):
            if type(key) is not str:
                continue
            if key == "type":
                artifact_type_present = True
                artifact_type = value
            elif key == "action":
                action = value
            elif key == "status":
                status = value
        if not artifact_type_present:
            continue
        if type(artifact_type) is not str:
            return "uncertain"
        if artifact_type != "cayu.runner_cleanup.v1":
            continue
        if type(action) is str and action == "close_transports":
            if type(status) is not str or status not in {
                "completed",
                "deferred",
                "failed",
                "timeout",
                "unsupported",
                "skipped",
            }:
                return "uncertain"
            # Transport closure is neither proof nor disproof of guest quiescence.
            continue
        if (
            type(action) is not str
            or action not in {"kill_command", "kill_sandbox"}
            or type(status) is not str
        ):
            return "uncertain"
        cleanup_results.append((action, status))
    if not cleanup_results:
        return "complete" if completed_result else "uncertain"
    if ("kill_sandbox", "completed") in cleanup_results:
        # A completed sandbox kill ends every guest process, including after
        # an earlier command-level kill that could not confirm its tree.
        return "runner_quiescent"
    if all(status == "completed" for _, status in cleanup_results):
        return "complete"
    if cleanup_results and all(
        status in {"completed", "deferred"} for _, status in cleanup_results
    ):
        return "deferred"
    return "uncertain"


@dataclass(frozen=True, slots=True, repr=False)
class RunnerExecutionAdmissionObserver:
    """One exact runner/requirement observation lifetime, never admission authority.

    Extensions may retain bounded evidence in a request-local state object.
    Every dispatched observation must settle or transfer authenticated cleanup
    ownership before returning or raising, including cancellation and timeout.
    """

    runner: Runner
    requirements: ExecutionRequirements

    def __post_init__(self) -> None:
        from cayu.environments.admission import ExecutionRequirements

        if not isinstance(self.runner, Runner):
            raise TypeError("Admission observer requires a Runner.")
        owned = ExecutionRequirements.model_validate(
            self.requirements.model_dump(mode="python", warnings=False)
        )
        object.__setattr__(self, "requirements", owned)

    def snapshot(self) -> ExecutionAdmissionCandidate | None:
        """Read exact evidence without dispatching an external operation."""
        return self.runner.execution_admission_candidate_for(self.requirements)

    async def collect(self) -> ExecutionAdmissionCandidate | None:
        """Observe after binding/setup has selected the exact final runner."""
        return await self.runner.collect_execution_admission_candidate_for(self.requirements)

    async def refresh(self) -> None:
        """Renew evidence without replacing this observer's runner or requirements."""
        await self.runner.refresh_execution_admission()

    def __repr__(self) -> str:
        return "RunnerExecutionAdmissionObserver(<request-scoped>)"

    def __reduce_ex__(self, protocol):
        raise TypeError("Live admission observers cannot be serialized.")


class Runner(ABC):
    """Executes commands/code in a workspace or sandbox.

    Shared lifecycle contract:

    - ``system_execution_mode`` declares whether ``exec_system()`` intentionally
      shares the ordinary command lane or selects a separate trusted lane.
      Runner wrappers must preserve both the declaration and dispatch.
    - ``close()`` applies the adapter's configured lifecycle action once;
      further ``exec`` calls fail.
    - Interrupted commands (cancellation/timeout) run cleanup. When command
      cleanup cannot confirm the command stopped, the exec path latches shut
      (``_close_exec``) so an unknown still-running command cannot race new
      work.
    - Inconclusive remote command cleanup permanently poisons execution on
      that runner instance. ``reopen_exec()`` clears only an intentional fence,
      not uncertainty from failed cleanup.
    - ``close()`` is terminal for command execution, even for adapters whose
      configured close action intentionally leaves a remote sandbox alive.
    """

    pending_command_settlement_cancellation_safe: ClassVar[bool] = False
    """Whether the deferred-settlement waiter can be cancelled as an observer.

    Cancellation of this waiter never proves that the underlying command has
    stopped. The flag only permits Cayu to run the waiter in a caller-owned
    event loop and cancel that observation during loop shutdown while keeping
    the environment mutation fence closed for a later fresh probe.
    """

    isolation: str = "unknown"
    default_cwd: str = "/"
    system_execution_mode: RunnerSystemExecutionMode = "shared"
    max_exec_output_bytes: int | None = None
    """The most stdout one command can return, whatever ``output_limit_bytes`` asks for.

    ``None`` means output is bounded only by the caller's limit. A runner whose
    transport caps output declares the cap for ASCII output, so callers such as
    guarded workspace reads can size requests to fit instead of being cut off.
    Runner wrappers must preserve the declaration.
    """
    max_exec_stdin_bytes: int | None = None
    """The most UTF-8 bytes of ``stdin`` one command takes; a longer one is refused.

    ``None`` means the runner declares no bound. A runner whose transport bounds
    stdin declares it, so callers such as guarded workspace writes can split what
    they send. Runner wrappers must preserve the declaration.
    """
    _environment_authority_lock: ClassVar[threading.Lock] = threading.Lock()

    def workload_authority(self, name: str) -> RunnerWorkloadAuthority | None:
        """Return runner-owned authority for an exact provisioned workload."""

        del name
        return None

    def execution_environment_authority(self) -> ExecutionEnvironmentAuthority:
        """Return the exact environment boundary that owns this runner."""

        from cayu.environments.admission import ExecutionEnvironmentAuthority

        with Runner._environment_authority_lock:
            authority = vars(self).get("_cayu_execution_environment_authority")
            if type(authority) is not ExecutionEnvironmentAuthority:
                authority = ExecutionEnvironmentAuthority(
                    identity=f"runner_{secrets.token_hex(24)}"
                )
                vars(self)["_cayu_execution_environment_authority"] = authority
        return authority

    def output_secret_values_present(self) -> bool | None:
        """Report whether command output can contain runner-owned secret values.

        ``None`` is fail-closed unknown authority. Wrappers must merge their own
        secret registry with the wrapped runner's declaration.
        """

        return None

    def browser_control_endpoint_reachable(self, endpoint: str) -> bool | None:
        """Report whether the guest can dial a browser control or recording endpoint.

        ``None`` makes no declaration: reachability then rests on deployment
        configuration, as with Docker's colocated control-server alias. A runner
        whose guest has a fixed, verified control path returns ``False`` for
        every endpoint outside it, so no control credential is sent there.
        """

        del endpoint
        return None

    def browser_recording_supported(self) -> bool:
        """Declare that this runner captures and finalizes browser recordings."""

        return False

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return a stable application declaration, or ``None`` when non-portable."""

        return None

    _closed: bool = False
    _exec_closed: bool = False
    _exec_closed_reason: str | None = None
    _exec_poisoned: bool = False
    _loss_reason: str | None = None
    _command_cleanups_pending: int = 0
    _closing: bool = False
    _terminal_lifecycle_task: asyncio.Task[CapturedAwaitableOutcome[None]] | None = None
    _terminal_failure_progress: RunnerFailureProgress | None = None
    _terminal_lifecycle_action: str | None = None

    @_clean_runner_preflight
    def preflight_exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> None:
        """Validate one complete request without lookup, dispatch, or mutation.

        Wrappers call this seam before consulting invocation-scoped secret state
        or admitting managed workspace work. Backends with stricter transport
        rules override it and must remain side-effect free.
        """

        from cayu.runners._subprocess import (
            copy_runner_env,
            validate_output_limit,
            validate_runner_env_remove,
            validate_stdin,
            validate_timeout,
        )

        self._ensure_exec_open()
        owned_command = copy_exec_command(command)
        owned_cwd = self.resolve_cwd(cwd)
        owned_env = copy_runner_env(env, inherit_env=False)
        owned_env_remove = validate_runner_env_remove(env_remove)
        owned_timeout = validate_timeout(timeout_s)
        owned_stdin = validate_stdin(stdin)
        owned_output_limit = validate_output_limit(output_limit_bytes)
        del (
            owned_command,
            owned_cwd,
            owned_env,
            owned_env_remove,
            owned_timeout,
            owned_stdin,
            owned_output_limit,
        )

    @abstractmethod
    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        """Execute a command and return stdout/stderr/exit metadata."""

    async def exec_redacted(
        self,
        command: ExecCommand,
        *,
        redactor: SecretRedactor,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        """Execute with an invocation redactor at the closest supported boundary.

        Bundled runners override this to redact while capturing. The default
        preserves compatibility for custom runners but treats a channel that
        was already truncated as irrecoverably ambiguous and omits its text.
        """

        from cayu.runners._redacted_output import redact_completed_exec_result
        from cayu.vaults.redaction import SecretRedactor

        if not isinstance(redactor, SecretRedactor):
            raise TypeError("Runner.exec_redacted redactor must be a SecretRedactor.")
        kwargs: dict[str, Any] = {
            "cwd": cwd,
            "env": env,
            "timeout_s": timeout_s,
            "stdin": stdin,
            "output_limit_bytes": output_limit_bytes,
        }
        if type(env_remove) is not tuple or env_remove:
            kwargs["env_remove"] = env_remove
        operation = self.exec(command, **kwargs)
        del command, cwd, env, env_remove, timeout_s, stdin, kwargs
        try:
            result = await operation
        except BaseException:
            redactor = SecretRedactor()
            output_limit_bytes = None
            raise
        finally:
            del operation
        return redact_completed_exec_result(
            result,
            redactor=redactor,
            output_limit_bytes=output_limit_bytes,
            omit_pretruncated=True,
        )

    async def exec_system(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult:
        """Execute a control-plane lifecycle command on the declared system lane."""
        kwargs: dict[str, Any] = {
            "cwd": cwd,
            "env": env,
            "timeout_s": timeout_s,
            "stdin": stdin,
            "output_limit_bytes": output_limit_bytes,
        }
        if type(env_remove) is not tuple or env_remove:
            kwargs["env_remove"] = env_remove
        operation = self.exec(command, **kwargs)
        del command, cwd, env, env_remove, timeout_s, stdin, output_limit_bytes, kwargs
        try:
            return await operation
        finally:
            del operation

    async def close(self) -> None:
        """Release the runner. The default implementation only marks it closed."""

        self._closed = True

    @classmethod
    def _close_all_at_interpreter_exit(cls, entries: Sequence[tuple[Runner, str | None]]) -> int:
        """Synchronously release these runners' sandboxes during interpreter exit.

        Cayu calls this from an ``atexit`` hook, after the event loop stopped,
        once per runner type. Each entry pairs a runner with the action of a
        ``close()`` or ``kill()`` that started but never settled, or with
        ``None`` to apply the configured close action to an allocation nothing
        can reconnect to. Return how many sandboxes were released. Adapters
        that can do it with bounded blocking calls override this; it must never
        raise. The default releases nothing.
        """

        del entries
        return 0

    async def await_pending_command_settlement(self) -> bool:
        """Wait for command cleanup deferred beyond an ``exec`` result.

        Return ``True`` only when every command-cleanup operation dispatched
        before this call has positively reached its terminal boundary. This hook
        is consulted only after a runner explicitly reports deferred cleanup.
        Such runners must override it; the default fails closed so an unknown
        extension cannot turn absence of evidence into quiescence.
        """

        return False

    async def egress_events_settled(self) -> None:
        """Wait until the request events of the egress requests completed so far are emitted.

        A runner under virtual egress records each request its broker handled
        before the response reaches the sandbox, and emits the event in the
        background. Await this after a command returns, then read the session's
        events: they include every such request whose response the command received
        in full. Two kinds have no event yet, or at all: a request still in flight
        (a background process's, or a streamed response the command stopped reading
        before its end), and one the proxy refused itself, such as plain HTTP or a
        port other than 443.

        Raises ``EgressError`` when an event could not be emitted, since the
        session's events then lack it. The default does nothing, for a runner
        whose requests aren't recorded. Runner wrappers must forward it.
        """

        return None

    def observe_egress_requests(self) -> AbstractContextManager[list[Event]] | None:
        """Collect the request events of the egress requests that complete meanwhile.

        Entering the context returns a list that gains each request's event as the
        request completes, before its response reaches the sandbox, whether or not
        an event emitter stores it. Requests aren't attributed to a command: the
        list holds every request of the sandbox that the broker handled, and none
        the proxy refused itself (see ``egress_events_settled``). ``None`` means the runner doesn't
        record its requests. Runner wrappers must forward it.
        """

        return None

    async def refresh_execution_admission(self) -> None:
        """Re-probe live admission evidence when supported by this runner.

        The default makes no new claim. A supporting implementation may renew
        only the exact runner represented by its current admission candidate;
        it must not replace the environment, immutable image, or toolchain
        identity. It must also settle every dispatched probe, or transfer an
        authenticated settlement owner, before returning or raising. Callers
        must re-read and validate the complete candidate after this hook;
        requesting renewal never authorizes execution by itself.
        """

        return None

    def execution_admission_candidate(self) -> ExecutionAdmissionCandidate | None:
        """Return explicit provider-neutral admission evidence, when implemented.

        The default deliberately makes no capability claim. Runtimes must fail
        closed when a workload requires evidence that its selected runner does
        not provide.
        """

        return None

    async def collect_execution_admission_candidate(
        self,
    ) -> ExecutionAdmissionCandidate | None:
        """Collect final evidence after lifecycle-owned mutating setup completes.

        The default adapts existing side-effect-free snapshot implementations.
        Runners whose evidence depends on live external state override this hook
        and complete or positively transfer settlement ownership for every
        dispatched probe before returning or raising for any reason.
        """

        return self.execution_admission_candidate()

    def execution_admission_candidate_for(
        self,
        requirements: ExecutionRequirements,
    ) -> ExecutionAdmissionCandidate | None:
        """Read evidence for an explicit, caller-owned requirement set.

        This snapshot must not dispatch work or mutate a shared probe plan.
        The default reads the runner's existing candidate and makes no new
        claim from the supplied requirements alone.
        """
        return self.execution_admission_candidate()

    def execution_admission_observer(
        self,
        requirements: ExecutionRequirements,
    ) -> RunnerExecutionAdmissionObserver:
        """Create a request-scoped evidence owner for this exact runner.

        Creation is side-effect-free. The lifecycle owns collection, renewal,
        and any transferred settlement tasks; the observer cannot admit work.
        """
        return RunnerExecutionAdmissionObserver(self, requirements)

    async def collect_execution_admission_candidate_for(
        self,
        requirements: ExecutionRequirements,
    ) -> ExecutionAdmissionCandidate | None:
        """Collect final request-bound evidence under lifecycle ownership.

        Requirements are input, never proof. Implementations must isolate
        concurrent requirement sets and settle or positively transfer every
        dispatched probe under the same contract as the ordinary collector.
        """
        return await self.collect_execution_admission_candidate()

    @property
    def resource_key(self) -> tuple[object, ...] | None:
        """Stable identity of the runner-owned execution resource, when known."""

        return None

    def _work_areas(self) -> tuple[WorkArea, ...]:
        """What commands of this runner work on; a wrapper answers with its runner's."""

        return areas_of_key(self.resource_key, self, answered=self._answered_resource_key())

    def _answered_resource_key(self) -> tuple[object, ...] | None:
        """``resource_key`` as the service gave it, where the public one may hold a caller's."""

        return None

    @property
    def is_closed(self) -> bool:
        """Whether terminal runner finalization has completed."""

        return self._closed

    @property
    def lifecycle_state(self) -> RunnerLifecycleState:
        """Observe execution eligibility without exposing provider internals."""

        if self._closed:
            return "closed"
        if self._exec_poisoned:
            return "poisoned"
        if self._closing or self._command_cleanups_pending:
            return "closing"
        return "fenced" if self._exec_closed else "reusable"

    @property
    def loss_reason(self) -> str | None:
        """Classified reason this runner's execution resource was lost, if known.

        A short, content-free code such as ``"container_missing"``,
        ``"container_not_running"``, ``"container_removed"``,
        ``"docker_daemon_unavailable"``, ``"sandbox_disk_full"`` or
        ``"lease_lost"``; ``None`` when the runner has no evidence of loss. It
        never carries provider error text.
        Admission reports it, with the runtime event that closed the runner,
        when it refuses a runner that is closed or poisoned.
        """

        return self._loss_reason

    def _record_loss(self, reason: str) -> None:
        """Keep the first classified loss reason; later causes are consequences."""

        if self._loss_reason is None:
            self._loss_reason = reason

    def workspace_capability(
        self,
        capability_type: type[RunnerWorkspaceCapabilityT],
    ) -> RunnerWorkspaceCapabilityT | None:
        """Return a narrow native-workspace capability, when supported.

        The returned object has no lifecycle methods. Callers must continue to
        finalize the owning runner or environment; they cannot close an
        unmanaged provider runner through this composition path.
        """

        if not isinstance(capability_type, type) or not issubclass(
            capability_type,
            RunnerWorkspaceCapability,
        ):
            raise TypeError(
                "Runner workspace capability type must derive from RunnerWorkspaceCapability."
            )
        return None

    def binary_stream_capability(self) -> RunnerBinaryStreamCapability | None:
        """Return bounded binary execution when its support is already known.

        Discovery must not provision a runner or execute commands. Wrappers
        with an unknown target return None until support is established, so
        workspace transfers can retain their text transport fallback. Returned
        capabilities must preserve the owning runner's execution fences.
        """

        return self if isinstance(self, RunnerBinaryStreamCapability) else None

    def interactive_process_capability(self) -> RunnerInteractiveProcessCapability | None:
        """Return interactive process execution when this runner supports it.

        Discovery must not provision a runner or execute commands. Only runners
        that can confirm teardown of a whole guest process tree return one.
        """

        return None

    def port_forward_capability(self) -> RunnerPortForwardCapability | None:
        """Return guest-to-host port forwarding when this runner supports it.

        Discovery must not provision a runner or execute commands.
        """

        return None

    def reopen_exec(self) -> None:
        """Clear an intentional execution fence on an otherwise-open runner.

        This is not recovery authority for inconclusive command cleanup.
        Poisoned instances cannot be reopened, including after a late cleanup
        acknowledgement; a new independently verified allocation owner is needed.
        """

        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is closed.")
        self._open_exec()

    def resolve_cwd(self, cwd: str | None = None) -> str:
        """Resolve a requested cwd to a canonical path inside the runner root.

        Relative requests are resolved against ``default_cwd``. An absolute
        input is accepted only when it is already contained by the runner root,
        making canonicalization idempotent for policy-authorized execution.
        """
        root_value = require_durable_clean_nonblank(self.default_cwd, "default_cwd")
        if not posixpath.isabs(root_value):
            raise ValueError("Runner default_cwd must be an absolute path.")
        root = posixpath.normpath(root_value)
        if cwd is None:
            return root
        requested_cwd = require_durable_nonblank(cwd, "cwd")
        if posixpath.isabs(requested_cwd):
            resolved = posixpath.normpath(requested_cwd)
            if not is_same_or_child(resolved, root):
                raise ValueError("Runner cwd is outside the runner root.")
            return resolved
        resolved = posixpath.normpath(posixpath.join(root, requested_cwd))
        if not is_same_or_child(resolved, root):
            raise ValueError("Runner cwd escapes the runner root.")
        return resolved

    def _ensure_exec_open(self) -> None:
        if self._closed:
            raise RunnerClosedError(f"{type(self).__name__} is closed.")
        if self._closing or self._command_cleanups_pending:
            raise RunnerClosedError(f"{type(self).__name__} is closed for cleanup.")
        if self._exec_closed:
            reason = self._exec_closed_reason or "runner exec path is closed"
            raise RunnerClosedError(f"{type(self).__name__} is closed: {reason}")

    def _close_exec(self, reason: str) -> None:
        self._exec_closed = True
        self._exec_closed_reason = reason

    def _open_exec(self) -> None:
        if self._exec_poisoned:
            raise RuntimeError(f"{type(self).__name__} is permanently poisoned.")
        if self._closing or self._command_cleanups_pending:
            raise RuntimeError(f"{type(self).__name__} is closed for cleanup.")
        self._exec_closed = False
        self._exec_closed_reason = None

    def _poison_exec(self, reason: str | None = None) -> None:
        self._exec_poisoned = True
        self._close_exec(
            reason or f"{self.isolation} command cleanup did not complete; command state is unknown"
        )

    async def _cleanup_failed_execution(
        self, failure: RunnerExecutionError, cleanup: Callable[[], Awaitable[RunnerCleanupResult]]
    ) -> RunnerCleanupResult:
        """Keep the sanitized execution failure authoritative through owned cleanup."""
        try:
            result = await cleanup()
        except asyncio.CancelledError as cancellation:
            cleanup_failure = runner_cancellation_failure(cancellation)
            attach_runner_cancellation_failure(
                cancellation,
                failure
                if cleanup_failure is None
                else BaseExceptionGroup(
                    "Runner execution and cleanup failed.", [failure, cleanup_failure]
                ),
            )
            raise
        except BaseException as cleanup_failure:
            raise BaseExceptionGroup(
                "Runner execution and cleanup failed.", [failure, cleanup_failure]
            ) from None
        failure.artifacts.extend(result.artifacts)
        if result.failure is not None:
            raise failure from result.failure
        return result

    async def _settle_command_cleanup(
        self,
        operation: Callable[[], Awaitable[RunnerCleanupResult]],
        *,
        adapter: str,
        timeout_s: float,
        policy: RunnerCleanupPolicy = "command",
        cancellation: asyncio.CancelledError | None = None,
        progress: RunnerCleanupProgress | None = None,
    ) -> RunnerCleanupResult:
        """Fence command reuse until owned cleanup has a positive outcome.

        The timeout bounds observation, not external mutation. A timed-out child
        remains retained and the runner stays poisoned even if it settles later.
        """

        self._command_cleanups_pending += 1
        try:
            task = asyncio.create_task(capture_awaitable_outcome(operation))
            _PENDING_RUNNER_CLEANUPS.add(task)
            task.add_done_callback(_PENDING_RUNNER_CLEANUPS.discard)
            outcome = await await_shielded_task_outcome(
                task, timeout_s=timeout_s, cancellation=cancellation
            )
            captured = outcome.result
            failure = outcome.error if captured is None else captured.error
            result = None if captured is None else captured.result
            if result is not None and result.failure is not None:
                failure = result.failure
                self._poison_exec()
            if outcome.timed_out or result is None:
                self._poison_exec()
                pending = None if progress is None else progress.pending
                result = RunnerCleanupResult(
                    artifact={
                        "type": "cayu.runner_cleanup.v1",
                        "adapter": adapter,
                        "action": {
                            "command": "kill_command",
                            "command_or_sandbox": "kill_sandbox",
                            "sandbox": "kill_sandbox",
                            "none": "none",
                        }[policy],
                        "status": "timeout" if outcome.timed_out else "failed",
                        "timeout_s": timeout_s,
                    },
                    close_runner=True,
                )
                if pending is not None:
                    result = RunnerCleanupResult(
                        artifact={**pending.artifact, "status": result.artifact["status"]},
                        close_runner=True,
                        preceding_artifacts=pending.preceding_artifacts,
                        failure=pending.failure,
                    )
                    if failure is None:
                        failure = pending.failure
            self._apply_cleanup_result(result)
        except BaseException:
            self._poison_exec()
            raise
        finally:
            self._command_cleanups_pending -= 1
            self._command_cleanup_settled()
        if failure is not None and _contains_runner_fatal_signal(failure):
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed,
                cancellation=outcome.cancellation,
            )
            raise failure
        if outcome.cancellation is not None:
            attach_cancellation_artifacts(outcome.cancellation, result.artifacts)
            if failure is not None:
                attach_runner_cancellation_failure(outcome.cancellation, failure)
            await redeliver_task_cancellation(
                outcome.cancellation_requests_consumed,
                cancellation=outcome.cancellation,
            )
            raise outcome.cancellation
        return result

    def _command_cleanup_settled(self) -> None:
        """Let an adapter reconcile its owned deferred fence after settlement."""

        return None

    async def _settle_terminal_lifecycle(
        self,
        operation: Callable[[], Awaitable[None]],
        *,
        action: str,
        timeout_s: float | None,
        progress: RunnerFailureProgress | None = None,
        waiting_for: str | None = None,
    ) -> None:
        """Single-flight terminal cleanup; interruption never abandons ownership.

        ``waiting_for`` names what the operation waits for in the deadline's error.
        """

        if self._closed:
            return
        task = self._terminal_lifecycle_task
        if task is not None and self._terminal_lifecycle_action != action:
            raise RuntimeError("A different runner finalization is already in progress.")
        if task is None:
            self._closing = True
            self._close_exec("runner finalization has started")
            try:
                task = asyncio.create_task(capture_awaitable_outcome(operation))
            except BaseException:
                self._closing = False
                self._poison_exec()
                raise
            self._terminal_lifecycle_task = task
            self._terminal_failure_progress = progress
            self._terminal_lifecycle_action = action
            # Until it settles, interpreter exit finishes it when the adapter can.
            track_unsettled_terminal_lifecycle(self, action)
            _PENDING_RUNNER_CLEANUPS.add(task)
            task.add_done_callback(self._record_terminal_lifecycle)
        owned_progress = getattr(self, "_terminal_failure_progress", None)
        outcome = await await_shielded_task_outcome(task, timeout_s=timeout_s)
        captured = outcome.result
        failure = outcome.error if captured is None else captured.error
        if outcome.timed_out:
            self._poison_exec()
            failure = (owned_progress or RunnerFailureProgress()).with_timeout(
                "Runner finalization has not settled within its deadline. "
                f"After {timeout_s:g} s it is still waiting for: {waiting_for or action}."
            )
        elif captured is not None:
            self._record_terminal_lifecycle(task)
        cancellation = outcome.cancellation
        if failure is not None and _contains_runner_fatal_signal(failure):
            restore_task_cancellation_requests(
                outcome.cancellation_requests_consumed, cancellation=cancellation
            )
            raise failure
        if cancellation is not None:
            await redeliver_task_cancellation(
                outcome.cancellation_requests_consumed, cancellation=cancellation
            )
            if failure is not None:
                attach_runner_cancellation_failure(cancellation, failure)
                raise cancellation from failure
            raise cancellation
        if failure is not None:
            if isinstance(failure, asyncio.CancelledError):
                raise RuntimeError("Runner finalization was cancelled by its dependency.") from None
            raise failure

    def _record_terminal_lifecycle(
        self, task: asyncio.Task[CapturedAwaitableOutcome[None]]
    ) -> None:
        _PENDING_RUNNER_CLEANUPS.discard(task)
        if task is not self._terminal_lifecycle_task:
            return
        self._closing = False
        try:
            failure = task.result().error
        except BaseException as error:
            failure = error
        if failure is None:
            self._closed = True
            forget_unsettled_terminal_lifecycle(self)
        else:
            self._poison_exec()
        # Failed, definitely settled cleanup can be retried; an in-flight
        # attempt stays attached, so retry cannot dispatch overlapping effects.
        self._terminal_lifecycle_task = None
        self._terminal_failure_progress = None
        self._terminal_lifecycle_action = None

    def _apply_cleanup_result(self, cleanup: RunnerCleanupResult) -> None:
        artifact = cleanup.artifact
        if cleanup.close_runner:
            self._close_exec("runner cleanup closed the exec path")
        if artifact.get("action") == "kill_sandbox" and artifact.get("status") == "completed":
            self._closed = True
            return
        if artifact.get("action") == "kill_command" and artifact.get("status") not in {
            "completed",
            "deferred",
        }:
            self._poison_exec()
        if artifact.get("action") == "kill_sandbox" and artifact.get("status") != "completed":
            self._poison_exec()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        await self.close()
        return False


def runner_pending_command_settlement_cancellation_safe(runner: Runner) -> bool:
    """Read one exact class-level settlement observer safety declaration."""

    try:
        runner_type = type(runner)
        namespace = type.__getattribute__(runner_type, "__dict__")
        return namespace.get("pending_command_settlement_cancellation_safe") is True
    except BaseException:
        return False
