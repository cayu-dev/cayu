from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable
from weakref import ReferenceType, ref

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictInt,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    copy_durable_json_object,
    copy_durable_json_value,
    copy_durable_metadata,
    copy_label_map,
    freeze_json_value,
    require_clean_nonblank,
    require_durable_clean_nonblank,
    require_durable_text,
    require_nonblank,
    thaw_json_value,
)
from cayu.deadlines import ExecutionDeadline, current_execution_deadline
from cayu.knowledge._publication import KnowledgePublicationScope
from cayu.runtime.execution_identity import (
    ExecutionProfileBehaviorIdentity,
    copy_execution_profile_behavior_identity,
)
from cayu.tools.display import ToolDisplay, copy_tool_display
from cayu.tools.inference import (
    AuxiliaryInferencePolicy,
    InferenceInvoker,
    validate_optional_auxiliary_inference_policy,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.connections.slots import ConnectionSlot
    from cayu.runners.base import ExecCommand, ExecResult
    from cayu.runtime.tool_effects import ToolEffectReconciliationRegistration
    from cayu.tools.agent_runs import AgentRuns
    from cayu.tools.tool_runs import PlannedToolRun, ToolRuns
    from cayu.workspaces.references import WorkspaceReferenceBinding


class DurableToolOperationConflict(RuntimeError):
    """A durable tool operation lost a compare-and-set race."""


class ToolEffect(StrEnum):
    """Declared side-effect semantics for a tool execution.

    Classify what replay can do to externally meaningful durable state. ``NONE``
    does not mutate it, ``IDEMPOTENT`` may mutate it but a stable downstream
    identity or equivalent contract collapses replay, and ``EXTERNAL`` has a
    non-idempotent or outcome-ambiguous durable mutation. Transport, billing,
    observability, and names such as "read" do not determine the value.

    The runtime uses this as execution metadata, not as an authorization
    decision: policy still decides whether a call may run. Run
    ``cayu guide tool-effects`` for the canonical decision table.
    """

    NONE = "none"
    IDEMPOTENT = "idempotent"
    EXTERNAL = "external"


MAX_TOOL_EXECUTION_REQUIREMENTS = 32
MAX_TOOL_EXECUTION_ALTERNATIVES = 16
MAX_TOOL_EXECUTABLE_PROBE_ARGUMENTS = 8
MAX_TOOL_EXECUTABLE_PROBE_EXIT_CODES = 16
# The runtime enforces and reserves at least this many bytes for a declared
# terminal payload bound, so its own bounded failure and notice results fit.
MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES = 64 * 1024


def enforced_terminal_payload_bound(value: int | None) -> int | None:
    """The bound the runtime enforces for a declared ``max_terminal_payload_bytes``.

    A declaration smaller than ``MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES`` is
    rounded up to it, because the runtime's contract-failure result must fit
    inside the bound it reports.
    """

    if value is None:
        return None
    return max(value, MIN_ENFORCED_TERMINAL_PAYLOAD_BYTES)


def _copy_bounded_iterable(
    value: object,
    *,
    field_name: str,
    maximum: int,
) -> tuple[Any, ...]:
    if isinstance(value, str | bytes | bytearray | Mapping | BaseModel):
        raise TypeError(f"{field_name} must be an iterable, not text, a mapping, or a model.")
    try:
        iterator = iter(cast("Iterable[Any]", value))
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an iterable.") from exc
    copied: list[Any] = []
    for index, item in enumerate(iterator):
        if index >= maximum:
            raise ValueError(f"{field_name} cannot contain more than {maximum} items.")
        copied.append(item)
    return tuple(copied)


class ToolExecutableRequirement(BaseModel):
    """An exact executable dependency, with an optional bounded process probe.

    ``probe_arguments=None`` asks for executable availability without invoking
    the workload. Explicit arguments select a process-form probe and become
    part of its evidence identity; no shell command string is accepted.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: Literal["executable"] = "executable"
    executable: str = Field(max_length=4096)
    probe_arguments: tuple[str, ...] | None = Field(
        default=None,
        max_length=MAX_TOOL_EXECUTABLE_PROBE_ARGUMENTS,
    )
    accepted_exit_codes: tuple[StrictInt, ...] = Field(
        default=(0,),
        min_length=1,
        max_length=MAX_TOOL_EXECUTABLE_PROBE_EXIT_CODES,
    )

    @field_validator("executable")
    @classmethod
    def validate_executable(cls, value: str) -> str:
        value = require_durable_clean_nonblank(value, "executable")
        path = PurePosixPath(value)
        if (
            value == "/"
            or value.startswith("//")
            or ".." in path.parts
            or str(path) != value
            or ("/" in value and not path.is_absolute())
            or any(
                character
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/._+-"
                for character in value
            )
            or (not path.is_absolute() and not value[0].isalnum())
        ):
            raise ValueError(
                "Executable must be a portable basename or normalized absolute guest path."
            )
        return value

    @property
    def fingerprint(self) -> str:
        """Bind executable availability to the exact bounded probe contract."""

        return (
            "sha256:"
            + sha256(
                canonical_durable_json_bytes(self.model_dump(mode="json"), "executable_requirement")
            ).hexdigest()
        )

    @field_validator("probe_arguments", mode="before")
    @classmethod
    def copy_probe_arguments(cls, value: object) -> tuple[Any, ...] | None:
        if value is None:
            return None
        return _copy_bounded_iterable(
            value,
            field_name="probe_arguments",
            maximum=MAX_TOOL_EXECUTABLE_PROBE_ARGUMENTS,
        )

    @field_validator("probe_arguments")
    @classmethod
    def validate_probe_arguments(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        owned: list[str] = []
        for argument in value:
            argument = require_durable_text(argument, "probe_arguments item")
            if len(argument.encode("utf-8")) > 256:
                raise ValueError("Executable probe arguments cannot exceed 256 bytes each.")
            owned.append(argument)
        return tuple(owned)

    @field_validator("accepted_exit_codes", mode="before")
    @classmethod
    def copy_accepted_exit_codes(cls, value: object) -> tuple[Any, ...]:
        return _copy_bounded_iterable(
            value,
            field_name="accepted_exit_codes",
            maximum=MAX_TOOL_EXECUTABLE_PROBE_EXIT_CODES,
        )

    @field_validator("accepted_exit_codes")
    @classmethod
    def validate_accepted_exit_codes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(code < 0 or code > 125 for code in value):
            raise ValueError(
                "Executable probes cannot accept signal, launch, or missing-command exits."
            )
        if value != tuple(sorted(value)) or len(value) != len(set(value)):
            raise ValueError("Executable probe exit codes must be unique and sorted.")
        return value

    @model_validator(mode="after")
    def validate_availability_probe(self):
        if self.probe_arguments is None and self.accepted_exit_codes != (0,):
            raise ValueError("Availability probes require successful executable lookup.")
        return self


class ToolRunnerCapabilityRequirement(BaseModel):
    """One typed runner-native alternative owned by a tool contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    kind: Literal["runner_capability"] = "runner_capability"
    capability: str = Field(max_length=96, pattern=r"^[a-z][a-z0-9_]{0,95}$")
    minimum_evidence: Literal["available", "live_verified"] = "live_verified"


def copy_tool_executable_probes(value: object) -> tuple[ToolExecutableRequirement, ...]:
    """Own a bounded executable probe plan before any runner operation."""

    items = _copy_bounded_iterable(value, field_name="executable_probes", maximum=64)
    probes: dict[str, ToolExecutableRequirement] = {}
    for item in items:
        probe = ToolExecutableRequirement.model_validate(
            item.model_dump(mode="python", warnings=False)
            if isinstance(item, ToolExecutableRequirement)
            else item
        )
        previous = probes.setdefault(probe.executable, probe)
        if previous != probe:
            raise ValueError("Executable probe declarations conflict.")
    return tuple(probes[name] for name in sorted(probes))


ToolExecutionRequirementAlternative = ToolExecutableRequirement | ToolRunnerCapabilityRequirement


class ToolExecutionRequirement(BaseModel):
    """One required tool facility represented by ordered compatible alternatives."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(max_length=96, pattern=r"^[a-z][a-z0-9_]{0,95}$")
    alternatives: tuple[ToolExecutionRequirementAlternative, ...] = Field(
        min_length=1,
        max_length=MAX_TOOL_EXECUTION_ALTERNATIVES,
    )

    @field_validator("alternatives", mode="before")
    @classmethod
    def copy_alternatives(cls, value: object) -> tuple[Any, ...]:
        return _copy_bounded_iterable(
            value,
            field_name="alternatives",
            maximum=MAX_TOOL_EXECUTION_ALTERNATIVES,
        )

    @model_validator(mode="after")
    def validate_unique_alternatives(self) -> ToolExecutionRequirement:
        identities = tuple(
            (alternative.kind, alternative.executable)
            if isinstance(alternative, ToolExecutableRequirement)
            else (alternative.kind, alternative.capability)
            for alternative in self.alternatives
        )
        if len(identities) != len(set(identities)):
            raise ValueError("Tool execution requirement alternatives must be unique.")
        return self


def copy_tool_execution_requirements(
    value: object,
) -> tuple[ToolExecutionRequirement, ...]:
    """Return a bounded, detached, canonically ordered requirement set."""

    items = _copy_bounded_iterable(
        value,
        field_name="execution_requirements",
        maximum=MAX_TOOL_EXECUTION_REQUIREMENTS,
    )
    copied = tuple(
        ToolExecutionRequirement.model_validate(
            item.model_dump(mode="python", warnings=False)
            if isinstance(item, ToolExecutionRequirement)
            else item
        )
        for item in items
    )
    names = tuple(item.name for item in copied)
    if names != tuple(sorted(names)) or len(names) != len(set(names)):
        raise ValueError("Tool execution requirements must have unique names in sorted order.")
    executable_count = sum(
        isinstance(alternative, ToolExecutableRequirement)
        for requirement in copied
        for alternative in requirement.alternatives
    )
    if executable_count > 64:
        raise ValueError("Tool execution requirements cannot name more than 64 executables.")
    return copied


@dataclass(frozen=True)
class FrozenMapping(Mapping[str, Any]):
    """Read-only mapping used for internal immutable schema storage."""

    _items: tuple[tuple[str, Any], ...]

    def __getitem__(self, key: str) -> Any:
        for item_key, item_value in self._items:
            if item_key == key:
                return item_value
        raise KeyError(key)

    def __iter__(self):
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __deepcopy__(self, memo: dict[int, Any]) -> FrozenMapping:
        return self

    def __repr__(self) -> str:
        return repr({key: value for key, value in self._items})


def _freeze_value(value: Any) -> Any:
    if isinstance(value, FrozenMapping):
        return value
    if isinstance(value, Mapping):
        return FrozenMapping(tuple((key, _freeze_value(item)) for key, item in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(item) for item in value)
    return value


def _mutable_value(value: Any) -> Any:
    if isinstance(value, FrozenMapping):
        return {key: _mutable_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_mutable_value(item) for item in value]
    if type(value) is dict:
        return {key: _mutable_value(item) for key, item in value.items()}
    if type(value) is list:
        return [_mutable_value(item) for item in value]
    if isinstance(value, Mapping | list):
        raise ValueError("Tool input_schema must contain JSON-compatible values.")
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and isfinite(value):
        return value
    raise ValueError("Tool input_schema must contain JSON-compatible values.")


class _ToolSpecInput(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: str
    description: str = ""
    display: ToolDisplay | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)
    parallel_safe: StrictBool = True
    effect: ToolEffect = ToolEffect.EXTERNAL
    workspace_mutation: StrictBool = False
    max_terminal_payload_bytes: StrictInt | None = Field(
        default=None,
        ge=1,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    auxiliary_inference: AuxiliaryInferencePolicy | None = None
    execution_requirements: tuple[ToolExecutionRequirement, ...] = Field(
        default_factory=tuple,
        max_length=MAX_TOOL_EXECUTION_REQUIREMENTS,
    )

    @field_validator("display", mode="before")
    @classmethod
    def copy_display(cls, value: object) -> ToolDisplay | None:
        return copy_tool_display(value)

    @field_validator("execution_requirements", mode="before")
    @classmethod
    def copy_execution_requirements(cls, value: object) -> tuple[ToolExecutionRequirement, ...]:
        return copy_tool_execution_requirements(value)

    @field_validator("auxiliary_inference", mode="before")
    @classmethod
    def copy_auxiliary_inference(cls, value: object) -> AuxiliaryInferencePolicy | None:
        return validate_optional_auxiliary_inference_policy(value)

    @field_validator("input_schema", mode="before")
    @classmethod
    def copy_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_json_value(value, "input_schema")

    @field_validator("name")
    @classmethod
    def validate_nonblank_name(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        return require_durable_text(value, "description")

    @model_validator(mode="after")
    def validate_workspace_mutation(self) -> _ToolSpecInput:
        if self.workspace_mutation and self.parallel_safe:
            raise ValueError("Workspace-mutating tools must declare parallel_safe=False.")
        if self.workspace_mutation and self.effect is ToolEffect.NONE:
            raise ValueError("Workspace-mutating tools cannot declare ToolEffect.NONE.")
        return self


class ToolSpec(BaseModel):
    """Immutable public declaration for a native Python tool.

    ``input_schema`` is the default JSON Schema exposed through ``Tool.schema``.
    Tool subclasses may override that property when the runtime schema is derived;
    registration treats the public property as authoritative.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str
    description: str = ""
    display: ToolDisplay | None = None
    parallel_safe: StrictBool = True
    effect: ToolEffect = ToolEffect.EXTERNAL
    workspace_mutation: StrictBool = False
    max_terminal_payload_bytes: StrictInt | None = Field(
        default=None,
        ge=1,
        le=MAX_DURABLE_JSON_INTEGER,
    )
    execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None
    auxiliary_inference: AuxiliaryInferencePolicy | None = None
    execution_requirements: tuple[ToolExecutionRequirement, ...] = ()
    _input_schema: Any = PrivateAttr(default_factory=dict)

    def __init__(
        self,
        *,
        name: str,
        description: str = "",
        display: ToolDisplay | dict[str, str | None] | None = None,
        input_schema: dict[str, Any] | None = None,
        parallel_safe: bool = True,
        effect: ToolEffect = ToolEffect.EXTERNAL,
        workspace_mutation: bool = False,
        max_terminal_payload_bytes: int | None = None,
        execution_profile_identity: ExecutionProfileBehaviorIdentity | None = None,
        auxiliary_inference: AuxiliaryInferencePolicy | None = None,
        execution_requirements: Iterable[ToolExecutionRequirement] = (),
        **data: Any,
    ) -> None:
        parsed = _ToolSpecInput.model_validate(
            {
                "name": name,
                "description": description,
                "display": display,
                "input_schema": {} if input_schema is None else input_schema,
                "parallel_safe": parallel_safe,
                "effect": effect,
                "workspace_mutation": workspace_mutation,
                "max_terminal_payload_bytes": max_terminal_payload_bytes,
                "execution_profile_identity": execution_profile_identity,
                "auxiliary_inference": auxiliary_inference,
                "execution_requirements": execution_requirements,
                **data,
            }
        )
        super().__init__(
            name=parsed.name,
            description=parsed.description,
            display=parsed.display,
            parallel_safe=parsed.parallel_safe,
            effect=parsed.effect,
            workspace_mutation=parsed.workspace_mutation,
            max_terminal_payload_bytes=parsed.max_terminal_payload_bytes,
            execution_profile_identity=copy_execution_profile_behavior_identity(
                parsed.execution_profile_identity
            ),
            execution_requirements=copy_tool_execution_requirements(parsed.execution_requirements),
            auxiliary_inference=parsed.auxiliary_inference,
        )
        object.__setattr__(self, "_input_schema", _freeze_value(parsed.input_schema))

    @computed_field
    @property
    def input_schema(self) -> dict[str, Any]:
        return _mutable_value(self._input_schema)

    @field_serializer("effect")
    def serialize_effect(self, value: ToolEffect) -> str:
        return value.value

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ToolSpec):
            return NotImplemented
        return self.model_dump() == other.model_dump()

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> ToolSpec:
        # Revalidate declarations before serialization can render mutated values.
        data = {name: getattr(self, name) for name in ToolSpec.model_fields}
        data["input_schema"] = self.input_schema
        if update:
            data.update(update)
        return type(self)(**data)

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> ToolSpec:
        # ToolSpec is frozen and stores its schema immutably; sharing is safe.
        return self

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        schema = super().model_json_schema(*args, **kwargs)
        schema.setdefault("$defs", {})["ToolEffect"] = {
            "enum": [effect.value for effect in ToolEffect],
            "title": "ToolEffect",
            "type": "string",
        }
        schema.setdefault("properties", {})["input_schema"] = {
            "additionalProperties": True,
            "default": {},
            "title": "Input Schema",
            "type": "object",
        }
        schema["required"] = [
            field for field in schema.get("required", []) if field != "input_schema"
        ]
        return schema


class ToolResult(BaseModel):
    """Result returned from a tool call.

    `content` is the model-facing summary. `structured` and `artifacts` are
    for dashboards, workflows, storage, and downstream tools.

    Frozen: results own their payloads (copied at construction) and are
    treated as read-only once returned from a tool.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        validate_default=True,
    )

    content: str = ""
    structured: Mapping[str, Any] | None = None
    artifacts: Sequence[Mapping[str, Any]] = Field(default_factory=list)
    is_error: StrictBool = False
    # Set by a tool whose call read nothing from outside, such as a mail that doesn't exist: the
    # call then adds none of the labels a ``TaintAwareToolPolicy`` gives the tool. It answers for
    # the whole call, the tools it ran through ``ctx.tools`` included. Left out when it isn't
    # set, so a result without it is stored as before.
    no_outside_content: StrictBool = Field(default=False, exclude_if=lambda value: value is False)

    @field_validator("structured", "artifacts", mode="before")
    @classmethod
    def copy_result_data(cls, value, info):
        return copy_durable_json_value(value, info.field_name)

    @field_validator("structured", "artifacts")
    @classmethod
    def freeze_result_data(cls, value: Any) -> Any:
        return freeze_json_value(value)

    @field_serializer("structured", mode="wrap")
    def serialize_structured(
        self,
        value: Mapping[str, Any] | None,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any] | None:
        serialized = handler(thaw_json_value(value))
        if serialized is not None and type(serialized) is not dict:
            raise AssertionError("ToolResult structured data must serialize as an object.")
        return serialized

    @field_serializer("artifacts", mode="wrap")
    def serialize_artifacts(
        self,
        value: Sequence[Mapping[str, Any]],
        handler: SerializerFunctionWrapHandler,
    ) -> list[dict[str, Any]]:
        serialized = handler(thaw_json_value(value))
        if type(serialized) is not list or any(
            type(artifact) is not dict for artifact in serialized
        ):
            raise AssertionError("ToolResult artifacts must serialize as an array of objects.")
        return serialized

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        return require_durable_text(value, "content")

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> ToolResult:
        data = self.model_dump(mode="python", round_trip=True)
        if update is not None:
            data.update(update)
        copied = type(self).model_validate(data)
        fields_set = set(self.model_fields_set)
        if update is not None:
            fields_set.update(update)
        object.__setattr__(copied, "__pydantic_fields_set__", fields_set)
        return copied


_TOOL_POLICY_DENIAL_SOURCE = "tool_policy"
_COMMAND_POLICY_DENIAL_SOURCE = "command_policy"
# A call refused because a controller's fork used its host-set tool-call limit.
_FORK_TOOL_CALL_LIMIT_DENIAL_SOURCE = "fork_tool_call_limit"
# A call its policy held: it waits for a person in a session of its own.
_HELD_DENIAL_SOURCE = "held"
_POLICY_DENIAL_TEXT_MAX_BYTES = 4 * 1024
_POLICY_DENIAL_TRUNCATION_MARKER = "\n[policy denial reason truncated]"


def _bound_policy_denial_text(value: str) -> str:
    """Bound trusted policy diagnostics without splitting a Unicode scalar."""

    value = require_nonblank(value, "policy denial text")
    # Policy implementations are application code and can construct a string with
    # lone surrogates. Keep the refusal fail-closed while making its durable form
    # valid UTF-8 rather than turning the denial into an operational failure.
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= _POLICY_DENIAL_TEXT_MAX_BYTES:
        return encoded.decode("utf-8")
    marker = _POLICY_DENIAL_TRUNCATION_MARKER.encode("utf-8")
    prefix = encoded[: _POLICY_DENIAL_TEXT_MAX_BYTES - len(marker)]
    return prefix.decode("utf-8", errors="ignore").rstrip() + _POLICY_DENIAL_TRUNCATION_MARKER


def _bound_policy_denial_result(result: ToolResult) -> ToolResult:
    """Bound the model-facing and structured reason fields of a denial result."""

    if type(result) is not ToolResult:
        raise TypeError("Policy denial results must be ToolResult instances.")
    structured = result.structured
    if structured is not None and type(structured.get("reason")) is str:
        structured = {
            **structured,
            "reason": _bound_policy_denial_text(structured["reason"]),
        }
    return ToolResult(
        content=_bound_policy_denial_text(result.content),
        structured=structured,
        artifacts=result.artifacts,
        is_error=result.is_error,
    )


@dataclass(frozen=True)
class _PolicyDenialSignal:
    """Runtime-only attribution recorded alongside an ordinary tool result."""

    source: object
    denied_by: str
    decision: str
    reason: str
    result: ToolResult


@runtime_checkable
class WorkspaceHandle(Protocol):
    """Structural contract for the workspace handed to tools.

    Mirrors ``cayu.workspaces.Workspace`` without importing it, so custom
    workspaces only need to implement the file operations tools rely on.
    """

    async def read_bytes(
        self,
        path: str,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> Any: ...

    async def write_bytes(self, path: str, content: bytes) -> None: ...

    async def delete(self, path: str) -> None: ...

    async def create_bytes(self, path: str, content: bytes) -> Any: ...

    async def replace_bytes(
        self,
        path: str,
        content: bytes,
        *,
        expected_revision: str,
    ) -> Any: ...

    async def delete_if_revision(
        self,
        path: str,
        *,
        expected_revision: str,
    ) -> Any: ...

    async def list(self, pattern: str = "**/*", *, limit: int | None = None) -> Any: ...


@runtime_checkable
class ArtifactStoreHandle(Protocol):
    """Structural contract for the artifact store handed to tools.

    Mirrors ``cayu.artifacts.ArtifactStore``.
    """

    async def put_bytes(self, content: bytes, *, filename: str, **kwargs: Any) -> Any: ...

    async def read_bytes(self, artifact_id: str, *, max_bytes: int | None = None) -> Any: ...

    async def list(self, **kwargs: Any) -> Any: ...

    async def delete(self, artifact_id: str) -> None: ...


@runtime_checkable
class DurableArtifactRecoveryReader(Protocol):
    """Read-only, unredacted artifact evidence used by Runtime recovery.

    This capability is distinct from the invocation-facing artifact facade:
    recovery must compare exact stored bytes with a durable digest, but it must
    not expose write, list, or delete authority to the reconciler.
    """

    id: str

    async def read_bytes(self, artifact_id: str, *, max_bytes: int | None = None) -> Any: ...


@runtime_checkable
class RunnerHandle(Protocol):
    """Narrow invocation-aware command capability handed to tools.

    Runtime-created contexts redact output with the invocation's current secret
    scope before a runner capture limit can discard matching context. Lifecycle
    methods and raw runner identity are deliberately not part of this contract.
    """

    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = ...,
    ) -> ExecResult: ...


@runtime_checkable
class VaultHandle(Protocol):
    """Structural contract for the vault handed to tools.

    Mirrors ``cayu.vaults.Vault``.
    """

    async def get(self, name: str, *, scope: dict[str, Any] | None = None) -> Any: ...

    async def resolve(self, ref: Any, *, scope: dict[str, Any] | None = None) -> Any: ...


@runtime_checkable
class CredentialProxyHandle(Protocol):
    """Structural contract for the credential proxy handed to tools.

    Mirrors ``cayu.proxies.CredentialProxy``.
    """

    async def resolve(self, ref: Any, *, scope: dict[str, Any] | None = None) -> Any: ...

    async def authorize_request(
        self,
        *,
        destination: str,
        credential: Any = None,
        action: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any: ...


@runtime_checkable
class KnowledgeStoreHandle(Protocol):
    """Structural contract for the knowledge store handed to tools.

    Deliberately the minimal *read* surface (search/list/read) so read-only
    stores can back read-path knowledge tools. Full read/write stores such as
    ``cayu.storage.memory.KnowledgeStore`` are a superset and also satisfy it;
    write-path tools check for their extra methods at call time.
    """

    async def search(self, *args: Any, **kwargs: Any) -> Any: ...

    async def list_entries(self, *args: Any, **kwargs: Any) -> Any: ...

    async def read_chunks(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class DurableToolRecovery(Protocol):
    """Narrow evidence-reconciliation seam for one pending durable tool call.

    Recovery cannot dispatch the tool or access the session store directly. A
    runtime may provide bounded resource observation and one run-fenced durable
    compare-and-set so a reconciler can promote already-proven preparation
    evidence without replaying the effect.
    """

    async def reconcile_durable_tool_call(
        self,
        *,
        parent_session_id: str,
        parent_run_epoch: int,
        execution_profile_fingerprint: str | None,
        environment_name: str | None,
        environment_allocation_fingerprint: str | None,
        model_step_id: str,
        model_attempt_id: str,
        tool_round_id: str,
        tool_call_id: str,
        idempotency_key: str,
        arguments: dict[str, Any],
        started: bool,
        load_operation: Callable[[str], Awaitable[dict[str, Any] | None]],
        recovery_authority: DurableToolRecoveryAuthority | None = None,
    ) -> DurableToolRecoveryEvidence | None:
        """Return an explicit evidence disposition, or None when no journal exists.

        Only confirmed evidence authenticates a terminal outcome. Missing,
        mismatched or incomplete journal evidence is unresolved, never proof
        that an external mutation did not start. not_started requires positive
        journal-owned preparation evidence and does not authorize automatic retry.
        """
        ...


@dataclass(frozen=True, slots=True)
class DurableToolRecoveryEvidence:
    """Journal-owned classification, separate from its model-facing diagnostic.

    The registered recovery implementation produces this value only after
    validating the complete operation identity. The result alone, including an
    identical caller-supplied ToolResult, carries no recovery authority.
    """

    disposition: Literal["confirmed", "not_started", "unresolved"]
    result: ToolResult

    def __post_init__(self) -> None:
        if type(self.disposition) is not str or self.disposition not in {
            "confirmed",
            "not_started",
            "unresolved",
        }:
            raise ValueError("Durable recovery has an invalid evidence disposition.")
        if type(self.result) is not ToolResult:
            raise TypeError("Durable recovery requires an exact ToolResult.")
        object.__setattr__(
            self,
            "result",
            ToolResult(**{name: getattr(self.result, name) for name in ToolResult.model_fields}),
        )


@dataclass(frozen=True, slots=True)
class DurableToolRecoveryAuthority:
    """Runtime-owned observation and settlement authority for durable recovery."""

    agent_name: str
    environment_name: str | None
    workspace: WorkspaceHandle | None
    artifact_reader: DurableArtifactRecoveryReader | None
    compare_and_set_operation: Callable[
        [str, dict[str, Any] | None, dict[str, Any], Mapping[str, dict[str, Any]]],
        Awaitable[dict[str, Any]],
    ]
    runner_resource_identity: str | None = None
    reconcile_runner_operation: (
        Callable[[dict[str, Any]], Awaitable[dict[str, Any] | None]] | None
    ) = None
    reconcile_runner_receipt: (
        Callable[[dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any] | None]] | None
    ) = None
    # Positive proof that the call's sandbox no longer exists. There is then no
    # workspace, and nothing in the sandbox can still run.
    sandbox_disposed: bool = False
    # Verify a timed-out command's stop, or remove its sandbox after the last
    # argument has run. Returns the cleanup artifacts.
    settle_timed_out_command: (
        Callable[
            [dict[str, Any], dict[str, Any], Callable[[], Awaitable[None]]],
            Awaitable[list[dict[str, Any]]],
        ]
        | None
    ) = None


@dataclass(frozen=True, slots=True)
class DurableToolRecoveryIdentity:
    """Runtime-resolved expected call identity for read-only recovery inspection."""

    parent_session_id: str
    parent_run_epoch: int
    execution_profile_fingerprint: str | None
    environment_name: str | None
    environment_allocation_fingerprint: str | None
    model_step_id: str
    model_attempt_id: str
    tool_round_id: str
    tool_call_id: str
    idempotency_key: str
    arguments: dict[str, Any]

    def __post_init__(self) -> None:
        for name in (
            "parent_session_id",
            "model_step_id",
            "model_attempt_id",
            "tool_round_id",
            "tool_call_id",
            "idempotency_key",
        ):
            require_durable_clean_nonblank(getattr(self, name), name)
        for name in (
            "execution_profile_fingerprint",
            "environment_name",
            "environment_allocation_fingerprint",
        ):
            value = getattr(self, name)
            if value is not None:
                require_durable_clean_nonblank(value, name)
        if type(self.parent_run_epoch) is not int or self.parent_run_epoch < 1:
            raise ValueError("Recovery inspection requires a positive source run epoch.")
        object.__setattr__(
            self, "arguments", copy_durable_json_object(self.arguments, "recovery.arguments")
        )


@runtime_checkable
class DurableToolRecoveryInspection(Protocol):
    """Advisory positive-evidence probe; cannot dispatch or publish a result.

    The execution owner must repeat validation after acquiring its run fence.
    Inspection supplies neither a compare-and-set nor a writable workspace.
    """

    async def inspect_durable_tool_call(
        self,
        *,
        identity: DurableToolRecoveryIdentity,
        load_operation: Callable[[str], Awaitable[dict[str, Any] | None]],
        observe_receipt: Callable[
            [dict[str, Any], dict[str, Any]], Awaitable[dict[str, Any] | None]
        ]
        | None,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class _RuntimeBrowserAllocationAuthority:
    """Exact built-in browser allocation captured by the invocation owner."""

    session_id: str
    session_instance_id: str
    run_epoch: int
    interaction_id: str
    execution_profile_fingerprint: str
    environment_name: str
    allocation_fingerprint: str
    profile_checkpoint_policy: Literal[
        "unavailable", "disabled", "on_close", "after_terminal_operation"
    ] = "unavailable"


@dataclass(frozen=True, slots=True)
class _RuntimeBrowserControlAdmission:
    """One runtime-owned control read; epoch and accounting cannot come from separate reads."""

    control_epoch: int
    operator_page_operations: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class _RuntimeToolInvocationAuthority:
    parent_task_id: str | None
    parent_run_epoch: int
    model_step_id: str
    model_attempt_id: str
    tool_round_id: str
    tool_call_id: str
    tool_name: str
    idempotency_key: str
    effective_arguments_sha256: str
    execution_profile_fingerprint: str
    environment_allocation_fingerprint: str | None
    environment_allocation_generation: str | None
    current_session_lineage: Mapping[str, Any]
    load_durable_operation: Callable[[str], Awaitable[dict[str, Any] | None]]
    authorize_shared_artifact: Callable[[dict[str, Any], str, str], Awaitable[dict[str, Any]]]
    compare_and_set_durable_operation: Callable[
        [str, dict[str, Any] | None, dict[str, Any], Mapping[str, dict[str, Any]]],
        Awaitable[dict[str, Any]],
    ]
    seal_durable_output: Callable[[dict[str, Any]], dict[str, Any]]
    secret_publication_sealer: Callable[[], Any]
    browser_allocation: _RuntimeBrowserAllocationAuthority | None = None
    bootstrap_browser_control: Callable[[str], Awaitable[None]] | None = None
    browser_control_admission: (
        Callable[[str, str], Awaitable[_RuntimeBrowserControlAdmission | None]] | None
    ) = None
    #: False for a tool another tool runs: only the outer call has a durable operation.
    journals: bool = True


_RUNTIME_TOOL_INVOCATION_AUTHORITIES: dict[
    int,
    tuple[ReferenceType[Any], _RuntimeToolInvocationAuthority],
] = {}


async def _shared_artifact_authority_unavailable(
    reference: dict[str, Any],
    policy_fingerprint: str,
    observed_at: str,
) -> dict[str, Any]:
    del reference, policy_fingerprint, observed_at
    raise RuntimeError("Runtime shared-artifact authority is unavailable.")


def _bind_runtime_tool_invocation_authority(
    context: ToolContext,
    *,
    parent_task_id: str | None,
    parent_run_epoch: int,
    model_step_id: str,
    model_attempt_id: str,
    tool_round_id: str,
    tool_call_id: str,
    tool_name: str,
    idempotency_key: str,
    effective_arguments: dict[str, Any],
    execution_profile_fingerprint: str,
    environment_allocation_fingerprint: str | None,
    environment_allocation_generation: str | None = None,
    current_session_lineage: Mapping[str, Any] | None = None,
    load_durable_operation: Callable[[str], Awaitable[dict[str, Any] | None]],
    authorize_shared_artifact: Callable[[dict[str, Any], str, str], Awaitable[dict[str, Any]]]
    | None = None,
    compare_and_set_durable_operation: Callable[
        [str, dict[str, Any] | None, dict[str, Any], Mapping[str, dict[str, Any]]],
        Awaitable[dict[str, Any]],
    ],
    seal_durable_output: Callable[[dict[str, Any]], dict[str, Any]],
    secret_publication_sealer: Callable[[], Any],
    browser_allocation: _RuntimeBrowserAllocationAuthority | None = None,
    bootstrap_browser_control: Callable[[str], Awaitable[None]] | None = None,
    browser_control_admission: Callable[
        [str, str], Awaitable[_RuntimeBrowserControlAdmission | None]
    ]
    | None = None,
) -> None:
    """Bind runtime-only durable tool provenance after hooks finish."""

    if type(context) is not ToolContext:
        raise TypeError("Runtime tool invocation authority requires a ToolContext.")
    if bootstrap_browser_control is not None and (
        not callable(bootstrap_browser_control) or browser_allocation is None
    ):
        raise TypeError("Browser control bootstrap requires runtime allocation authority.")
    if browser_control_admission is not None and (
        not callable(browser_control_admission) or browser_allocation is None
    ):
        raise TypeError("Browser control epoch requires runtime allocation authority.")
    if environment_allocation_generation is not None and (
        type(environment_allocation_generation) is not str
        or len(environment_allocation_generation) != 32
        or any(
            character not in "0123456789abcdef" for character in environment_allocation_generation
        )
    ):
        raise ValueError("Runtime allocation generation must be a 32-character hex identity.")
    if not callable(secret_publication_sealer):
        raise TypeError("Runtime secret publication sealer must be callable.")
    if not callable(load_durable_operation):
        raise TypeError("Runtime durable operation loader must be callable.")
    if authorize_shared_artifact is not None and not callable(authorize_shared_artifact):
        raise TypeError("Runtime shared-artifact authorizer must be callable.")
    if not callable(compare_and_set_durable_operation):
        raise TypeError("Runtime durable operation publisher must be callable.")
    if not callable(seal_durable_output):
        raise TypeError("Runtime durable output sealer must be callable.")
    context_id = id(context)
    existing = _RUNTIME_TOOL_INVOCATION_AUTHORITIES.get(context_id)
    if existing is not None and existing[0]() is context:
        raise RuntimeError("Runtime tool invocation authority is already bound.")

    authority = _RuntimeToolInvocationAuthority(
        parent_task_id=parent_task_id,
        parent_run_epoch=parent_run_epoch,
        model_step_id=model_step_id,
        model_attempt_id=model_attempt_id,
        tool_round_id=tool_round_id,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        idempotency_key=idempotency_key,
        effective_arguments_sha256=sha256(
            canonical_durable_json_bytes(effective_arguments, "effective_arguments")
        ).hexdigest(),
        execution_profile_fingerprint=execution_profile_fingerprint,
        environment_allocation_fingerprint=environment_allocation_fingerprint,
        environment_allocation_generation=environment_allocation_generation,
        current_session_lineage=freeze_json_value(
            copy_durable_json_object(
                {} if current_session_lineage is None else current_session_lineage,
                "current_session_lineage",
            )
        ),
        load_durable_operation=load_durable_operation,
        authorize_shared_artifact=(
            _shared_artifact_authority_unavailable
            if authorize_shared_artifact is None
            else authorize_shared_artifact
        ),
        compare_and_set_durable_operation=compare_and_set_durable_operation,
        seal_durable_output=seal_durable_output,
        secret_publication_sealer=secret_publication_sealer,
        browser_allocation=browser_allocation,
        bootstrap_browser_control=bootstrap_browser_control,
        browser_control_admission=browser_control_admission,
    )
    _register_runtime_tool_invocation_authority(context, authority)


def _bind_place_tool_invocation_authority(
    context: ToolContext,
    outer: ToolContext,
    *,
    tool_name: str,
    arguments: dict[str, Any],
    secret_publication_sealer: Callable[[], Any],
) -> None:
    """Name a tool run by ``outer``'s call, without that call's durable or browser rights.

    ``place_fields`` beside the runtime's ``PlaceToolRuns`` says where each field comes from.
    """

    authority = _runtime_tool_invocation_authority(outer)
    if authority is None or context.idempotency_key is None:
        return

    async def unavailable(*_: object) -> Any:
        raise RuntimeError("A tool run in another place has no durable operations.")

    def no_durable_output(_: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("A tool run in another place has no durable operations.")

    _register_runtime_tool_invocation_authority(
        context,
        _RuntimeToolInvocationAuthority(
            parent_task_id=authority.parent_task_id,
            parent_run_epoch=authority.parent_run_epoch,
            model_step_id=authority.model_step_id,
            model_attempt_id=authority.model_attempt_id,
            tool_round_id=authority.tool_round_id,
            tool_call_id=authority.tool_call_id,
            tool_name=tool_name,
            idempotency_key=context.idempotency_key,
            effective_arguments_sha256=sha256(
                canonical_durable_json_bytes(arguments, "effective_arguments")
            ).hexdigest(),
            execution_profile_fingerprint=authority.execution_profile_fingerprint,
            environment_allocation_fingerprint=None,
            environment_allocation_generation=None,
            current_session_lineage=authority.current_session_lineage,
            load_durable_operation=unavailable,
            compare_and_set_durable_operation=unavailable,
            authorize_shared_artifact=_shared_artifact_authority_unavailable,
            seal_durable_output=no_durable_output,
            secret_publication_sealer=secret_publication_sealer,
            browser_allocation=None,
            bootstrap_browser_control=None,
            browser_control_admission=None,
            journals=False,
        ),
    )


def _register_runtime_tool_invocation_authority(
    context: ToolContext, authority: _RuntimeToolInvocationAuthority
) -> None:
    context_id = id(context)

    def discard(expired: ReferenceType[Any]) -> None:
        # Weak-reference callbacks may run during interpreter/module teardown,
        # after module globals have been cleared.  Keep cleanup best-effort and
        # never let that late callback surface as an unraisable exception.
        registry = globals().get("_RUNTIME_TOOL_INVOCATION_AUTHORITIES")
        if not isinstance(registry, dict):
            return
        registered = registry.get(context_id)
        if registered is not None and registered[0] is expired:
            registry.pop(context_id, None)

    context_reference = ref(context, discard)
    _RUNTIME_TOOL_INVOCATION_AUTHORITIES[context_id] = (context_reference, authority)


def _runtime_tool_invocation_authority(
    context: ToolContext,
) -> _RuntimeToolInvocationAuthority | None:
    registered = _RUNTIME_TOOL_INVOCATION_AUTHORITIES.get(id(context))
    if registered is None or registered[0]() is not context:
        return None
    authority = registered[1]
    if type(authority) is not _RuntimeToolInvocationAuthority:
        return None
    return authority


class ToolContext(BaseModel):
    execution_deadline: ExecutionDeadline = Field(
        default_factory=current_execution_deadline,
        exclude_if=lambda boundary: boundary.expires_at is None,
    )

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )

    image_decode_limits: dict[str, int] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    session_id: str
    #: The calling session's labels, as the runtime read them when it started the call.
    #: Tools and policies can label what they write with them; the model can't set them.
    session_labels: dict[str, str] = Field(default_factory=dict)
    agent_name: str | None = None
    environment_name: str | None = None
    causal_budget_id: str | None = None
    workspace_id: str | None = None
    artifact_store_id: str | None = None
    idempotency_key: str | None = None
    workspace: WorkspaceHandle | None = Field(default=None, exclude=True)
    artifact_store: ArtifactStoreHandle | None = Field(default=None, exclude=True)
    runner: RunnerHandle | None = Field(default=None, exclude=True)
    invocation_secret_redactor: Callable[[], Any] | None = Field(default=None, exclude=True)
    invocation_secret_snapshot_provider: Callable[[], Any] | None = Field(
        default=None,
        exclude=True,
    )
    invocation_secret_capture_observer: Callable[[int], None] | None = Field(
        default=None,
        exclude=True,
    )
    vault: VaultHandle | None = Field(default=None, exclude=True)
    proxy: CredentialProxyHandle | None = Field(default=None, exclude=True)
    knowledge_store: KnowledgeStoreHandle | None = Field(default=None, exclude=True)
    knowledge_access_scope: Any = Field(default=None, exclude=True)
    #: The calling session's agent knowledge scopes (an ``AgentKnowledgeLineage``: its own
    #: agent's and those of the agents that started it); the runtime narrows the tool's
    #: knowledge operations to them.
    agent_knowledge_scope: Any = Field(default=None, exclude=True)
    mcp_servers: tuple[Any, ...] = Field(default_factory=tuple, exclude=True)
    #: The largest result this call may return, in the bytes the runtime measures
    #: (``tool_result_payload_bytes``): the tool's enforced ``max_terminal_payload_bytes``,
    #: or the largest terminal result Cayu stores when the tool declares none. ``None``
    #: outside the runtime. ``fit_items`` keeps a list of items inside it.
    max_terminal_payload_bytes: StrictInt | None = Field(default=None, ge=1, exclude=True)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("session_labels", mode="before")
    @classmethod
    def copy_session_labels(cls, value: object) -> dict[str, str]:
        return copy_label_map(value, "session_labels")

    _policy_denials: list[_PolicyDenialSignal] = PrivateAttr(default_factory=list)
    _runtime_workspace_authority: Any = PrivateAttr(default=None)
    _runtime_artifact_store_authority: Any = PrivateAttr(default=None)
    _runtime_causal_budget_limits: tuple[Any, ...] = PrivateAttr(default=())
    _runtime_inference: InferenceInvoker | None = PrivateAttr(default=None)
    _runtime_agents: Any = PrivateAttr(default=None)
    _runtime_tools: Any = PrivateAttr(default=None)
    _runtime_clock: Callable[[], datetime] | None = PrivateAttr(default=None)
    _runtime_knowledge_publication_scope: KnowledgePublicationScope | None = PrivateAttr(
        default=None
    )
    _runtime_session_store_identity: Callable[[], Awaitable[str | None]] | None = PrivateAttr(
        default=None
    )
    #: An ``UnreportedKnowledgeReads`` the runtime binds for a call that has a store.
    _runtime_knowledge_reads: Any = PrivateAttr(default=None)

    def __getattribute__(self, name: str) -> Any:
        if name == "knowledge_store":
            private = object.__getattribute__(self, "__pydantic_private__")
            reads = None if private is None else private.get("_runtime_knowledge_reads")
            if reads is not None:
                reads.reach()
        return super().__getattribute__(name)

    def _bind_runtime_knowledge_reads(self, reads: Any) -> None:
        """Have ``reads.reach()`` called each time the tool takes ``knowledge_store``."""

        if self._runtime_knowledge_reads is not None:
            raise RuntimeError("Runtime knowledge reads are already bound.")
        self._runtime_knowledge_reads = reads

    def reported_knowledge_store(self) -> Any:
        """The knowledge store, for a tool that records every kept revision it shows with
        ``record_knowledge_lookup(..., shown=..., store=...)``, as Cayu's knowledge tools
        do. A tool that takes ``knowledge_store`` instead leaves a ``knowledge.lookup``
        marked ``unreported`` for the call, so a reader of what the session was shown knows
        it may be missing revisions. Overriding a Cayu tool's ``run`` and reading
        ``knowledge_store`` is watched the same way, whatever the tool it extends does."""

        return self.__dict__["knowledge_store"]

    async def _record_knowledge_reads(self) -> None:
        """Record that the tool took the store without recording what it showed, if it did.

        The runtime calls it once the tool's body has ended, so a failure here is the call's.
        """

        if self._runtime_knowledge_reads is not None:
            await self._runtime_knowledge_reads.record(self.__dict__["knowledge_store"])

    @property
    def inference(self) -> InferenceInvoker | None:
        """Optional runtime-owned inference handle, valid only during this tool call."""

        return self._runtime_inference

    @property
    def agents(self) -> AgentRuns | None:
        """Runs the agents this tool names in ``Tool.runs_agents``, during this call.

        ``None`` for a tool that names none, and outside the runtime.
        """

        return self._runtime_agents

    def _bind_runtime_agents(self, agents: AgentRuns) -> None:
        if self._runtime_agents is not None:
            raise RuntimeError("Runtime agent runs are already bound.")
        self._runtime_agents = agents

    @property
    def tools(self) -> ToolRuns | None:
        """Runs the tools this tool names in ``Tool.runs_tools``, during this call.

        ``None`` for a tool that names none, for a tool another tool runs, and outside the
        runtime.
        """

        return self._runtime_tools

    def _bind_runtime_tools(self, tools: ToolRuns) -> None:
        if self._runtime_tools is not None:
            raise RuntimeError("Runtime tool runs are already bound.")
        self._runtime_tools = tools

    def _bind_runtime_clock(self, clock: Callable[[], datetime]) -> None:
        if self._runtime_clock is not None:
            raise RuntimeError("Runtime clock is already bound.")
        self._runtime_clock = clock

    def now(self) -> datetime:
        """The current time in UTC, from the application's clock.

        Use it instead of ``datetime.now()``: an application built with
        ``CayuApp(clock=...)``, such as a scripted eval, then gives a tool the same
        time on every run. Outside the runtime it is the wall clock.
        """

        return datetime.now(UTC) if self._runtime_clock is None else self._runtime_clock()

    def _bind_runtime_session_store_identity(
        self, read: Callable[[], Awaitable[str | None]]
    ) -> None:
        if self._runtime_session_store_identity is not None:
            raise RuntimeError("Runtime session store identity is already bound.")
        self._runtime_session_store_identity = read

    async def session_store_identity(self) -> str | None:
        """The identity of the session store that holds ``session_id``
        (``SessionStore.read_store_identity``), read when asked.

        A session id is unique only in its store, so a tool that hands one to another system
        to find the session again gives both. ``None`` for a store without an identity, and
        outside the runtime.
        """

        read = self._runtime_session_store_identity
        return None if read is None else await read()

    def _bind_runtime_inference(self, inference: InferenceInvoker) -> None:
        if self._runtime_inference is not None:
            raise RuntimeError("Runtime inference handle is already bound.")
        self._runtime_inference = inference

    def _bind_runtime_knowledge_publication_scope(self, scope: KnowledgePublicationScope) -> None:
        if self._runtime_knowledge_publication_scope is not None:
            raise RuntimeError("Runtime knowledge publication scope is already bound.")
        self._runtime_knowledge_publication_scope = scope

    def _bind_runtime_resource_authorities(
        self,
        *,
        workspace: Any,
        artifact_store: Any,
    ) -> None:
        """Attach raw authorities used only by Cayu-owned capture implementations."""

        if self._runtime_workspace_authority is not None:
            raise RuntimeError("Runtime workspace authority is already bound.")
        if self._runtime_artifact_store_authority is not None:
            raise RuntimeError("Runtime artifact-store authority is already bound.")
        self._runtime_workspace_authority = workspace
        self._runtime_artifact_store_authority = artifact_store

    def workspace_reference_binding(self) -> WorkspaceReferenceBinding:
        """Observe the admitted workspace after factory materialization and binding.

        A detached/deserialized context has no live authority and fails closed.
        Public workspace_id and application metadata cannot supply this authority.
        """
        from cayu.workspaces.base import Workspace
        from cayu.workspaces.references import WorkspaceReferenceBindingError

        workspace = self._runtime_workspace_authority
        if self.workspace is None or not isinstance(workspace, Workspace):
            raise WorkspaceReferenceBindingError("workspace_binding_unavailable")
        return workspace.reference_binding()

    def require_workspace_binding(self, binding: WorkspaceReferenceBinding) -> None:
        """Reject a foreign or unavailable binding before consuming its claims."""
        binding.require_match(self.workspace_reference_binding())

    def _bind_runtime_causal_budget_limits(self, limits: tuple[Any, ...]) -> None:
        """Bind request-owned causal limits for Cayu's child-session tools."""

        if type(limits) is not tuple:
            raise TypeError("Runtime causal budget limits must be a tuple.")
        if self._runtime_causal_budget_limits:
            raise RuntimeError("Runtime causal budget limits are already bound.")
        self._runtime_causal_budget_limits = limits

    def _causal_budget_limits_for_builtin(self) -> tuple[Any, ...]:
        """Return parent limits that Cayu-owned child sessions must inherit."""

        return self._runtime_causal_budget_limits

    def _authoritative_workspace_for_builtin(self) -> Any:
        return self._runtime_workspace_authority

    def _authoritative_artifact_store_for_builtin(self) -> Any:
        return self._runtime_artifact_store_authority

    def _record_policy_denial(
        self,
        *,
        source: object,
        denied_by: str,
        decision: str,
        reason: str,
        result: ToolResult,
    ) -> None:
        """Record trusted control metadata without changing the public ToolResult contract."""

        if type(result) is not ToolResult:
            raise TypeError("Policy denial results must be ToolResult instances.")
        self._policy_denials.append(
            _PolicyDenialSignal(
                source=source,
                denied_by=require_clean_nonblank(denied_by, "denied_by"),
                decision=require_clean_nonblank(decision, "decision"),
                reason=require_nonblank(reason, "reason"),
                result=result,
            )
        )

    def _policy_denial_for(self, source: object) -> _PolicyDenialSignal | None:
        for denial in reversed(self._policy_denials):
            if denial.source is source:
                return denial
        return None

    def _discard_policy_denials_for(self, source: object) -> None:
        self._policy_denials[:] = [
            denial for denial in self._policy_denials if denial.source is not source
        ]

    @field_validator("metadata", mode="before")
    @classmethod
    def copy_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        return copy_durable_metadata(value, "metadata")

    @field_validator("session_id")
    @classmethod
    def validate_nonblank_session_id(cls, value: str, info) -> str:
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator(
        "agent_name",
        "environment_name",
        "causal_budget_id",
        "workspace_id",
        "artifact_store_id",
        "idempotency_key",
    )
    @classmethod
    def validate_optional_nonblank_ids(
        cls,
        value: str | None,
        info,
    ) -> str | None:
        if value is None:
            return None
        return require_durable_clean_nonblank(value, info.field_name)

    @field_validator("mcp_servers", mode="before")
    @classmethod
    def copy_mcp_servers(cls, value):
        if value is None:
            return ()
        if isinstance(value, str | bytes):
            raise TypeError("mcp_servers must be an iterable.")
        try:
            return tuple(value)
        except TypeError as exc:
            raise TypeError("mcp_servers must be an iterable.") from exc


class Tool(ABC):
    """Base class for Cayu's native Python tools.

    Subclasses declare a ``ToolSpec`` and implement ``run`` with ``async def``.
    Registration validates both contracts before a session can execute the tool.

    A native tool runs inside the trusted Cayu application process. Tool policy
    authorizes model-requested calls; it does not sandbox the Python implementation.
    Put model-authored or otherwise untrusted code behind an admitted runner or an
    independently governed external tool boundary.
    """

    spec: ToolSpec
    #: The connection slots the tool calls through, which registering it with an agent declares
    #: for the application (``cayu.connections.ConnectionSlot``); a connector toolkit sets them.
    connection_slots: tuple[ConnectionSlot, ...] = ()
    #: Why a person approves each call before it runs: a reason, or a function of the call's
    #: arguments answering one. Registering the tool with an agent puts it under the agent's
    #: tool policy as an ``ApprovalFloorToolPolicy``; None asks for no approval of its own.
    #: Provisional.
    approval_reason: str | Callable[[Mapping[str, Any]], str] | None = None
    #: The registered agents this tool may run during a call, through ``ctx.agents``
    #: (``cayu.tools.AgentRuns``). Empty, the default, binds no handle.
    runs_agents: tuple[str, ...] = ()
    #: The tools this tool may run during a call in a workspace it built, through ``ctx.tools``
    #: (``cayu.tools.ToolRuns``). Empty, the default, binds no handle.
    runs_tools: tuple[Tool, ...] = ()
    #: Whether another tool may run this one in a ``ToolPlace``. True promises that it works
    #: only through its arguments, ``ctx.workspace``, ``ctx.runner`` and the call's own
    #: stores, and keeps nothing about the session's own workspace between calls.
    runs_in_place: bool = False
    #: Whether a call may wait in a session of its own while its conversation goes on
    #: (``ToolPolicyDecision.HOLD``). True promises that the call means the same there: it works
    #: only through its arguments, its connections and what the application gives every session
    #: of the agent, and doesn't use the conversation's workspace, runner, artifacts, id or
    #: metadata. A held call of any other tool asks for an approval in the conversation.
    runs_in_any_session: bool = False
    #: How Cayu settles an ``EXTERNAL`` call of this tool whose outcome was left unknown
    #: (``cayu.runtime.ToolEffectReconciliationRegistration``). Registering the tool with an agent
    #: registers it, unless ``tool_effect_reconcilers`` names one for the tool; a connector
    #: toolkit sets it. None, the default, registers none.
    tool_effect_reconciler: ToolEffectReconciliationRegistration | None = None
    #: Whether the tool's results carry content that someone outside the application could
    #: have written (a web page, a search result, a message, an issue), which can steer the
    #: model. ``cayu check`` reports such a source that no ``TaintAwareToolPolicy`` takes as a
    #: taint source protecting the agent's external-effect tools
    #: (``UNTRUSTED_SOURCE_UNTAINTED``). A declaration about the tool, not a policy decision.
    untrusted_content_source: bool = False
    #: Called with the application once an agent is registered with the tool, so a connector
    #: toolkit can add what its tool relies on, such as a default handler of its slot's events.
    #: It may be called for several agents. None, the default, does nothing.
    on_registered: Callable[[CayuApp], None] | None = None

    def __init__(self, spec: ToolSpec | None = None) -> None:
        if spec is not None:
            self.spec = spec
        else:
            class_spec = getattr(type(self), "spec", None)
            if isinstance(class_spec, ToolSpec):
                # ToolSpec is frozen and deeply immutable; instances can share
                # the class-level spec without copying.
                self.spec = class_spec
        self._validate_spec()

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity | None:
        """Return the stable behavior declaration frozen with this tool's spec."""

        return self.spec.execution_profile_identity

    def _policy_argument_sets(self, arguments: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        """Argument views which must all pass policy before this call executes.

        Built-in batching tools retain the complete call and project each
        target into the single-target fields understood by existing policies.
        """
        return (arguments,)

    def _argument_error(self, arguments: dict[str, Any]) -> str | None:
        """Why a call that satisfies the input schema is still invalid, or ``None``.

        For a rule of the tool's configuration between several arguments, which providers
        accept no top-level schema keyword for. Such a call is denied as a schema violation
        is: before the tool policy, so nobody is asked to approve it. The text reaches the
        model and must not quote an argument.
        """
        return None

    @property
    def _publish_arguments(self) -> bool:
        """Whether terminal events may publish redacted invocation arguments."""

        return True

    @property
    def runner_stop_settles_call(self) -> bool:
        """Whether the runner's confirmed stop settles a call the run's time limit cut off.

        ``True`` only for a tool whose one effect, while it is cancelled, is the
        ``ctx.runner`` command it waits on, as for ``exec_command``. When the
        run's time limit cuts such a call off and the runner's cleanup receipts
        confirm the command stopped, the call ends as an ordinary timed-out
        failure. Otherwise a cut-off call with an effect has an unknown outcome.
        """

        return False

    @property
    def retain_arguments_for_model(self) -> bool:
        """Retain bounded redacted original inputs privately for the same profile.

        Independent of audit publication; oversized and compacted-away inputs
        may be omitted. This does not grant knowledge read or activation rights.
        """
        return False

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def schema(self) -> dict[str, Any]:
        # `input_schema` already materializes a fresh mutable dict from the
        # frozen storage; wrapping it in another copy would be redundant.
        return self.spec.input_schema

    def _validate_spec(self) -> None:
        spec = getattr(self, "spec", None)
        if not isinstance(spec, ToolSpec):
            raise TypeError(
                f"{self.__class__.__name__} must define `spec = ToolSpec(...)` "
                "or pass a ToolSpec to Tool.__init__()."
            )
        if not spec.name.strip():
            raise ValueError("Tool spec name cannot be blank.")

    @abstractmethod
    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        """Execute a tool call asynchronously and return a ``ToolResult``."""

    async def planned_runs(self, args: dict[str, Any]) -> Sequence[PlannedToolRun]:
        """Name the runs of ``runs_tools`` a call with ``args`` will make, before it starts.

        Name them when one may need a person's approval. The whole call then waits as one
        approval that shows them, and after it those runs go through. Cayu asks before
        anyone else is asked, with a copy of the validated arguments, and again before an
        approved call starts: compute from ``args`` alone, so that the answer is the same.
        If it raises, takes longer than a call may take, or names a run this tool can't make,
        the call is refused. A run that is not named here can't ask for approval.
        """

        return ()

    def stand_in(self, arguments: Mapping[str, Any]) -> ToolResult | None:
        """Answer a call in a fork that simulates this tool, or ``None`` for the fixed answer.

        A fork controller's fork may hold this tool as simulated: the call is
        recorded and never runs. When the host trusts this tool's stand-in
        (``ForkController.stand_in_tools``), Cayu calls this with a copy of the
        call's validated arguments, and the model is given what it returns as
        the call's result; ``None`` gives Cayu's fixed "recorded and not carried
        out" result. It must never call ``run`` or the tool's client, must
        compute only from ``arguments``, quickly, and must not change the
        tool's state: it runs on its own thread, alongside the same tool
        object's other calls. Cayu runs it off the event loop under the call's
        time limit and treats a raise, an overrun, an awaitable or any other
        return as a failed simulated call. Cayu can't stop it from reaching the
        network or credentials: the host's trust is the only guard.
        """

        return None


def tool_pauses_session(tool: object) -> bool:
    """Whether a tool pauses its session and is continued without its caller.

    Such a tool (``ask_user``, ``sleep_until``) declares ``pauses_session``: its
    session parks, and a person's answer or a timer's wake continues it later.
    The runtime pauses a round on exactly these; a fork controller's
    ``host_tool_rule`` never admits one.
    """

    return bool(getattr(tool, "pauses_session", False))
