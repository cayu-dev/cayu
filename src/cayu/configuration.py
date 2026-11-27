"""Cohesive application-owned defaults for the Cayu agent framework.

This module contains the small public configuration surface that callers may
reasonably tune for an application. Protocol constants, durable schema
versions, and internal safety bounds remain owned by their feature modules.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from cayu._eval_limits import EVAL_SUITE_MAX_CONCURRENCY
from cayu._validation import MAX_DURABLE_JSON_INTEGER
from cayu.artifacts.attachments import (
    DEFAULT_MAX_FILE_ATTACHMENT_BYTES,
    DEFAULT_MAX_FILE_ATTACHMENTS_PER_REQUEST,
    DEFAULT_MAX_TOTAL_FILE_ATTACHMENT_BYTES,
)
from cayu.budgets.run_limits import RunLimits
from cayu.context.thinking import ThinkingConfig
from cayu.providers.retry_policy import RetryPolicy, copy_retry_policy
from cayu.sessions.cleanup import (
    RecoveryCleanupPolicy,
    copy_recovery_cleanup_policy,
)
from cayu.tools.terminal_publication import (
    TOOL_ROUND_ADMISSION_TIMEOUT_SECONDS,
    TOOL_TERMINAL_STAGED_CAPACITY_BYTES,
)

DEFAULT_MAX_STEPS = 1000
# Keep step allowances exact across durable JSON and JavaScript API clients.
MAX_STEPS = 2**53 - 1
DEFAULT_MAX_PARALLEL_TOOL_CALLS = 4
DEFAULT_MAX_ENVIRONMENT_LIFECYCLE_OWNERS = 256

# "managed": a value set in Cayu Cloud (see cayu.managed_settings) replaced the code default.
CayuConfigSource = Literal["framework", "application", "managed", "explicit"]


_CONFIG_MODEL = ConfigDict(
    extra="forbid",
    frozen=True,
    hide_input_in_errors=True,
    validate_default=True,
)


class _FrozenRunLimits(RunLimits):
    """The immutable representation reachable through application config."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


def _copy_thinking_config(config: ThinkingConfig | None) -> ThinkingConfig | None:
    if config is None:
        return None
    return ThinkingConfig.model_validate(config.model_dump(mode="python", warnings=False))


def _ceiling_value() -> Any:
    return Field(default=None, ge=1, le=MAX_DURABLE_JSON_INTEGER)


class RunCeiling(BaseModel):
    """The most any run, resume or dispatch may use, whatever its request asks for.

    Each field caps the request's value (or the default that fills it); a
    request that sets no limit, or a higher one, gets the ceiling. None leaves
    that value uncapped.
    """

    model_config = _CONFIG_MODEL

    max_steps: StrictInt | None = Field(default=None, ge=1, le=MAX_STEPS)
    max_input_tokens: StrictInt | None = _ceiling_value()
    max_output_tokens: StrictInt | None = _ceiling_value()
    max_total_tokens: StrictInt | None = _ceiling_value()
    max_tool_calls: StrictInt | None = _ceiling_value()
    max_elapsed_seconds: StrictInt | None = _ceiling_value()


class RunDefaults(BaseModel):
    """Defaults applied when one run or resume request omits an override."""

    model_config = _CONFIG_MODEL

    max_steps: StrictInt | None = Field(default=DEFAULT_MAX_STEPS, ge=1, le=MAX_STEPS)
    limits: RunLimits = Field(default_factory=RunLimits)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    thinking: ThinkingConfig | None = None
    # Left out of dumps while empty, so configs without a ceiling serialize as before.
    ceiling: RunCeiling = Field(
        default_factory=RunCeiling, exclude_if=lambda value: value == RunCeiling()
    )

    @field_validator("limits", mode="after")
    @classmethod
    def detach_limits(cls, value: RunLimits) -> RunLimits:
        # RunLimits remains mutable for request-building compatibility. Freeze a
        # detached subtype here so the CayuConfig object graph is immutable.
        return _FrozenRunLimits.model_validate(value.model_dump(mode="python", warnings=False))

    @field_validator("retry_policy", mode="after")
    @classmethod
    def detach_retry_policy(cls, value: RetryPolicy) -> RetryPolicy:
        return copy_retry_policy(value)

    @field_validator("thinking", mode="after")
    @classmethod
    def detach_thinking(cls, value: ThinkingConfig | None) -> ThinkingConfig | None:
        return _copy_thinking_config(value)

    def copy_limits(self) -> RunLimits:
        """Return ordinary mutable request limits detached from this config."""

        return RunLimits.model_validate(self.limits.model_dump(mode="python", warnings=False))


class ToolExecutionConfig(BaseModel):
    """Application-wide attachment and tool-execution defaults."""

    model_config = _CONFIG_MODEL

    max_file_attachment_bytes: StrictInt = Field(
        default=DEFAULT_MAX_FILE_ATTACHMENT_BYTES,
        ge=1,
    )
    max_total_file_attachment_bytes: StrictInt = Field(
        default=DEFAULT_MAX_TOTAL_FILE_ATTACHMENT_BYTES,
        ge=1,
    )
    max_file_attachments_per_request: StrictInt = Field(
        default=DEFAULT_MAX_FILE_ATTACHMENTS_PER_REQUEST,
        ge=1,
    )
    image_max_frame_bytes: StrictInt = Field(default=64 * 1024 * 1024, ge=1)
    image_max_total_bytes: StrictInt = Field(default=256 * 1024 * 1024, ge=1)
    image_max_frames: StrictInt = Field(default=1024, ge=1)
    tool_timeout_seconds: float | None = None
    max_parallel_tool_calls: StrictInt = Field(
        default=DEFAULT_MAX_PARALLEL_TOOL_CALLS,
        ge=1,
    )
    # Terminal results staged by deferred tool rounds, shared by every session
    # in the application. A round reserves its tools' declared result bounds
    # before any tool runs and waits while the reservation does not fit.
    tool_terminal_staged_capacity_bytes: StrictInt = Field(
        default=TOOL_TERMINAL_STAGED_CAPACITY_BYTES,
        ge=1,
    )
    # How long such a round waits for that capacity before failing without
    # running a tool. None waits until capacity is released.
    tool_round_admission_timeout_seconds: float | None = TOOL_ROUND_ADMISSION_TIMEOUT_SECONDS

    @field_validator("tool_timeout_seconds", "tool_round_admission_timeout_seconds", mode="before")
    @classmethod
    def validate_tool_timeout_seconds(cls, value: Any, info: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{info.field_name} must be a number.")
        resolved = float(value)
        if not isfinite(resolved) or resolved <= 0:
            raise ValueError(f"{info.field_name} must be a finite positive number.")
        return resolved


class EvalConfig(BaseModel):
    """Defaults for new evaluation runs without an explicit suite policy."""

    model_config = _CONFIG_MODEL

    max_concurrency: StrictInt = Field(default=1, ge=1, le=EVAL_SUITE_MAX_CONCURRENCY)


class OperationsConfig(BaseModel):
    """Application-wide bounds for Runtime-owned operational work."""

    model_config = _CONFIG_MODEL

    max_environment_lifecycle_owners: StrictInt = Field(
        default=DEFAULT_MAX_ENVIRONMENT_LIFECYCLE_OWNERS,
        ge=1,
    )
    recovery_cleanup_policy: RecoveryCleanupPolicy = Field(
        default_factory=RecoveryCleanupPolicy,
    )

    @field_validator("recovery_cleanup_policy", mode="after")
    @classmethod
    def detach_recovery_cleanup_policy(
        cls,
        value: RecoveryCleanupPolicy,
    ) -> RecoveryCleanupPolicy:
        return copy_recovery_cleanup_policy(value)


class CayuConfig(BaseModel):
    """Small, immutable root configuration for one :class:`CayuApp`."""

    model_config = _CONFIG_MODEL

    run: RunDefaults = Field(default_factory=RunDefaults)
    tool_execution: ToolExecutionConfig = Field(default_factory=ToolExecutionConfig)
    operations: OperationsConfig = Field(default_factory=OperationsConfig)
    evals: EvalConfig = Field(default_factory=EvalConfig)

    @field_validator("run", mode="after")
    @classmethod
    def detach_run_defaults(cls, value: RunDefaults) -> RunDefaults:
        return RunDefaults.model_validate(
            {field_name: getattr(value, field_name) for field_name in value.model_fields_set}
        )

    @field_validator("tool_execution", mode="after")
    @classmethod
    def detach_tool_execution_config(
        cls,
        value: ToolExecutionConfig,
    ) -> ToolExecutionConfig:
        return ToolExecutionConfig.model_validate(
            {field_name: getattr(value, field_name) for field_name in value.model_fields_set}
        )

    @field_validator("evals", mode="after")
    @classmethod
    def detach_evals(cls, value: EvalConfig) -> EvalConfig:
        return EvalConfig.model_validate(
            {field_name: getattr(value, field_name) for field_name in value.model_fields_set}
        )

    @field_validator("operations", mode="after")
    @classmethod
    def detach_operations_config(cls, value: OperationsConfig) -> OperationsConfig:
        return OperationsConfig.model_validate(
            {field_name: getattr(value, field_name) for field_name in value.model_fields_set}
        )


# The type that owns each configurable field, by its path in CayuConfig.
CAYU_CONFIG_FIELD_OWNERS = {
    "evals.max_concurrency": "cayu.configuration.EvalConfig",
    "run.max_steps": "cayu.configuration.RunDefaults",
    "run.limits": "cayu.runtime.stop_policy.RunLimits",
    "run.retry_policy": "cayu.providers.retry_policy.RetryPolicy",
    "run.thinking": "cayu.context.thinking.ThinkingConfig",
    "run.ceiling": "cayu.configuration.RunCeiling",
    "tool_execution.max_file_attachment_bytes": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.max_total_file_attachment_bytes": ("cayu.configuration.ToolExecutionConfig"),
    "tool_execution.max_file_attachments_per_request": ("cayu.configuration.ToolExecutionConfig"),
    "tool_execution.image_max_frame_bytes": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.image_max_total_bytes": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.image_max_frames": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.tool_timeout_seconds": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.max_parallel_tool_calls": "cayu.configuration.ToolExecutionConfig",
    "tool_execution.tool_terminal_staged_capacity_bytes": (
        "cayu.configuration.ToolExecutionConfig"
    ),
    "tool_execution.tool_round_admission_timeout_seconds": (
        "cayu.configuration.ToolExecutionConfig"
    ),
    "operations.max_environment_lifecycle_owners": "cayu.configuration.OperationsConfig",
    "operations.recovery_cleanup_policy": ("cayu.sessions.cleanup.RecoveryCleanupPolicy"),
}


def copy_cayu_config(config: CayuConfig | None) -> CayuConfig:
    """Return a detached, validated application configuration."""

    if config is None:
        return CayuConfig()
    if type(config) is not CayuConfig:
        raise TypeError("config must be a CayuConfig.")
    return CayuConfig.model_validate(cayu_config_data(config))


def cayu_config_data(config: CayuConfig) -> dict[str, Any]:
    """Dump `config` to rebuild it, leaving out retry fields the code didn't set.

    A rebuilt `RetryPolicy` then still works out a retry time budget the code
    didn't choose from its attempts and delays, as the original did.
    """

    data = config.model_dump(mode="python", warnings=False)
    data["run"]["retry_policy"] = config.run.retry_policy.model_dump(
        mode="python", exclude_unset=True
    )
    return data
