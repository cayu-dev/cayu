"""Resolve application run controls without changing explicit-field authority."""

from __future__ import annotations

from typing import TypeVar

from cayu.budgets.run_limits import RunLimits
from cayu.configuration import CayuConfig, CayuConfigSource, RunCeiling
from cayu.providers.retry_policy import copy_retry_policy
from cayu.sessions.invocation import SessionExecutionSource
from cayu.sessions.records import Session
from cayu.sessions.requests import ResumeRequest, RunRequest
from cayu.tasks.dispatch import DispatchRequest

_RunConfigurationRequest = TypeVar(
    "_RunConfigurationRequest", RunRequest, ResumeRequest, DispatchRequest
)


def with_resolved_retry_policy(request: RunRequest, config: CayuConfig) -> RunRequest:
    """Fill an omitted retry policy from ``config`` without marking it explicit."""

    if request.retry_policy is not None:
        return request
    fields_set = set(request.model_fields_set)
    resolved = request.model_copy(
        update={"retry_policy": copy_retry_policy(config.run.retry_policy)}
    )
    object.__setattr__(resolved, "__pydantic_fields_set__", fields_set)
    return resolved


def _capped(value: int | None, ceiling: int | None) -> int | None:
    if ceiling is None:
        return value
    return ceiling if value is None else min(value, ceiling)


def ceiled_run_controls(
    max_steps: int | None, limits: RunLimits, ceiling: RunCeiling
) -> tuple[int | None, RunLimits]:
    """``max_steps`` and ``limits`` lowered to ``ceiling``; no limit becomes the ceiling."""

    capped = {
        name: _capped(getattr(limits, name), getattr(ceiling, name))
        for name in RunCeiling.model_fields
        if name != "max_steps"
    }
    if any(getattr(limits, name) != value for name, value in capped.items()):
        limits = limits.model_copy(update=capped)
    return _capped(max_steps, ceiling.max_steps), limits


def with_run_ceiling(
    request: _RunConfigurationRequest, ceiling: RunCeiling
) -> _RunConfigurationRequest:
    """Lower a resolved request's ``max_steps`` and ``limits`` to ``ceiling``."""

    max_steps, limits = ceiled_run_controls(request.max_steps, request.limits, ceiling)
    if max_steps == request.max_steps and limits is request.limits:
        return request
    resolved = request.model_copy(update={"max_steps": max_steps, "limits": limits})
    object.__setattr__(resolved, "__pydantic_fields_set__", set(request.model_fields_set))
    return resolved


def with_application_run_defaults(
    request: _RunConfigurationRequest,
    config: CayuConfig,
    max_steps_source: CayuConfigSource,
    session: Session | None = None,
    *,
    freeze_retry_policy: bool = False,
) -> _RunConfigurationRequest:
    """Resolve omitted run controls once before admission or dispatch.

    The config's ``run.ceiling`` then caps the result, explicit values included.
    """

    updates: dict[str, object] = {}
    fields_set = request.model_fields_set
    max_steps, limits = request.max_steps, request.limits
    if "max_steps" not in fields_set:
        max_steps = (
            None
            if max_steps_source == "framework"
            and (
                (type(request) is RunRequest and request.task_id is not None)
                or (
                    session is not None and session.invocation.source is SessionExecutionSource.TASK
                )
            )
            else config.run.max_steps
        )
    if "limits" not in fields_set:
        limits = config.run.copy_limits()
    max_steps, limits = ceiled_run_controls(max_steps, limits, config.run.ceiling)
    if "max_steps" not in fields_set or max_steps != request.max_steps:
        updates["max_steps"] = max_steps
    if limits is not request.limits:
        updates["limits"] = limits
    if freeze_retry_policy and type(request) is RunRequest and request.retry_policy is None:
        # The application's config can change between a new run's preparation and
        # execution (Cayu Cloud's managed settings), so resolve its retry policy once
        # here. Resumes and dispatches keep None and inherit as before.
        updates["retry_policy"] = copy_retry_policy(config.run.retry_policy)
    if not updates:
        return request
    # Loop policies and other request collaborators can hold runtime
    # objects that are intentionally not deepcopy-safe. The resolved
    # configuration values above are already detached copies. Preserve the
    # caller's explicit-field set so durable continuation can distinguish
    # an inherited value from an explicit override.
    resolved = request.model_copy(update=updates)
    object.__setattr__(resolved, "__pydantic_fields_set__", set(fields_set))
    return resolved
