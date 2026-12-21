"""Execution profiles pin what shapes the model's context and what a tool does,
not how fast or how often something runs."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from cayu.context.base import ModelCompactor, PromptCacheCompactor
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.lifecycle import (
    _LIFECYCLE_IDENTITY_FIELDS,
    _LIFECYCLE_OPERATIONAL_FIELDS,
    EnvironmentLifecyclePhase,
    EnvironmentLifecyclePolicy,
)
from cayu.providers.anthropic import AnthropicProvider
from cayu.providers.bedrock import BedrockProvider
from cayu.providers.chat_completions import ChatCompletionsProvider
from cayu.providers.deadlines import ProviderStreamDeadlines
from cayu.providers.gateway import GatewayProvider
from cayu.providers.openai import OpenAIProvider
from cayu.providers.retry_policy import RetryPolicy
from cayu.runners.docker import DockerRunner
from cayu.runners.local import LocalRunner
from cayu.runtime import _execution_profile_admission as admission
from cayu.runtime._runtime_records import RegisteredEnvironment, RegisteredProvider
from cayu.tools.browser import ScreenshotPageTool
from cayu.tools.commands import ExecCommandTool
from cayu.tools.search import SearchTextTool
from cayu.tools.web import WebFetchTool
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces.checkpoints import (
    _CHECKPOINT_IDENTITY_FIELDS,
    _CHECKPOINT_OPERATIONAL_FIELDS,
    WorkspaceCheckpointPolicy,
)

_DEADLINES = ProviderStreamDeadlines(
    transport_idle_timeout_s=11,
    protocol_idle_timeout_s=12,
    semantic_progress_timeout_s=13,
    absolute_stream_timeout_s=14,
    max_concurrent_streams=3,
)
# Each built-in provider: how to build it, the operational settings that must
# leave its identity alone, and a behaviour setting that must change it.
_PROVIDERS: dict[str, tuple[Any, dict[str, Any], dict[str, Any]]] = {
    "openai": (
        lambda **kw: OpenAIProvider(api_key="test-key", **kw),
        {"timeout_s": 5.0, "stream_deadlines": _DEADLINES},
        {"base_url": "https://models.example.com/v1"},
    ),
    "anthropic": (
        lambda **kw: AnthropicProvider(api_key="test-key", **kw),
        {"timeout_s": 5.0, "stream_deadlines": _DEADLINES},
        {"max_tokens": 1024},
    ),
    "chat_completions": (
        lambda **kw: ChatCompletionsProvider(api_key="test-key", **kw),
        {"timeout_s": 5.0, "stream_deadlines": _DEADLINES, "api_key_env": "OTHER_API_KEY"},
        {"base_url": "https://models.example.com/v1"},
    ),
    "gateway": (
        lambda **kw: GatewayProvider(
            api_key="test-key", **{"base_url": "https://gateway-a.example.com/v1", **kw}
        ),
        {
            "timeout_s": 5.0,
            "stream_deadlines": _DEADLINES,
            "base_url": "https://gateway-b.example.com/v1",
            "prompt_cache_key": True,
        },
        {},
    ),
    "bedrock": (
        lambda **kw: BedrockProvider(**{"region_name": "us-east-1", **kw}),
        {"stream_deadlines": _DEADLINES, "stream_close_timeout_s": 2.0, "profile_name": "ops"},
        {"region_name": "us-west-2"},
    ),
}


def _adapter(provider: object) -> dict[str, Any]:
    material, _, _ = admission._provider_adapter_material(
        registered_provider=RegisteredProvider(name="model", provider=provider),  # type: ignore[arg-type]
        provider_name="model",
        runtime_version="test-runtime",
        process_identity="test-process",
        redactor=SecretRedactor(),
    )
    return material


def _changed(value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int | float):
        return value + 1
    if value is None:
        return 30.0
    if isinstance(value, tuple):
        return value[:-1]
    raise AssertionError(f"no change defined for {value!r}")


@pytest.mark.parametrize("name", sorted(_PROVIDERS))
def test_provider_operational_settings_leave_the_adapter_identity_alone(name: str) -> None:
    build, operational, behaviour = _PROVIDERS[name]
    baseline = _adapter(build())
    assert admission._cayu_provider_material(build()) is not None
    for field, value in operational.items():
        assert _adapter(build(**{field: value})) == baseline, field
    for field, value in behaviour.items():
        assert _adapter(build(**{field: value})) != baseline, field


@pytest.mark.parametrize("field", [f.name for f in dataclasses.fields(ProviderStreamDeadlines)])
def test_every_stream_deadline_is_operational(field: str) -> None:
    deadlines = ProviderStreamDeadlines()
    value = getattr(deadlines, field)
    # The stream capacity is unset by default and takes a whole number when set.
    new_value = 30 if field == "max_concurrent_streams" and value is None else _changed(value)
    changed = dataclasses.replace(deadlines, **{field: new_value})
    assert _adapter(OpenAIProvider(api_key="test-key", stream_deadlines=changed)) == _adapter(
        OpenAIProvider(api_key="test-key", stream_deadlines=deadlines)
    )


def _compactors(**kw: Any) -> list[object]:
    provider = OpenAIProvider(api_key="test-key", **kw.pop("provider", {}))
    return [
        ModelCompactor(provider=provider, model="summary-model", **kw),
        PromptCacheCompactor(provider=provider, **kw),
    ]


def _compaction(compactor: object) -> dict[str, Any] | None:
    return admission._cayu_compactor_material(
        compactor, behavior_identities={}, process_identity="test-process"
    )


@pytest.mark.parametrize("field", sorted(RetryPolicy.model_fields))
def test_every_compactor_retry_setting_is_operational(field: str) -> None:
    policy = RetryPolicy()
    changed = policy.model_copy(update={field: _changed(getattr(policy, field))})
    RetryPolicy.model_validate(changed.model_dump())
    for baseline, retried in zip(
        _compactors(retry_policy=policy), _compactors(retry_policy=changed), strict=True
    ):
        assert _compaction(retried) == _compaction(baseline)


def test_compaction_identity_keeps_what_shapes_the_summary() -> None:
    baseline = [_compaction(item) for item in _compactors()]
    transport = [
        _compaction(item)
        for item in _compactors(provider={"timeout_s": 5.0, "stream_deadlines": _DEADLINES})
    ]
    assert transport == baseline
    model = baseline[0]
    provider = OpenAIProvider(api_key="test-key")
    for setting in ({"max_input_chars": 50_000}, {"max_hierarchy_calls": 8}, {"model": "other"}):
        changed = ModelCompactor(provider=provider, **{"model": "summary-model", **setting})
        assert _compaction(changed) != model, setting


def test_every_environment_policy_setting_is_either_identity_or_operational() -> None:
    for policy_type, identity, operational in (
        (EnvironmentLifecyclePolicy, _LIFECYCLE_IDENTITY_FIELDS, _LIFECYCLE_OPERATIONAL_FIELDS),
        (WorkspaceCheckpointPolicy, _CHECKPOINT_IDENTITY_FIELDS, _CHECKPOINT_OPERATIONAL_FIELDS),
    ):
        assert not identity & operational
        assert set(policy_type.model_fields) == identity | operational


def _environment(environment: Environment, **spec: Any) -> dict[str, Any]:
    material, _, _ = admission._environment_identity_material(
        registered_environment=RegisteredEnvironment(
            spec=EnvironmentSpec(name="workspace", **spec), environment=environment
        ),
        execution_requirements={},
        runtime_version="test-runtime",
        process_identity="test-process",
        redactor=SecretRedactor(),
    )
    return material


def test_environment_identity_leaves_out_lifecycle_and_checkpoint_bounds() -> None:
    environment = Environment(EnvironmentSpec(name="workspace"))
    without_lifecycle = _environment(environment)
    lifecycle = {
        "lifecycle_timeout_seconds": 30.0,
        "phase_timeout_seconds": {EnvironmentLifecyclePhase.TRANSFER: 5.0},
        "progress_min_interval_seconds": 2.0,
        "max_progress_events": 64,
    }
    assert set(lifecycle) == _LIFECYCLE_OPERATIONAL_FIELDS
    for field, value in lifecycle.items():
        tuned = EnvironmentLifecyclePolicy(**{field: value})
        assert _environment(environment, lifecycle_policy=tuned) == without_lifecycle, field

    checkpoints = _environment(environment, workspace_checkpoint_policy=WorkspaceCheckpointPolicy())
    assert checkpoints != without_lifecycle
    bounds = {
        "timeout_seconds": 30,
        "max_paths": 10,
        "max_file_bytes": 1024,
        "max_total_bytes": 4096,
        "max_manifest_bytes": 2048,
    }
    assert set(bounds) == _CHECKPOINT_OPERATIONAL_FIELDS
    for field, value in bounds.items():
        tuned_checkpoints = WorkspaceCheckpointPolicy(**{field: value})
        assert (
            _environment(environment, workspace_checkpoint_policy=tuned_checkpoints) == checkpoints
        ), field
    restore = WorkspaceCheckpointPolicy(allocation_replacement="restore")
    assert _environment(environment, workspace_checkpoint_policy=restore) != checkpoints


def test_runner_identity_leaves_out_host_paths_and_cancel_waits(tmp_path: Path) -> None:
    def docker(**kw: Any) -> dict[str, Any] | None:
        return admission._cayu_runner_material(
            DockerRunner(name="box", image="python:3.12-slim", **kw)
        )

    baseline = docker(docker_path="/usr/bin/docker")
    assert baseline is not None
    assert docker(docker_path="/opt/docker/bin/docker", cancel_timeout_s=1.0) == baseline
    assert docker(docker_path="/usr/bin/docker", default_cwd="/src") != baseline

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    local = admission._cayu_runner_material(LocalRunner(root=first))
    assert local is not None
    assert admission._cayu_runner_material(LocalRunner(root=second)) == local


@pytest.mark.parametrize(
    ("build", "field", "value"),
    [
        (SearchTextTool, "timeout_s", 5),
        (WebFetchTool, "timeout_seconds", 5.0),
        (ExecCommandTool, "default_timeout_seconds", 5),
        (ScreenshotPageTool, "timeout_seconds", 5.0),
    ],
)
def test_tool_timeouts_are_pinned_only_when_set(build: Any, field: str, value: Any) -> None:
    default = admission._cayu_tool_material(build())
    assert default is not None and field not in default
    tuned = admission._cayu_tool_material(build(**{field: value}))
    assert tuned == {**default, field: value}
