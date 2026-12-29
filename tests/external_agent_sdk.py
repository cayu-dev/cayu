"""Import guards for optional external-agent SDKs."""

from __future__ import annotations

import importlib
import os
from types import ModuleType

import pytest

REQUIRE_CODEX_SDK_ENV = "CAYU_REQUIRE_CODEX_SDK"
_CODEX_SDK_MODULE = "openai_codex.client"
_REQUIRE_CLAUDE_SDK_ENV = "CAYU_REQUIRE_CLAUDE_AGENT_SDK"
_CLAUDE_SDK_MODULE = "claude_agent_sdk"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def codex_sdk_required() -> bool:
    return os.environ.get(REQUIRE_CODEX_SDK_ENV, "").strip().lower() in _TRUTHY_ENV_VALUES


def require_or_skip_codex_sdk(module_name: str = _CODEX_SDK_MODULE) -> ModuleType:
    """Import the Codex SDK, failing instead of skipping when CI requires it."""

    if codex_sdk_required():
        return importlib.import_module(module_name)
    return pytest.importorskip(module_name)


def require_or_skip_vendor_sdk(vendor: str) -> ModuleType:
    """Import the requested external-agent vendor SDK or skip when optional."""

    if vendor == "codex":
        return require_or_skip_codex_sdk()
    if vendor == "claude":
        if os.environ.get(_REQUIRE_CLAUDE_SDK_ENV, "").strip().lower() in _TRUTHY_ENV_VALUES:
            return importlib.import_module(_CLAUDE_SDK_MODULE)
        return pytest.importorskip(_CLAUDE_SDK_MODULE)
    raise ValueError(f"unknown external agent vendor: {vendor!r}")
