"""The runtime-owned record of the tools a controller's fork holds as simulated.

A fork controller enrolled with ``simulate_host_tools`` may give its forks tools
outside its host-tool allowance. Those tools are simulated: the model is offered
them as the agent offers them, and a call to one is answered by the runtime
without running the tool, its hooks or its policy. Which tools a fork simulates
is fixed when the fork is created and written into this record in the same
store write as the fork. Callers can neither set nor change it; only a session
that also carries a controller's overlay record simulates anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from cayu._validation import require_durable_clean_nonblank
from cayu.sessions.fork_overlays import FORK_OVERLAY_METADATA_KEY

FORK_SIMULATED_TOOLS_METADATA_KEY = "cayu:fork_simulated_tools"
_SCHEMA_VERSION = 1
_FINGERPRINT_LENGTH = 64


def fork_simulation_record(
    tool_names: Iterable[str], *, effect_authority_fingerprint: str
) -> dict[str, Any]:
    """Build the record for a fork that simulates ``tool_names``.

    ``effect_authority_fingerprint`` is the fingerprint of the effect-authority
    component the fork's profile wraps, so a fork of this fork can wrap the
    same component again instead of wrapping a wrapper. With no tools, the fork
    simulates nothing: it kept its simulating source's profile with that
    component unwrapped, and the record says which one it carries.
    """

    names = sorted({require_durable_clean_nonblank(name, "tool_name") for name in tool_names})
    return {
        "schema_version": _SCHEMA_VERSION,
        "tools": names,
        "effect_authority": _fingerprint(effect_authority_fingerprint),
    }


def _fingerprint(value: object) -> str:
    if (
        type(value) is not str
        or len(value) != _FINGERPRINT_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("Fork simulation metadata is malformed; the fork fails closed.")
    return value


def _record(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(metadata, Mapping):
        raise TypeError("session metadata must be a mapping.")
    raw = metadata.get(FORK_SIMULATED_TOOLS_METADATA_KEY)
    if raw is None:
        return None
    if (
        type(raw) is not dict
        or set(raw) != {"schema_version", "tools", "effect_authority"}
        or raw["schema_version"] != _SCHEMA_VERSION
        or type(raw["tools"]) is not list
        or any(type(name) is not str or not name for name in raw["tools"])
        or raw["tools"] != sorted(set(raw["tools"]))
        or metadata.get(FORK_OVERLAY_METADATA_KEY) is None
    ):
        # A record outside a controller's fork, or one that doesn't parse, can't
        # say which calls must not run, so nothing may run.
        raise ValueError("Fork simulation metadata is malformed; the fork fails closed.")
    _fingerprint(raw["effect_authority"])
    return raw


def fork_simulated_tools(metadata: Mapping[str, Any]) -> frozenset[str]:
    """The tools this session simulates; empty for every session that isn't such a fork."""

    record = _record(metadata)
    return frozenset() if record is None else frozenset(record["tools"])


def fork_simulation_effect_authority(metadata: Mapping[str, Any]) -> str | None:
    """The effect-authority fingerprint a simulating fork's profile wraps, or ``None``."""

    record = _record(metadata)
    return None if record is None else record["effect_authority"]


__all__ = [
    "FORK_SIMULATED_TOOLS_METADATA_KEY",
    "fork_simulated_tools",
    "fork_simulation_effect_authority",
    "fork_simulation_record",
]
