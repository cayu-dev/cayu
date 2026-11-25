"""What a command the sandbox's watchdog ended tells the host and the Agent.

The sidecar adds ``ended_by`` to such a command's result (see
``test_aws_lambda_microvm_sidecar_watchdog.py``); the host decodes it into
``ExecResult.ended_by``, and the command tools report it.
"""

from __future__ import annotations

from typing import Any

import pytest

from cayu.runners import CommandEndedBy, ExecResult
from cayu.runners._sidecar_runner import SidecarLimits, _exec_result
from cayu.runners._sidecar_transport import SIDECAR_ERRORS, SidecarProtocolError
from cayu.tools.commands import _command_content
from cayu.tools.structured_commands import _command_headline, _raw_command_tool_result

_ENDED_BY = {
    "kind": "memory_watchdog",
    "reason": "the sandbox was using 950 MiB of its 1000 MiB memory limit",
    "used": 950,
    "limit": 1000,
}


def _sidecar_result(**fields: Any) -> dict[str, Any]:
    return {
        "command_id": "hog",
        "state": "completed",
        "exit_code": -9,
        "timed_out": False,
        "cancelled": False,
        "stdout_base64": "",
        "stderr_base64": "",
        "stdout_bytes": 0,
        "stderr_bytes": 0,
        "stdout_truncated": False,
        "stderr_truncated": False,
        **fields,
    }


def test_the_host_reads_ended_by_and_an_older_sidecars_result_still_decodes() -> None:
    result = _exec_result(
        _sidecar_result(ended_by={**_ENDED_BY, "added_later": True}),
        SIDECAR_ERRORS,
        SidecarLimits(),
    )

    assert result.ended_by == CommandEndedBy(**_ENDED_BY)
    assert result.model_dump(mode="json")["ended_by"] == _ENDED_BY
    older = _exec_result(_sidecar_result(), SIDECAR_ERRORS, SidecarLimits())
    assert older.ended_by is None
    assert "ended_by" not in older.model_dump(mode="json")
    with pytest.raises(SidecarProtocolError, match="ended_by is malformed"):
        _exec_result(
            _sidecar_result(ended_by={"kind": "memory_watchdog"}), SIDECAR_ERRORS, SidecarLimits()
        )


def test_the_command_tool_tells_the_agent_why_the_sandbox_ended_its_command() -> None:
    content = _command_content(
        stdout="",
        stderr="",
        exit_code=-9,
        timed_out=False,
        cancelled=False,
        timeout_s=60,
        stdout_truncated=False,
        stderr_truncated=False,
        mutation_settlement="complete",
        requested_timeout_s=60,
        ended_by=CommandEndedBy(**_ENDED_BY),
    )

    assert content == (
        "The sandbox ended this command: the sandbox was using 950 MiB of its 1000 MiB memory"
        " limit. Command exited with code -9."
    )


def test_structured_commands_tell_the_agent_why_the_sandbox_ended_the_command() -> None:
    raw = _raw_command_tool_result(ExecResult(exit_code=-9, ended_by=CommandEndedBy(**_ENDED_BY)))
    assert raw.structured is not None and raw.structured["ended_by"] == _ENDED_BY

    headline = _command_headline(
        "tests", {"status": "nonzero", "exit_code": -9, "ended_by": _ENDED_BY}
    )

    assert headline == (
        "Command selector 'tests' settled with exit code -9. The sandbox ended this command:"
        " the sandbox was using 950 MiB of its 1000 MiB memory limit."
    )
