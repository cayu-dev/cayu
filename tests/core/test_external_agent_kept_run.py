"""What identifies a kept run, and who may act on it."""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

if os.name != "posix":
    pytest.skip("keep_in is POSIX only", allow_module_level=True)

from cayu.external_agents import ClaudeAgentAdapter, linux_agent_launch, local_agent_launch
from cayu.external_agents._kept import RunClaim

# Launcher options that a rejoin doesn't compare. The CLI runs already and is never started
# again, so they change nothing. What `environment` protects is compared as `secrets`.
_ONLY_FOR_THE_START = {"cli", "cwd", "environment", "close_timeout_s"}
# What the process that has the run does when it is asked to stop. The next one has its own.
_ONLY_FOR_THIS_PROCESS = {"keep_on_stop"}
_ONLY_FOR_THE_SANDBOX = {"read_only_paths", "writable_paths", "allowed_tcp_ports"}


def test_every_option_is_compared_by_a_rejoin_or_known_not_to_matter() -> None:
    """A new option fails here. Does it change what is stored of a run, or how the run ends?

    Then a rejoin with another value has to be refused: add it to
    ``ClaudeAgentAdapter.kept_settings``. Otherwise add it here.
    """

    options = set(inspect.signature(ClaudeAgentAdapter).parameters)
    compared = set(ClaudeAgentAdapter(model=None, launch=lambda _: None).kept_settings(None))  # type: ignore[arg-type, return-value]
    assert options - {"launch"} == compared - {"adapter", "output_schema"}
    assert set(inspect.signature(local_agent_launch).parameters) == {
        "keep_in",
        *_ONLY_FOR_THE_START,
        *_ONLY_FOR_THIS_PROCESS,
    }
    assert set(inspect.signature(linux_agent_launch).parameters) == {
        "keep_in",
        *_ONLY_FOR_THE_START,
        *_ONLY_FOR_THIS_PROCESS,
        *_ONLY_FOR_THE_SANDBOX,
    }


def test_one_claim_at_a_time_and_its_holder_is_named(tmp_path: Path) -> None:
    claim = RunClaim(tmp_path)
    claim.require_exclusive()
    with pytest.raises(ValueError, match=rf"still has this run \(process {os.getpid()}\)"):
        RunClaim(tmp_path)
    claim.release()
    RunClaim(tmp_path).release()


def test_a_claim_on_a_directory_that_was_replaced_is_taken_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    lock = RunClaim._lock
    files = []

    def replaced(self: RunClaim) -> int:
        files.append(lock(self))
        if len(files) == 1:
            # The holder before it settled the run just now, and another one began.
            run.rename(tmp_path / "gone")
            run.mkdir()
        return files[-1]

    monkeypatch.setattr(RunClaim, "_lock", replaced)
    claim = RunClaim(run)
    assert len(files) == 2
    monkeypatch.setattr(RunClaim, "_lock", lock)
    with pytest.raises(ValueError, match="still has this run"):
        RunClaim(run)
    claim.release()
    run.joinpath("controller").unlink()
    run.rmdir()
    with pytest.raises(ValueError, match="holds no run"):
        RunClaim(run)


def test_a_forked_child_does_not_keep_the_claim(tmp_path: Path) -> None:
    claim = RunClaim(tmp_path)
    ready, tell = os.pipe()
    end, finish = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(finish)
        os.write(tell, b"r")
        os.read(end, 1)
        os._exit(0)
    try:
        os.read(ready, 1)
        with pytest.raises(ValueError, match="still has this run"):
            RunClaim(tmp_path)
        claim.release()
        RunClaim(tmp_path).release()
    finally:
        for descriptor in (finish, end, ready, tell):
            os.close(descriptor)
        os.waitpid(child, 0)
