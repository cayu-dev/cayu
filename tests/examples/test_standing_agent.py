"""The two phases share only durable state, including the fake issue's comments."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "standing_agent" / "run.py"


@pytest.mark.process
def test_standing_agent_restart(tmp_path: Path) -> None:
    state = tmp_path / "state"

    def invoke(phase: str) -> dict:
        # As in the durable follow-up example, bound interpreter startup and worker
        # execution together. subprocess.run kills and reaps the child on timeout.
        result = subprocess.run(
            [sys.executable, str(EXAMPLE), phase, str(state)],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    start = invoke("start")
    journal = state / "comments.jsonl"
    before = journal.read_bytes()
    assert len(before.splitlines()) == 1
    assert start["comment"]["outcome"] == "created"
    assert start["comment"]["writes"] == 1
    assert start["comment"]["id"] is not None

    resume = invoke("resume")
    assert journal.read_bytes() == before
    assert resume["comment"] == {"outcome": "found", "writes": 0, "id": start["comment"]["id"]}
    assert start["turns"]["webhook"] == resume["turns"]["webhook"]
    assert start["next"] != resume["next"]
    assert resume["turns"]["daily"]["event_id"] == start["next"]
    assert resume["turns"]["reminder"]["event_id"] == start["reminder"]
    assert (
        resume["turns"]["reminder"]["text"] == "Check whether the issue still needs a reproducer."
    )
    turns = start["turns"] | resume["turns"]
    assert set(turns) == {"first", "webhook", "later", "daily", "reminder"}
    assert turns["first"]["kind"] == "first"
    assert all(t["kind"] == "settled" for name, t in turns.items() if name != "first")
    assert len({t["session_id"] for t in turns.values()}) == 1
    assert len({t["session_instance_id"] for t in turns.values()}) == 1
    assert len({t["completion_event_id"] for t in turns.values()}) == len(turns)
