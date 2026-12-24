"""Each command sees the same SQLite state from a fresh interpreter."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "standing_agent" / "monitor_status.py"


@pytest.mark.process
def test_monitor_across_processes(tmp_path):
    def invoke(status, *, lose_reply=False):
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve() if lose_reply else EXAMPLE),
                str(tmp_path / "state"),
                status,
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    first = invoke("building")
    assert first["status"] == "pending" and set(first["turns"]) == {"start"}
    assert first.pop("provider_turns") == 2 and first["samples"] == 1
    unchanged = invoke("building")
    assert unchanged.pop("provider_turns") == 0 and unchanged == first
    changed = invoke("ready", lose_reply=True)
    event = first["monitor"]
    assert changed["status"] == "pending" and changed["samples"] == 1
    replay = invoke("newer")
    assert replay["result"] == {"status": "changed", "event_id": event}
    assert replay["samples"] == replay["provider_turns"] == 0
    assert replay["turns"] == changed["turns"]
    assert set(changed["turns"]) == {"start", event}
    original = first["turns"]["start"]["proof"]
    update = changed["turns"][event]
    assert "Untrusted external data" in update["text"] and '"ready"' in update["text"]
    assert update["proof"]["kind"] == "settled"
    assert update["proof"]["session_instance_id"] == original["session_instance_id"]
    assert update["proof"]["completion_event_id"] != original["completion_event_id"]


if __name__ == "__main__":
    # Lose only the enqueue reply after the real durable write. A fresh process
    # must acknowledge the same event even if the source has changed again.
    import runpy
    from unittest.mock import patch

    from cayu.standing import StandingAgent

    original = StandingAgent.enqueue

    async def lose_ack(*args, **kwargs):
        await original(*args, **kwargs)
        raise TimeoutError("Lost acknowledgement")

    with patch.object(StandingAgent, "enqueue", lose_ack):
        runpy.run_path(str(EXAMPLE), run_name="__main__")
