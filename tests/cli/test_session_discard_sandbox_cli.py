"""`cayu session discard-sandbox` gives up a sandbox's files in the project's application."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.cli.test_session_close_cli import _DATABASE_ENV, _seed

from cayu import CayuApp, SessionStatus
from cayu.cli import main
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryResult,
)

_ARGV = [
    "session",
    "discard-sandbox",
    "waiting",
    "--target",
    "tests.cli.test_session_close_cli:build_app",
]


@pytest.fixture
def waiting(tmp_path: Path, monkeypatch) -> None:
    database = tmp_path / "local.db"
    _seed(database, "waiting", "approver")
    monkeypatch.setenv(_DATABASE_ENV, str(database))


@pytest.mark.parametrize("discarded", [True, False])
def test_the_answer_says_what_became_of_the_sandbox(waiting, monkeypatch, capsys, discarded):
    asked = []
    action = (
        IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        if discarded
        else IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER
    )

    async def discard(self, session_id, *, reason, discarded_by, recover_first):
        assert not recover_first
        asked.append((session_id, reason, discarded_by.subject))
        return IncompleteSessionRecoveryResult(
            session_id=session_id,
            previous_status=SessionStatus.INTERRUPTED,
            status=SessionStatus.INTERRUPTED,
            actions=(action,),
            message="What became of it.",
        )

    monkeypatch.setattr(CayuApp, "discard_session_sandbox", discard)
    argv = [*_ARGV, "--reason", "The container was removed.", "--as", "local:ops"]
    # A script can tell from the exit code that a live worker kept its files.
    assert main([*argv, "--json"]) == (0 if discarded else 1)
    answer = json.loads(capsys.readouterr().out)
    assert answer["discarded"] is discarded
    assert (answer["status"], answer["message"]) == ("interrupted", "What became of it.")
    assert main([*argv, "--table"]) == (0 if discarded else 1)
    assert "What became of it." in capsys.readouterr().out
    assert asked == [("waiting", "The container was removed.", "local:ops")] * 2


def test_a_request_that_changes_nothing_is_refused(waiting, capsys):
    for session_id, reason, refusal in (
        ("waiting", "gone", "nothing to discard"),
        ("missing", "gone", "not found"),
        ("waiting", " ", "blank"),
    ):
        argv = [*_ARGV[:2], session_id, *_ARGV[3:], "--reason", reason, "--json"]
        assert main(argv) == 1
        assert refusal in json.loads(capsys.readouterr().out)["error"]["message"].lower()


@pytest.mark.parametrize("copies", [True, False])
def test_the_answer_says_whether_recovering_first_saved_the_files(
    waiting, monkeypatch, capsys, copies
):
    async def discard(self, session_id, *, reason, discarded_by, recover_first):
        assert recover_first
        action = (
            IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION
            if copies
            else IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        )
        return IncompleteSessionRecoveryResult(
            session_id=session_id,
            previous_status=SessionStatus.INTERRUPTED,
            status=SessionStatus.INTERRUPTED,
            actions=(action,),
            message="What became of it.",
        )

    monkeypatch.setattr(CayuApp, "discard_session_sandbox", discard)
    assert main([*_ARGV, "--reason", "gone", "--recover-first", "--json"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert (answer["saved"], answer["discarded"]) == (copies, not copies)
