"""What `cayu inbox` prints for a person to paste into its commands comes out in one piece."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

import cayu.cli.inbox as inbox_cli
from cayu import CayuApp
from cayu.cli import main
from cayu.storage.notices_sqlite import SQLiteNoticeStore

# Every option and argument whose value a person can copy from the output.
_PRINTED = {
    "item_id": "bm90aWNl-an_item." * 6 + "x",
    "--item": "bm90aWNl-an_item." * 6 + "x",
    "--session": "sess-" + "0123456789abcdef-" * 5 + "x",
    "--knowledge-seen": "0123456789abcdef" * 4,
    "--agent": "an-agent-with-a-long-name-" * 4 + "x",
    "--acting-agent": "a-coding-agent-for-a-person-" * 3 + "x",
    "--role": "finance/approvals/" * 5,
    "--sort": "the-days-that-are-left-" * 4,
    "--option": "2",
    "text": "https://example.com/a-choice/" * 3,
    "--kind": "approval",
    "--outcome": "settled",
    "--since": "2026-12-26T09:00:00.000000+00:00",
    "--until": "2026-12-26T10:00:00.000000+00:00",
    "--cursor": "Y3Vyc29y-_" * 9,
}
# What a person writes or chooses. The output has no value for these.
_NOT_PRINTED = frozenset(
    [
        "--limit",
        "--application",
        "--target",
        "--context",
        "--timeout-seconds",
        "--reviewer",
        "--as",
        "--format",
        "--output",
        "--purpose",
        "--reason",
        "--wait-seconds",
        "--scope",
        "--expires-in-seconds",
        "--sample-rate-bps",
        "--justification",
        "--pin",
        "question",
        "--structured",
        "--message",
        "--answer",
        "--idempotency-key",
        "--actor-type",
        "--server-url",
        "--authorization-env",
        "--wake-timeout-seconds",
        "--sqlite",
        "--postgres",
        "prefix",
    ]
)


def _commands() -> dict[str, argparse.ArgumentParser]:
    commands = argparse.ArgumentParser().add_subparsers()
    inbox_cli.add_inbox_parser(commands)
    [inbox] = (
        action
        for action in commands.choices["inbox"]._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    return dict(inbox.choices)


def _taken(command: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    return {
        action.option_strings[0] if action.option_strings else action.dest: action
        for action in command._actions
        if action.nargs != 0
    }


def _terminal(monkeypatch, columns: int) -> None:
    monkeypatch.setenv("COLUMNS", str(columns))
    for stream in (inbox_cli.sys.stdout, inbox_cli.sys.stderr):
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)


def test_every_option_says_whether_its_value_is_printed() -> None:
    # A new option has to be named above, and then the next test looks for its value.
    taken = {name for command in _commands().values() for name in _taken(command)}
    assert sorted(taken) == sorted([*_PRINTED, *_NOT_PRINTED])


@pytest.mark.parametrize("columns", [40, 80])
def test_a_printed_value_can_be_pasted_into_its_command(monkeypatch, capsys, columns) -> None:
    value = _PRINTED
    _terminal(monkeypatch, columns)
    commands = _commands()
    printed = {}

    def read(where: str) -> None:
        out, err = capsys.readouterr()
        words = (out + err).split()
        # "name: value" and "2. choice" end a value with a mark of their own.
        printed[where] = {*words, *(word.rstrip(":.") for word in words)}

    item = {
        "id": value["item_id"],
        "kind": value["--kind"],
        "agent_name": value["--agent"],
        "session_id": value["--session"],
        "options": ["Yes, the first one", value["text"]],
        "created_at": value["--since"],
        "notice": {
            "role": value["--role"],
            "fields": [{"name": value["--sort"], "value": "4"}],
        },
    }
    relied = {"digest": value["--knowledge-seen"], "complete": True}
    inbox_cli._print_state({**item, "item": item, "knowledge_relied_on": relied})
    read("show")
    inbox_cli._print_items([item])
    read("list")

    row = {
        "requested_at": value["--since"],
        "outcome": value["--outcome"],
        "item_id": value["--item"],
        "session_id": value["--session"],
        "decided_by": "ana",
        "acting_agent": value["--acting-agent"],
    }
    rows = [row, {**row, "requested_at": value["--until"]}]

    async def decisions(_inbox, **_kwargs):
        return SimpleNamespace(items=rows, next_cursor=value["--cursor"], filters={})

    monkeypatch.setattr(inbox_cli.CloudInbox, "decisions", decisions)
    args = commands["decisions"].parse_args(["--application", "an-agent"])
    assert asyncio.run(inbox_cli._decisions(args, object.__new__(inbox_cli.CloudInbox))) == 0
    read("decisions")

    of_an_item = {"item_id", "--session", "--agent", "--kind", "--since"}
    expected = {
        "show": of_an_item | {"--role", "--sort", "--option", "text", "--knowledge-seen"},
        "list": of_an_item,
        "decisions": {
            *("--item", "--session", "--acting-agent", "--outcome"),
            *("--since", "--until", "--cursor"),
        },
    }
    assert set.union(*expected.values()) == _PRINTED.keys()
    for where, names in expected.items():
        assert [name for name in sorted(names) if value[name] not in printed[where]] == [], where

    # And each command takes the value as it was printed.
    for command_name, command in commands.items():
        for name, action in _taken(command).items():
            if name not in value or (command_name, name) == ("recover", "--outcome"):
                continue
            words = ["--application", "an-agent"]
            if "--reason" in _taken(command):
                words += ["--reason", "why"]
            words += [name, value[name]] if action.option_strings else [value[name]]
            if action.dest == "text":
                words.insert(-1, "an-item")
            assert getattr(command.parse_args(words), action.dest) is not None


def test_an_id_copied_from_the_list_settles_its_item(monkeypatch, tmp_path, capsys) -> None:
    path = tmp_path / "notices.sqlite"

    async def raised() -> None:
        store = SQLiteNoticeStore(path)
        await store.raise_notice("a-key-of-some-length/" * 5, "Scans are failing")
        await store.close()

    asyncio.run(raised())
    project = SimpleNamespace(root=tmp_path, target="app:build", service_target=None)
    monkeypatch.setattr(inbox_cli, "resolve_project", lambda _target, **_kwargs: project)
    monkeypatch.setattr(inbox_cli, "project_context", lambda _root: nullcontext())
    monkeypatch.setattr(
        inbox_cli,
        "build_project_app",
        lambda _target, **_kwargs: CayuApp(
            enable_logging=False, notice_store=SQLiteNoticeStore(path)
        ),
    )
    _terminal(monkeypatch, 40)
    assert main(["inbox", "list"]) == 0
    item_id = max(capsys.readouterr().out.split(), key=len)
    assert len(item_id) > 40
    # What each command says about the item names it whole too.
    for command in ("show", "acknowledge", "show"):
        assert main(["inbox", command, item_id]) == 0
        assert item_id in capsys.readouterr().out.split()
