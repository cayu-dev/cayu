"""``cayu budget`` lists the calls that count in full, and settles one."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from typing import Any

import pytest
from tests.cli.test_session_cli_postgres import _cli_postgres_url
from tests.runtime.test_pending_request_charges import (
    PRICES,
    RESERVED,
    Provider,
    Worker,
    limit,
    on,
)

from cayu.budgets import BudgetWindow, ModelPrice, PriceBook, RequestCharge
from cayu.cli import main


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path) -> str:
    if request.param == "postgres":
        return request.getfixturevalue("postgres_test_dsn")
    return f"sqlite:{tmp_path / 'state.sqlite'}"


def test_the_commands_list_and_settle(database, monkeypatch, capsys) -> None:
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    kind, _, path = database.partition(":")
    store = ["--sqlite", path] if kind == "sqlite" else ["--postgres", _cli_postgres_url(database)]
    budget = [*store, "--scope", "app"]
    day = limit(window=BudgetWindow.calendar(period="day", timezone="UTC"))

    async def two_calls(worker: Worker) -> None:
        await worker.run("s0")
        await worker.run("s1")

    # Each call is held by two limits of the key.
    on(Worker(database, Provider(), limit(), day), two_calls)

    def run(*arguments: str) -> tuple[int, Any, str]:
        code = main(["budget", *arguments, *budget, "--json"])
        out = capsys.readouterr()
        return code, json.loads(out.out), out.err

    code, first, _ = run("pending", "--limit", "3")
    assert code == 0 and len(first["calls"]) == 3
    code, rest, _ = run("pending", "--limit", "3", "--cursor", first["next_cursor"])
    assert code == 0 and rest["next_cursor"] is None
    calls = first["calls"] + rest["calls"]
    assert sorted((c["request_id"], c["window"]) for c in calls) == [
        ("r0", "all_time"),
        ("r0", "calendar:day:UTC"),
        ("r1", "all_time"),
        ("r1", "calendar:day:UTC"),
    ]
    assert {c["outcome"] for c in calls} == {"pending"}

    command = ("settle", "r0", "--provider", "scripted", "--reason", "invoice")
    with pytest.raises(SystemExit):
        main(["budget", *command, *budget])
    assert "--amount" in capsys.readouterr().err
    # It says what is held, and writes nothing without a yes.
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    code, refused, shown = run(*command, "--amount", "0.0004")
    assert code == 1 and "--yes" in refused["error"]["message"]
    assert shown.count(f"holds {RESERVED} USD") == 2 and "at 0.0004 USD" in shown
    code, wrong, _ = run(*command, "--amount", "0.0004", "--currency", "eur", "--yes")
    assert code == 1 and "held in USD" in wrong["error"]["message"]

    code, settled, _ = run(*command, "--amount", "0.0004", "--yes")
    assert code == 0 and [c["changed"] for c in settled["calls"]] == [True, True]
    code, again, _ = run(*command, "--in-full", "--yes")
    assert code == 1
    assert {(c["changed"], c["amount"], c["settled_by"]) for c in again["calls"]} == {
        (False, "0.0004", "local:ana")
    }
    assert main(["budget", *command, *budget, "--in-full", "--yes"]) == 1
    assert "Nothing changed: local:ana already said 0.0004 USD" in capsys.readouterr().out
    code, left, _ = run("pending")
    assert {c["request_id"] for c in left["calls"]} == {"r1"}
    assert main(["budget", "pending", "--all", *budget]) == 0
    assert "by_hand" in capsys.readouterr().out
    unknown = ("settle", "r9", "--provider", "scripted", "--reason", "invoice", "--in-full")
    code, missing, _ = run(*unknown, "--yes")
    assert code == 1 and "No call" in missing["error"]["message"]


def test_an_amount_that_stands_is_shown_beside_the_ones_that_are_settled(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    path = tmp_path / "state.sqlite"
    [price] = [price for price in PRICES.prices if price.provider_name == "scripted"]
    euros = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name=price.provider_name,
                model=price.model,
                input_per_million=1,
                output_per_million=1,
                currency="EUR",
            ),
        )
    )
    day = limit(window=BudgetWindow.calendar(period="day", timezone="UTC"))
    in_euros = limit().model_copy(update={"currency": "EUR", "pricing": euros})

    async def the_provider_answers_for_one_limit(worker: Worker) -> None:
        await worker.run("s0")
        page = await worker.ledger.list_late_request_charges(scope="app", key=None)
        [daily] = [e for e in page.entries if e.record.window.storage_key != "all_time"]
        await worker.ledger._settle_pending_charge(
            reservation_id=daily.record.reservation_id,
            request_id="r0",
            amount=Decimal("0.0005"),
            outcome="reported",
        )

    on(
        Worker(f"sqlite:{path}", Provider(), limit(), day, in_euros),
        the_provider_answers_for_one_limit,
    )

    def settle(*arguments: str) -> tuple[int, Any]:
        command = [
            "settle",
            "r0",
            "--provider",
            "scripted",
            "--reason",
            "invoice",
            "--scope",
            "app",
        ]
        code = main(["budget", *command, "--sqlite", str(path), "--yes", "--json", *arguments])
        found = json.loads(capsys.readouterr().out)
        if "error" in found:
            return code, found["error"]["message"]
        return code, sorted(
            (c["window"], c["currency"], c["amount"], c["changed"]) for c in found["calls"]
        )

    stands = ("calendar:day:UTC", "USD", "0.0005", False)
    settled = settle("--amount", "0.001", "--currency", "usd")
    assert settled == (1, [("all_time", "USD", "0.001", True), stands])
    # The amounts in dollars are known now, and the one in euros still has to be named.
    assert settle("--amount", "0.001") == (1, "Give the --currency of --amount: EUR or USD.")
    settled = settle("--amount", "0.002", "--currency", "usd")
    assert settled == (1, [("all_time", "USD", "0.001", False), stands])
    settled = settle("--amount", "0.003", "--currency", "eur")
    assert settled == (0, [("all_time", "EUR", "0.003", True)])


def test_a_sqlite_store_needs_no_postgres_driver(tmp_path) -> None:
    path = tmp_path / "state.sqlite"
    on(Worker(f"sqlite:{path}", Provider()), lambda worker: worker.run("s0"))
    script = (
        "import sys\n"
        "sys.modules['psycopg'] = sys.modules['psycopg_pool'] = None\n"
        "from cayu.cli import main\n"
        f"sys.exit(main(['budget', 'pending', '--scope', 'app', '--sqlite', {str(path)!r}]))\n"
    )
    ran = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert ran.returncode == 0 and "r0" in ran.stdout, ran.stdout + ran.stderr


def test_a_call_nobody_gave_an_amount_for_shows_no_charge(database, monkeypatch, capsys) -> None:
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    kind, _, path = database.partition(":")
    store = ["--sqlite", path] if kind == "sqlite" else ["--postgres", _cli_postgres_url(database)]
    charges = {
        "r0": None,
        "r1": RequestCharge(Decimal("0.0001"), "EUR"),
        "r2": "0.0005",
    }

    async def scenario(worker: Worker) -> None:
        # The fourth finds no room, so the provider is asked about the three before it.
        for number in range(4):
            await worker.run(f"s{number}")

    on(Worker(database, Provider(charges=charges), limit("0.007")), scenario)

    def listed(*arguments: str) -> dict[str, tuple[Any, ...]]:
        assert main(["budget", "pending", "--scope", "app", *store, "--json", *arguments]) == 0
        calls = json.loads(capsys.readouterr().out)["calls"]
        return {c["request_id"]: (c["outcome"], c["charged"], c["counted"]) for c in calls}

    calls = listed("--all")
    assert calls == {
        "r0": ("unavailable", None, str(RESERVED)),
        "r1": ("other_currency", None, str(RESERVED)),
        "r2": ("reported", "0.0005", "0.0005"),
        "r3": ("pending", None, str(RESERVED)),
    }
    assert set(listed()) == {"r0", "r1", "r3"}
    command = ["settle", "r0", "--provider", "scripted", "--reason", "invoice", "--in-full"]
    assert main(["budget", *command, "--scope", "app", *store, "--yes", "--json"]) == 0
    capsys.readouterr()
    assert listed("--all")["r0"] == ("by_hand", str(RESERVED), str(RESERVED))
