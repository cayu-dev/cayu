"""``cayu budget list|set|clear`` manage self-hosted budget amounts on a project app."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import TYPE_CHECKING

from cayu.cli import main

if TYPE_CHECKING:
    import pytest


def _write_project(root: Path, *, budget_application: str | None = "orders") -> str:
    app_arg = "" if budget_application is None else f'budget_application="{budget_application}",'
    module_path = root / "budget_demo_app.py"
    module_path.write_text(
        f"""
from decimal import Decimal
from pathlib import Path

from cayu import CayuApp
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    ModelPrice,
    PriceBook,
)
from cayu.storage import SQLiteBudgetLedger

PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=1,
            output_per_million=1,
        ),
    )
)

def create_app() -> CayuApp:
    db = Path(__file__).resolve().parent / "budget.sqlite"
    ledger = SQLiteBudgetLedger(db)
    return CayuApp(
        budget_ledger=ledger,
        owned_resources=(ledger,),
        {app_arg}
        budget_policy=BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="app",
                    max_estimated_cost=Decimal("50"),
                    pricing=PRICES,
                    window=BudgetWindow.calendar(period="month"),
                    reservation=BudgetReservation(
                        max_input_tokens=1000, max_output_tokens=1000
                    ),
                ),
            )
        ),
        enable_logging=False,
    )
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return "budget_demo_app:create_app"


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_budget_list_set_and_clear_cli_non_interactive_and_interactive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    target = _write_project(tmp_path)

    # 1. List initial state (JSON + table).
    assert main(["budget", "list", "--target", target, "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["budget_application"] == "orders"
    assert listed["limits"] == [
        {
            "amount": "50",
            "code_amount": "50",
            "currency": "USD",
            "name": "app-month",
            "revision": 0,
            "set_at": None,
            "set_by": None,
            "source": "code",
        }
    ]
    assert main(["budget", "list", "--target", target]) == 0
    table = capsys.readouterr().out
    assert "app-month" in table and "50" in table

    # 2. Non-TTY set without --expected-revision refuses and changes nothing.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert main(["budget", "set", "app-month", "25", "--target", target, "--json"]) == 1
    out = capsys.readouterr()
    err_doc = json.loads(out.out)
    assert "--expected-revision 0" in err_doc["error"]["message"]
    assert "50 USD" in err_doc["error"]["message"]

    # 3. Non-TTY set with --expected-revision and --as succeeds.
    assert (
        main(
            [
                "budget",
                "set",
                "app-month",
                "25",
                "--expected-revision",
                "0",
                "--as",
                "ada",
                "--target",
                target,
                "--json",
            ]
        )
        == 0
    )
    updated = json.loads(capsys.readouterr().out)
    assert updated["limit"]["amount"] == "25"
    assert updated["limit"]["code_amount"] == "50"
    assert updated["limit"]["revision"] == 1
    assert updated["limit"]["set_by"] == "ada"
    assert updated["limit"]["source"] == "set"

    # 4. Stale --expected-revision returns exit 1 with current state in JSON error.
    assert (
        main(
            [
                "budget",
                "set",
                "app-month",
                "30",
                "--expected-revision",
                "0",
                "--target",
                target,
                "--json",
            ]
        )
        == 1
    )
    conflict = json.loads(capsys.readouterr().out)
    assert conflict["error"]["current"]["revision"] == 1
    assert conflict["error"]["current"]["amount"] == "25"

    # 5. Interactive TTY without --expected-revision: decline leaves amount unchanged.
    monkeypatch.setattr("sys.stdin", _FakeTty("n\n"))
    assert main(["budget", "set", "app-month", "75", "--target", target]) == 1
    declined = capsys.readouterr()
    assert "currently 25 USD" in declined.err
    assert "Change it? [y/N]" in declined.err
    assert "Nothing changed." in declined.err

    # 6. Interactive TTY without --expected-revision: confirm updates with default local actor.
    monkeypatch.setattr("sys.stdin", _FakeTty("y\n"))
    assert main(["budget", "set", "app-month", "75", "--target", target]) == 0
    accepted = capsys.readouterr()
    assert "currently 25 USD" in accepted.err
    assert "Budget app-month is now 75 USD (revision 2, set by local:ana)." in accepted.out

    # 7. Non-TTY clear without --expected-revision refuses.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert main(["budget", "clear", "app-month", "--target", target, "--json"]) == 1
    clear_refused = json.loads(capsys.readouterr().out)
    assert "--expected-revision 2" in clear_refused["error"]["message"]

    # 8. Interactive TTY clear confirms and falls back to code default with incremented revision.
    monkeypatch.setattr("sys.stdin", _FakeTty("yes\n"))
    assert main(["budget", "clear", "app-month", "--as", "grace", "--target", target]) == 0
    cleared = capsys.readouterr()
    assert "currently 75 USD" in cleared.err
    assert "Clear it? [y/N]" in cleared.err
    assert (
        "Budget app-month cleared; now 50 USD from code (revision 3, cleared by grace)."
        in cleared.out
    )

    # 9. Explicit --expected-revision clear works non-interactively too.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert (
        main(
            [
                "budget",
                "clear",
                "app-month",
                "--expected-revision",
                "3",
                "--as",
                "grace",
                "--target",
                target,
                "--json",
            ]
        )
        == 0
    )
    cleared_json = json.loads(capsys.readouterr().out)
    assert cleared_json["limit"]["amount"] == "50"
    assert cleared_json["limit"]["source"] == "code"
    assert cleared_json["limit"]["revision"] == 4


def test_budget_cli_refuses_app_without_budget_application(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    target = _write_project(tmp_path, budget_application=None)
    assert main(["budget", "list", "--target", target, "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert "budget_application" in doc["error"]["message"]


def test_budget_cli_blank_as_fails_closed_before_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    target = _write_project(tmp_path)

    # Non-interactive with explicit --as "" must fail closed, not fall back to local:ana.
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert (
        main(
            [
                "budget",
                "set",
                "app-month",
                "25",
                "--expected-revision",
                "0",
                "--as",
                "",
                "--target",
                target,
                "--json",
            ]
        )
        == 1
    )
    blank_out = json.loads(capsys.readouterr().out)
    assert "set_by" in blank_out["error"]["message"]

    # Interactive TTY with blank --as must fail BEFORE prompting for confirmation.
    monkeypatch.setattr("sys.stdin", _FakeTty("y\n"))
    assert main(["budget", "set", "app-month", "25", "--as", "   ", "--target", target]) == 1
    tty_err = capsys.readouterr().err
    assert "set_by" in tty_err
    assert "Change it? [y/N]" not in tty_err

    # Confirm nothing was written.
    assert main(["budget", "list", "--target", target, "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["limits"][0]["revision"] == 0
    assert listed["limits"][0]["amount"] == "50"


def test_budget_cli_handles_sqlite_and_dsn_errors_as_clean_json_without_leaking_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sqlite3

    monkeypatch.chdir(tmp_path)
    target = _write_project(tmp_path)

    # 1. SQLite driver error during read returns exit 1 and structured JSON error.
    async def _raise_sqlite(self, application_name: str, limit_name: str):
        raise sqlite3.OperationalError("database is locked")

    from cayu.storage import SQLiteBudgetLedger

    monkeypatch.setattr(SQLiteBudgetLedger, "_read_set_amount", _raise_sqlite)
    assert main(["budget", "list", "--target", target, "--json"]) == 1
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert "database is locked" in doc["error"]["message"]

    # 2. Driver error mentioning Postgres URL and libpq password never leaks credentials.
    secret = "s3cr3t_db_p4ss"

    async def _raise_dsn_error(self, application_name: str, limit_name: str):
        raise RuntimeError(
            f"connection failed for postgresql://admin:{secret}@db.example.com:5432/orders "
            f"(host=db.example.com password={secret})"
        )

    monkeypatch.setattr(SQLiteBudgetLedger, "_read_set_amount", _raise_dsn_error)
    assert main(["budget", "list", "--target", target, "--json"]) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    doc = json.loads(captured.out)
    assert "db.example.com:5432/orders" in doc["error"]["message"]
    assert secret not in doc["error"]["message"]


def test_budget_cli_refuses_set_and_clear_on_in_memory_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("getpass.getuser", lambda: "ana")
    module_path = tmp_path / "in_memory_budget_app.py"
    module_path.write_text(
        """
from decimal import Decimal

from cayu import CayuApp
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
    ModelPrice,
    PriceBook,
)

PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("1"),
        ),
    )
)

def create_app() -> CayuApp:
    return CayuApp(
        budget_application="orders",
        budget_policy=BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="app",
                    max_estimated_cost=Decimal("50"),
                    pricing=PRICES,
                    window=BudgetWindow.calendar(period="month"),
                    reservation=BudgetReservation(
                        max_input_tokens=1000, max_output_tokens=1000
                    ),
                ),
            )
        ),
        enable_logging=False,
    )
""".strip()
        + "\n",
        encoding="utf-8",
    )
    target = "in_memory_budget_app:create_app"
    expected = (
        "CLI budget changes require a shared ledger. Use SQLite or PostgreSQL, "
        "or change the amount in the running application."
    )

    # list still works on an in-memory ledger.
    assert main(["budget", "list", "--target", target, "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["limits"][0]["name"] == "app-month"

    # set and clear fail closed without prompting.
    monkeypatch.setattr("sys.stdin", _FakeTty("y\n"))
    assert main(["budget", "set", "app-month", "25", "--target", target, "--json"]) == 1
    set_out = capsys.readouterr()
    assert json.loads(set_out.out)["error"]["message"] == expected
    assert "Change it? [y/N]" not in set_out.err

    assert (
        main(
            [
                "budget",
                "clear",
                "app-month",
                "--expected-revision",
                "0",
                "--target",
                target,
                "--json",
            ]
        )
        == 1
    )
    clear_out = capsys.readouterr()
    assert json.loads(clear_out.out)["error"]["message"] == expected
