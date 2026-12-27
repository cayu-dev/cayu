"""`cayu knowledge add`: one command adds a knowledge entry through the agent's store rules."""

from __future__ import annotations

import asyncio
import io
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu.cli import main
from cayu.knowledge.records import KnowledgeStatus
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.search import KnowledgeListQuery, KnowledgeQuery
from cayu.server import ServerConfig, create_server
from cayu.storage.memory import InMemoryKnowledgeStore

_NAMESPACE = "acme-agent"
_ORGANIZATIONS = KnowledgeAccessScope(
    allowed_namespaces=[_NAMESPACE],
    allowed_statuses=[KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING],
    session_label_keys=("organization",),
)


@pytest.fixture
def agent(monkeypatch):
    """A running agent with organization-scoped knowledge, which the CLI reaches."""

    from cayu.cli import _control_plane_actions, knowledge
    from cayu.cli._cloud_agent_api import CayuApi
    from cayu.cli._knowledge_readers import ApiKnowledgeReader

    store = InMemoryKnowledgeStore()
    app = CayuApp(
        knowledge_store=store, knowledge_access_scope=_ORGANIZATIONS, enable_logging=False
    )
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        monkeypatch.setattr(
            _control_plane_actions,
            "open_action_api",
            lambda args: CayuApi("http://testserver", http=client),
        )
        monkeypatch.setattr(
            knowledge,
            "open_knowledge_reader",
            lambda target: ApiKnowledgeReader(
                CayuApi("http://testserver", http=client), source={"kind": "server"}
            ),
        )
        yield store


def _run(capsys, *args: str) -> tuple[int, dict]:
    code = main(["knowledge", *args])
    return code, json.loads(capsys.readouterr().out)


def test_add_keeps_a_labelled_entry_that_its_organization_recalls(agent, capsys):
    code, added = _run(
        capsys,
        "add",
        "Invoices over 10,000 need a second approver.",
        "--kind",
        "policy",
        "--title",
        "Invoice approvals",
        "--label",
        "organization=acme",
    )
    assert code == 0
    result = added["result"]
    assert result["created"] is True
    assert result["status"] == "active"
    assert result["labels"] == {"organization": "acme"}
    assert result["namespace"] == _NAMESPACE

    code, listed = _run(
        capsys, "list", "--label", "organization=acme", "--server-url", "http://localhost", "--json"
    )
    assert code == 0
    assert [entry["entry_id"] for entry in listed["entries"]] == [result["entry_id"]]

    def recall(organization: str) -> list[str]:
        scope = KnowledgeAccessScope(
            allowed_namespaces=[_NAMESPACE], required_labels={"organization": organization}
        )
        found = asyncio.run(
            agent.search(
                KnowledgeQuery(text="second approver", namespace=_NAMESPACE), access_scope=scope
            )
        )
        return [hit.entry.id for hit in found.hits]

    assert recall("acme") == [result["entry_id"]]
    assert recall("globex") == []

    # The same entry again changes nothing.
    code, again = _run(
        capsys,
        "add",
        "Invoices over 10,000 need a second approver.",
        "--kind",
        "policy",
        "--title",
        "Invoice approvals",
        "--label",
        "organization=acme",
    )
    assert code == 0
    assert again["result"]["created"] is False
    assert again["result"]["entry_id"] == result["entry_id"]


def test_add_refuses_an_entry_without_the_organization_label(agent, capsys):
    code, refused = _run(capsys, "add", "Acme pays net 30.")
    assert code == 1
    message = refused["error"]["message"]
    assert "HTTP 422" in message
    assert "no 'organization' label" in message
    assert "session_label_keys" in message
    code, listed = _run(capsys, "list", "--server-url", "http://localhost", "--json")
    assert code == 0 and listed["entries"] == []


def test_add_reads_a_file_or_stdin(agent, capsys, tmp_path, monkeypatch):
    policy = tmp_path / "policy.md"
    policy.write_text("# Refunds\n\nRefunds within 30 days are automatic.\n", encoding="utf-8")
    code, added = _run(capsys, "add", "--file", str(policy), "--label", "organization=acme")
    assert code == 0
    assert added["result"]["text_preview"].startswith("# Refunds")

    stdin = io.TextIOWrapper(io.BytesIO(b"Globex ships on Fridays."), encoding="utf-8")
    monkeypatch.setattr("sys.stdin", stdin)
    code, piped = _run(capsys, "add", "--file", "-", "--label", "organization=globex")
    assert code == 0
    assert piped["result"]["labels"] == {"organization": "globex"}


def test_add_pending_without_authentication_is_refused_with_why(agent, capsys):
    # Keeping refuses the one who added a proposal, and an unauthenticated server has one caller.
    code, refused = _run(capsys, "add", "Proposal", "--label", "organization=acme", "--pending")
    assert code == 1
    assert "could never be kept" in refused["error"]["message"]


def test_add_reports_an_oversized_file_as_too_long(tmp_path, monkeypatch, capsys):
    from cayu.cli import _control_plane_actions

    monkeypatch.setattr(
        _control_plane_actions, "open_action_api", lambda args: pytest.fail("nothing is sent")
    )
    large = tmp_path / "large.md"
    # A multi-byte character straddles the read bound, which a decode would trip on.
    large.write_text("a" + "\u898f\u5247" * 100_000, encoding="utf-8")
    code, refused = _run(capsys, "add", "--file", str(large), "--json")
    assert code == 1
    assert "longer than one entry holds" in refused["error"]["message"]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["   "], "text"),
        (["text", "--label", "organization"], "KEY=VALUE"),
        (["text", "--kind", " "], "--kind"),
    ],
)
def test_add_refuses_bad_input_before_sending(args, message, monkeypatch, capsys):
    from cayu.cli import _control_plane_actions

    def refuse(_args):
        raise AssertionError("nothing is sent")

    monkeypatch.setattr(_control_plane_actions, "open_action_api", refuse)
    code, refused = _run(capsys, "add", *args, "--json")
    assert code == 1
    assert message in refused["error"]["message"]


def test_add_needs_text_or_a_file(capsys):
    with pytest.raises(SystemExit):
        main(["knowledge", "add"])
    assert "required" in capsys.readouterr().err


def _addition_body(*args: str) -> dict:
    from cayu.cli import _build_parser
    from cayu.cli._control_plane_actions import knowledge_addition_body

    return knowledge_addition_body(_build_parser().parse_args(["knowledge", "add", *args]))


@pytest.mark.parametrize("over", [0, 1])
def test_text_and_file_share_one_size_bound(over, tmp_path):
    from cayu.cli._control_plane_actions import KNOWLEDGE_ADD_TEXT_MAX_BYTES

    # A three-byte character ends the text, so the bound counts UTF-8 bytes, not characters.
    text = "a" * (KNOWLEDGE_ADD_TEXT_MAX_BYTES - 3 + over) + "規"
    path = tmp_path / "entry.md"
    path.write_text(text, encoding="utf-8")
    sources = ([text], ["--file", str(path)])
    fields = ["--label", "organization=acme", "--kind", "policy"]
    if over:
        for source in sources:
            with pytest.raises(ValueError) as refused:
                _addition_body(*source, *fields)
            assert str(refused.value) == (
                f"The text is longer than one entry holds ({KNOWLEDGE_ADD_TEXT_MAX_BYTES} bytes)."
            )
    else:
        from_text, from_file = (_addition_body(*source, *fields) for source in sources)
        assert from_text == from_file
        assert from_text["text"] == text
        assert from_text["labels"] == {"organization": "acme"}


def test_file_that_is_not_utf8_is_refused(tmp_path):
    path = tmp_path / "entry.md"
    path.write_bytes(b"caf\xe9")
    with pytest.raises(ValueError, match=r"^--file must hold UTF-8 text\.$"):
        _addition_body("--file", str(path))


def test_add_records_what_the_entry_rests_on_and_show_prints_it(agent, capsys):
    code, added = _run(
        capsys,
        "add",
        "Invoices are finalized once, by finalize_invoice.",
        "--label",
        "organization=acme",
        "--basis",
        "repository",
        "github.com/example/app.git",
        "3f2a9c1d",
        "--basis",
        "symbol",
        "src/billing/invoice.py::finalize_invoice",
        "--valid-until",
        "2026-12-31T00:00:00Z",
    )
    assert code == 0, added
    entry_id = added["result"]["entry_id"]
    entry = asyncio.run(agent.get_entry(entry_id, access_scope=KnowledgeAccessScope.privileged()))
    assert entry is not None
    assert [(item.kind, item.fingerprint) for item in entry.basis] == [
        ("repository", "3f2a9c1d"),
        ("symbol", None),
    ]
    assert entry.valid_until is not None and entry.valid_until.year == 2026

    code, shown = _run(capsys, "show", entry_id, "--server-url", "http://localhost", "--json")
    assert code == 0
    assert [item["kind"] for item in shown["entry"]["basis"]] == ["repository", "symbol"]
    assert shown["entry"]["valid_until"].startswith("2026-12-31")

    assert main(["knowledge", "show", entry_id, "--server-url", "http://localhost"]) == 0
    table = capsys.readouterr().out
    assert "rests_on" in table and "github.com/example/app.git 3f2a9c1d" in table
    assert "valid_until" in table


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--basis", "file"], "--basis takes a kind"),
        (["--valid-until", "2026-12-31"], "timezone"),
    ],
)
def test_add_refuses_a_malformed_basis_or_end_date(extra, message):
    import argparse

    from cayu.cli._control_plane_actions import knowledge_addition_body

    args = argparse.Namespace(
        file=None,
        text="A fact.",
        label=[],
        pending=False,
        kind=None,
        title=None,
        namespace=None,
        source_uri=None,
        basis=[extra[1:]] if extra[0] == "--basis" else [],
        valid_until=extra[1] if extra[0] == "--valid-until" else None,
    )
    with pytest.raises(ValueError, match=message):
        knowledge_addition_body(args)


def _add_until(agent, capsys, until: str) -> tuple[int, dict, list]:
    """What adding a fact with that end date answered, and what the agent then holds."""

    code, answered = _run(
        capsys, "add", "Overflow fact.", "--label", "organization=acme", "--valid-until", until
    )
    listed = asyncio.run(
        agent.list_entries(KnowledgeListQuery(), access_scope=KnowledgeAccessScope.privileged())
    )
    return code, answered, [item.entry.valid_until for item in listed.entries]


@pytest.mark.parametrize(
    "until",
    ["9999-12-31T23:59:59-05:00", "0001-01-01T00:00:00+05:00"],
    ids=["last", "first"],
)
def test_add_refuses_an_end_date_past_the_calendar(agent, capsys, until):
    code, refused, held = _add_until(agent, capsys, until)
    assert (code, held) == (1, [])
    assert "`valid_until` is out of range" in refused["error"]["message"]


@pytest.mark.parametrize(
    "until",
    [
        "20260630120000Z",
        "20260630101500Z",
        "202606301200Z",
        "20260630120000+0000",
        "2026-06-30120000Z",
        "2026-06-30T00:00:00Z\x00junk",
        "20260630T13000Z",
        "20260630T100Z",
        "20260630T1015305Z",
    ],
    ids=["seconds", "quarter", "minutes", "offset", "extended", "nul", "five", "three", "seven"],
)
def test_add_refuses_an_end_date_it_would_misread(agent, capsys, until):
    code, refused, held = _add_until(agent, capsys, until)
    assert (code, held) == (1, [])
    assert refused["error"]["message"] == "--valid-until must be an ISO 8601 time."


@pytest.mark.parametrize(
    ("until", "stored"),
    [
        ("20270630T130000Z", "2027-06-30T13:00:00+00:00"),
        ("20270630T1300Z", "2027-06-30T13:00:00+00:00"),
        ("2027-06-30T12:00:00+02", "2027-06-30T10:00:00+00:00"),
        ("20270630", None),
    ],
    ids=["compact", "compact_minutes", "hour_offset", "digits"],
)
def test_add_still_reads_every_other_end_date_as_before(agent, capsys, until, stored):
    code, answered, held = _add_until(agent, capsys, until)
    if stored is None:
        assert (code, held) == (1, [])
        assert "--valid-until must include a timezone" in answered["error"]["message"]
        return
    assert code == 0, answered
    assert [at.isoformat() for at in held] == [stored]
