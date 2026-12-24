"""`cayu cloud inbox` lists what Agents wait on a person for and decides it through Cloud."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import main
from cayu.cli._cloud_inbox import DECISIONS

cloud = _cloud

_ME = "/v1/me"
_ORGANIZATIONS = "/v1/me/organizations"
_APPS = "/v1/applications?lifecycle=all"
_AGENTS = {"items": [{"id": "month-end-close", "name": "Month-end close"}]}
_INBOX = "/v1/applications/month-end-close/inbox"
_IDENTITY = httpx.Response(200, json={"organization_id": "org_1"})
_NAMED = httpx.Response(200, json={"items": [{"id": "org_1", "name": "Acme"}]})
_SETTLED = {"settled": True, "replayed": False, "item": {"status": "settled"}}


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "inbox", *arguments])
    return code, json.loads(capsys.readouterr().out)


def _writes(fake: Any) -> list[tuple[str, object, str | None]]:
    return [
        (
            request.url.raw_path.decode(),
            json.loads(request.content) if request.content else None,
            request.headers.get("Idempotency-Key"),
        )
        for request in fake.requests
        if request.method == "POST"
    ]


class _AnyQuery(dict):
    """Routes that answer a path whatever its query, beside the exact ones."""

    def __init__(self, exact: dict[Any, Any], by_path: dict[tuple[str, str], Any]) -> None:
        super().__init__(exact)
        self.by_path = by_path

    def __missing__(self, key: tuple[str, str]) -> Any:
        method, raw_path = key
        return self.by_path[(method, raw_path.partition("?")[0])]


@pytest.mark.parametrize("prefix", [[], ["cloud"]])
def test_only_deny_help_suggests_an_optional_correction(prefix, capsys) -> None:
    for decision in ("deny", "approve"):
        with pytest.raises(SystemExit) as raised:
            main([*prefix, "inbox", decision, "--help"])
        assert raised.value.code == 0
        help_text = " ".join(capsys.readouterr().out.split())
        assert ("If case review is on" in help_text) == (decision == "deny")
        if decision == "deny":
            assert "correct answer in the requested format" in help_text
            assert "explain why" in help_text


def test_help_lists_every_inbox_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "inbox", "--help"])

    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for command in ("list", "count", "mark-read", "mark-unread", "show", *DECISIONS, "decisions"):
        assert command in help_text
    assert "cayu inbox --application NAME" in help_text


def test_list_reads_clouds_records_or_the_agents_without_an_organization_check(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = {
        "as_of": "2026-01-02T03:04:05+00:00",
        "items": [{"source": "agent", "kind": "approval", "item_id": "inbox_1", "title": None}],
        "products": {},
    }
    fake = cloud(
        {
            ("GET", "/v1/inbox/rows"): httpx.Response(200, json=rows),
            ("GET", "/v1/inbox/count"): httpx.Response(200, json={"waiting": 1}),
            ("GET", "/v1/inbox"): httpx.Response(
                200, json={"items": [{"id": "inbox_1"}], "agents": [], "complete": True}
            ),
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", _INBOX): httpx.Response(200, json={"items": [], "complete": True}),
            ("GET", f"{_INBOX}/inbox%2F2"): httpx.Response(
                200, json={"id": "inbox/2", "status": "pending"}
            ),
        }
    )

    code, everything = _run(["list"], capsys)
    assert (code, everything["operation"]) == (0, "inbox.list"), everything
    assert everything["result"] == rows
    code, count = _run(["count"], capsys)
    assert (code, count["operation"], count["result"]) == (0, "inbox.count", {"waiting": 1})
    # Neither asked an Agent anything.
    assert [request.url.path for request in fake.requests] == ["/v1/inbox/rows", "/v1/inbox/count"]

    code, asked = _run(["list", "--from-agents"], capsys)
    assert (code, asked["result"]["items"]) == (0, [{"id": "inbox_1"}]), asked

    code, one = _run(["list", "--application", "Month-end close"], capsys)
    assert (code, one["result"]["complete"]) == (0, True), one

    code, shown = _run(["show", "inbox/2", "--application", "month-end-close"], capsys)
    assert (code, shown["operation"], shown["result"]["status"]) == (0, "inbox.show", "pending")

    assert "organization" not in everything and "organization" not in shown
    assert all(request.url.path not in {_ME, _ORGANIZATIONS} for request in fake.requests)


@pytest.mark.parametrize("command", ["list", "count"])
def test_a_cloud_without_its_own_records_says_how_to_read_the_agents(
    cloud, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    path = "/v1/inbox/rows" if command == "list" else "/v1/inbox/count"
    cloud({("GET", path): httpx.Response(404, json={"detail": "Not Found"})})

    code, refused = _run([command], capsys)

    assert (code, refused["error"]["category"]) == (2, "inbox_records_unsupported"), refused
    assert "--from-agents" in refused["error"]["message"]


@pytest.mark.parametrize("status", [404, 405])
def test_a_refusal_with_its_own_reason_is_not_taken_for_a_missing_route(
    cloud, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    refusal = {"detail": {"code": "membership_missing", "message": "You are not a member."}}
    cloud({("GET", "/v1/inbox/rows"): httpx.Response(status, json=refusal)})

    code, refused = _run(["list"], capsys)

    assert code != 0
    assert refused["error"]["category"] != "inbox_records_unsupported", refused


def test_unread_lists_what_the_person_has_not_opened_and_marking_sends_the_rows(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    opened, new = {"id": "row-1", "seen": True}, {"id": "row-2", "seen": False}
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", "/v1/inbox/rows"): httpx.Response(200, json={"items": [opened, new]}),
            ("POST", "/v1/inbox/seen"): httpx.Response(200, json={"waiting": 2, "unseen": 0}),
        }
    )

    code, unread = _run(["list", "--unread"], capsys)
    assert (code, unread["result"]["items"]) == (0, [new]), unread

    for command, seen in (("mark-read", True), ("mark-unread", False)):
        # A mark is kept in one Organization, so the command names it and says where it acted.
        code, marked = _run([command, "row-1", "row-2", "--organization", "org_test"], capsys)
        assert (code, marked["operation"]) == (0, f"inbox.{command}"), marked
        assert marked["result"] == {"waiting": 2, "unseen": 0}
        assert marked["organization"]["id"] == "org_test", marked
        sent = json.loads(fake.requests[-1].content)
        assert sent == {"ids": ["row-1", "row-2"], "seen": seen}


@pytest.mark.parametrize("command", [["list", "--unread"], ["mark-read", "row-1"]])
def test_a_cloud_that_keeps_no_marks_says_so(
    cloud, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", "/v1/inbox/rows"): httpx.Response(200, json={"items": [{"id": "row-1"}]}),
            ("POST", "/v1/inbox/seen"): httpx.Response(405, json={"detail": "Method Not Allowed"}),
        }
    )

    code, refused = _run(command, capsys)

    assert (code, refused["error"]["category"]) == (2, "inbox_marks_unsupported"), refused


def test_fyi_lists_only_what_has_nothing_to_decide(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    waiting, notice = {"id": "row-1", "fyi": False}, {"id": "row-2", "fyi": True}
    cloud({("GET", "/v1/inbox/rows"): httpx.Response(200, json={"items": [waiting, notice]})})

    code, listed = _run(["list", "--fyi"], capsys)

    assert (code, listed["result"]["items"]) == (0, [notice]), listed


def test_a_cloud_that_does_not_say_what_only_informs_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", "/v1/inbox/rows"): httpx.Response(200, json={"items": [{"id": "row-1"}]})})

    code, refused = _run(["list", "--fyi"], capsys)

    assert (code, refused["error"]["category"]) == (2, "inbox_fyi_unsupported"), refused


def test_an_api_key_has_opened_nothing_to_list_by(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    key = {"organization_id": "org_1", "authentication": "api_key"}
    rows = {"items": [{"id": "row-1", "seen": False}]}
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=key),
            ("GET", "/v1/inbox/rows"): httpx.Response(200, json=rows),
        }
    )

    code, refused = _run(["list", "--unread"], capsys)
    assert (code, refused["error"]["category"]) == (2, "person_required"), refused
    code, listed = _run(["list"], capsys)
    assert (code, listed["result"]) == (0, rows), listed


def test_list_takes_one_agent_or_all_of_them(capsys: pytest.CaptureFixture[str]) -> None:
    code, refused = _run(["list", "--from-agents", "--application", "month-end-close"], capsys)

    assert (code, refused["error"]["category"]) == (2, "invalid_input")


@pytest.mark.parametrize(
    ("flag", "ids"),
    [("--from-records", ["row-1", "row-2"]), ("--unread", ["row-2"]), ("--fyi", ["row-1"])],
)
def test_one_agents_rows_come_from_clouds_records_without_waking_it(
    cloud, capsys: pytest.CaptureFixture[str], flag: str, ids: list[str]
) -> None:
    agent = "month-end-close"
    rows = {
        "items": [
            {"id": "row-1", "application_id": agent, "seen": True, "fyi": True},
            {"id": "row-2", "application_id": agent, "seen": False, "fyi": False},
            # A Cloud that predates the filter lists every Agent's.
            {"id": "row-3", "application_id": "other", "seen": False, "fyi": True},
            {"id": "row-4", "application_id": None, "seen": False, "fyi": True},
        ],
        "unlisted": {agent: ["notices"], "other": ["knowledge"]},
    }
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("GET", f"/v1/inbox/rows?application_id={agent}"): httpx.Response(200, json=rows),
        }
    )

    code, listed = _run(["list", "--application", "Month-end close", flag], capsys)

    assert code == 0, listed
    assert [item["id"] for item in listed["result"]["items"]] == ids
    assert listed["result"]["unlisted"] == {agent: ["notices"]}
    assert all(request.url.path != _INBOX for request in fake.requests)


def test_each_decision_is_settled_on_the_agent_under_a_key(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    changed = tmp_path / "arguments.json"
    changed.write_text(json.dumps({"vendor": "Example Vendor"}))
    answer = tmp_path / "answer.txt"
    answer.write_text("Yes, hold it.")
    routes = {
        ("GET", _ME): _IDENTITY,
        ("GET", _ORGANIZATIONS): _NAMED,
        ("GET", _APPS): httpx.Response(200, json=_AGENTS),
    }
    for item in ("a", "b", "c", "r", "d", "e", "f", "n"):
        routes[("POST", f"{_INBOX}/{item}/settle")] = httpx.Response(200, json=_SETTLED)
    fake = cloud(routes)
    agent = ["--application", "Month-end close"]

    for arguments in (
        ["approve", "a", *agent, "--reason", "Recoded.", "--arguments-file", str(changed)],
        ["deny", "b", *agent, "--idempotency-key", "deny-1"],
        ["answer", "c", *agent, "--answer-file", str(answer)],
        ["recover", "r", *agent, "--reason", "Checked Slack."],
        ["dismiss", "d", *agent, "--reason", "The run ended long ago."],
        ["keep", "e", *agent],
        ["drop", "f", *agent],
        ["acknowledge", "n", *agent, "--reason", "Rotated the key."],
    ):
        code, output = _run(arguments, capsys)
        assert code == 0, output
        assert output["operation"] == f"inbox.{arguments[0]}"
        assert output["organization"]["id"] == "org_test"
        assert output["result"]["settled"] is True

    writes = _writes(fake)
    assert [(path, body) for path, body, _key in writes] == [
        (
            f"{_INBOX}/a/settle",
            {
                "decision": "approve",
                "reason": "Recoded.",
                "arguments": {"vendor": "Example Vendor"},
            },
        ),
        (f"{_INBOX}/b/settle", {"decision": "deny"}),
        (f"{_INBOX}/c/settle", {"decision": "answer", "answer": "Yes, hold it."}),
        (f"{_INBOX}/r/settle", {"decision": "recover", "reason": "Checked Slack."}),
        (f"{_INBOX}/d/settle", {"decision": "dismiss", "reason": "The run ended long ago."}),
        (f"{_INBOX}/e/settle", {"decision": "keep"}),
        (f"{_INBOX}/f/settle", {"decision": "drop"}),
        (f"{_INBOX}/n/settle", {"decision": "acknowledge", "reason": "Rotated the key."}),
    ]
    keys = [key for _path, _body, key in writes]
    assert keys[1] == "deny-1"
    for key, decision in zip(keys, DECISIONS, strict=True):
        assert key is not None
        if decision != "deny":
            assert key.startswith(f"inbox-{decision}-")


def test_a_refused_decision_names_its_code_key_and_the_items_state(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", f"{_INBOX}/a/settle"): httpx.Response(
                409,
                json={
                    "detail": {
                        "code": "already_settled",
                        "message": "Someone decided this first.",
                        "item": {"status": "settled", "settlement": {"decision": "deny"}},
                    }
                },
            ),
        }
    )

    code, output = _run(["approve", "a", "--application", "month-end-close"], capsys)

    assert code == 2
    assert output["error"]["code"] == "already_settled"
    assert output["error"]["idempotency_key"].startswith("inbox-approve-")
    assert output["error"]["item"]["settlement"]["decision"] == "deny"


@pytest.mark.parametrize(
    ("status", "detail"),
    [
        (409, {"code": "notice_decisions_off", "message": "Acknowledge it in the Agent's app."}),
        # One that predates the decision.
        (422, [{"loc": ["body", "decision"], "type": "literal_error", "msg": "Unknown"}]),
    ],
)
def test_a_cloud_that_does_not_carry_a_notices_decision_says_so_by_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, detail: object
) -> None:
    cloud(_settle_routes(httpx.Response(status, json={"detail": detail})))

    code, output = _run(["acknowledge", "r", "--application", "month-end-close"], capsys)

    assert (code, output["error"]["code"]) == (2, "notice_decisions_off"), output
    assert "Acknowledge it in the Agent's" in output["error"]["message"]


def _settle_routes(answer: httpx.Response) -> dict[tuple[str, str], httpx.Response]:
    return {
        ("GET", _ME): _IDENTITY,
        ("GET", _ORGANIZATIONS): _NAMED,
        ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        ("POST", f"{_INBOX}/r/settle"): answer,
    }


_RECOVER = ["recover", "r", "--application", "month-end-close", "--reason", "Checked Slack."]


def test_recover_sends_the_evidence_cayu_inbox_recover_takes(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    effect = tmp_path / "effect.json"
    effect.write_text(json.dumps({"channel": "C0123", "ts": "1.2", "thread_ts": None}))
    fake = cloud(_settle_routes(httpx.Response(200, json=_SETTLED)))

    for evidence in (
        ["--structured", f"@{effect}"],
        ["--structured", '{"charge_id": "ch_1"}', "--answer", "Hold it."],
        ["--outcome", "failed", "--message", "The export never ran."],
    ):
        code, output = _run([*_RECOVER, *evidence], capsys)
        assert (code, output["operation"]) == (0, "inbox.recover"), output
        assert output["result"]["settled"] is True
        assert output["idempotency_key"].startswith("inbox-recover-")

    recovered = {"decision": "recover", "reason": "Checked Slack."}
    assert [body for _path, body, _key in _writes(fake)] == [
        {**recovered, "structured": {"channel": "C0123", "ts": "1.2", "thread_ts": None}},
        {**recovered, "structured": {"charge_id": "ch_1"}, "answer": "Hold it."},
        {**recovered, "outcome": "failed", "message": "The export never ran."},
    ]


@pytest.mark.parametrize(
    ("evidence", "said"),
    [
        (["--outcome", "completed"], "--outcome and --message go together."),
        (["--structured", "[1]"], "--structured must be a JSON object."),
        (["--structured", "{"], "--structured must be a JSON object or @FILE."),
        (["--answer", "  "], "--answer must be 1 to 16384 characters and not blank."),
        (["--reason", "   "], "--reason must be 1 to 4096 characters and not blank."),
        (["--reason", "x" * 4097], "--reason must be 1 to 4096 characters and not blank."),
    ],
)
def test_recover_refuses_evidence_before_sending(
    cloud, capsys: pytest.CaptureFixture[str], evidence: list[str], said: str
) -> None:
    fake = cloud(_settle_routes(httpx.Response(200, json=_SETTLED)))

    code, output = _run([*_RECOVER, *evidence], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert said in output["error"]["message"]
    # Refused before Cayu Cloud is called at all, as `cayu inbox recover` refuses it.
    assert fake.requests == []


def test_recover_shows_clouds_refusal_for_an_agent_that_cant_recover(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "The Agent refused to recover this item: its Cayu may not recover tool calls yet."
    refused = {"detail": {"code": "recover_unsupported", "message": message}}
    cloud(_settle_routes(httpx.Response(422, json=refused)))

    code, output = _run(_RECOVER, capsys)

    assert (code, output["error"]["code"]) == (2, "recover_unsupported")
    assert message in output["error"]["message"]
    assert output["error"]["idempotency_key"].startswith("inbox-recover-")


def test_recover_says_an_older_cloud_cant_recover(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    invalid = {"loc": ["body", "decision"], "msg": "Input should be ...", "type": "literal_error"}
    cloud(_settle_routes(httpx.Response(422, json={"detail": [invalid]})))

    code, output = _run(_RECOVER, capsys)

    assert (code, output["error"]["code"]) == (2, "recover_unsupported")
    assert "This Cayu Cloud can't recover a tool call yet." in output["error"]["message"]
    assert output["error"]["idempotency_key"].startswith("inbox-recover-")


def test_recover_names_the_new_item_a_call_left_unknown_waits_as(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    again = {"id": "inbox_r2", "status": "pending", "item": {"id": "inbox_r2"}}
    detail = {"code": "outcome_still_unknown", "message": "Nothing found.", "item": again}
    cloud(_settle_routes(httpx.Response(409, json={"detail": detail})))

    code, output = _run(_RECOVER, capsys)

    assert (code, output["error"]["code"]) == (2, "outcome_still_unknown")
    assert output["error"]["item"]["id"] == "inbox_r2"


def test_approve_refuses_arguments_that_are_not_a_json_object_before_sending(
    cloud, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    changed = tmp_path / "arguments.json"
    changed.write_text("[1]")
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
        }
    )

    code, output = _run(
        ["approve", "a", "--application", "month-end-close", "--arguments-file", str(changed)],
        capsys,
    )

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert _writes(fake) == []


def test_a_decision_needs_its_agent(capsys: pytest.CaptureFixture[str]) -> None:
    code, output = _run(["keep", "a"], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")
    assert "--application" in output["error"]["message"]


def test_decisions_sends_its_filters_and_paging(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    seen: list[httpx.QueryParams] = []

    def records(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params)
        return httpx.Response(
            200, json={"items": [], "next_cursor": None, "filters": {"outcome": ["failed"]}}
        )

    fake = cloud({("GET", _APPS): httpx.Response(200, json=_AGENTS)})
    # Every query reaches the same records; the test reads what each request asked for.
    fake.routes = _AnyQuery(fake.routes, {("GET", "/v1/inbox/decisions"): records})

    code, everything = _run(["decisions"], capsys)
    assert (code, everything["operation"]) == (0, "inbox.decisions"), everything

    code, output = _run(
        [
            "decisions",
            "--application",
            "month-end-close",
            "--since",
            "2026-11-05T17:00:00Z",
            "--outcome",
            "failed",
            "--outcome",
            "refused",
            "--session",
            "close-september",
            "--limit",
            "10",
            "--cursor",
            "c1",
        ],
        capsys,
    )
    assert code == 0, output
    assert seen[0] == httpx.QueryParams()
    assert seen[1].get_list("outcome") == ["failed", "refused"]
    assert (seen[1]["since"], seen[1]["application_id"], seen[1]["limit"]) == (
        "2026-11-05T17:00:00+00:00",
        "month-end-close",
        "10",
    )


def test_a_decision_says_who_makes_it_and_records_are_chosen_by_that(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _ME): _IDENTITY,
            ("GET", _ORGANIZATIONS): _NAMED,
            ("GET", _APPS): httpx.Response(200, json=_AGENTS),
            ("POST", f"{_INBOX}/a/settle"): httpx.Response(200, json=_SETTLED),
            ("GET", "/v1/inbox/decisions?actor_type=agent&acting_agent=codex"): httpx.Response(
                200,
                json={
                    "items": [],
                    "next_cursor": None,
                    "filters": {"actor_type": "agent", "acting_agent": "codex"},
                },
            ),
            ("GET", "/v1/inbox/decisions?actor_type=person"): httpx.Response(
                200, json={"items": [], "next_cursor": None, "filters": {"since": None}}
            ),
        }
    )
    approve = ["approve", "a", "--application", "Month-end close"]
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s-1")
    for arguments, said in (
        (approve, "agent:claude-code:s-1"),
        ([*approve, "--acting-agent", "helper:7"], "agent:helper:7"),
    ):
        code, output = _run(arguments, capsys)
        assert code == 0, output
        assert fake.requests[-1].headers["X-Cayu-Actor"] == said

    code, chosen = _run(["decisions", "--actor-type", "agent", "--acting-agent", "codex"], capsys)
    assert code == 0, chosen
    # A Cloud that applies its other filters but not this one would list everyone's.
    code, refused = _run(["decisions", "--actor-type", "person"], capsys)
    assert (code, refused["error"]["category"]) == (2, "decision_filters_unsupported"), refused
    assert "--actor-type" in refused["error"]["message"]


def test_decisions_refuses_filters_a_cloud_did_not_apply(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    ignored = httpx.Response(200, json={"items": [{"id": "dec_1"}], "next_cursor": None})
    cloud(
        {
            ("GET", "/v1/inbox/decisions?item_id=a"): ignored,
            ("GET", "/v1/inbox/decisions?actor_type=agent"): ignored,
        }
    )

    for flag, value in (("--item", "a"), ("--actor-type", "agent")):
        code, output = _run(["decisions", flag, value], capsys)

        assert code == 2
        assert output["error"]["category"] == "decision_filters_unsupported"
        assert flag in output["error"]["message"]


def test_decisions_sends_a_large_limit_and_shows_clouds_refusal(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = [{"loc": ["query", "limit"], "msg": "Input is past a fake bound", "type": "x"}]
    fake = cloud(
        {("GET", "/v1/inbox/decisions?limit=100000"): httpx.Response(422, json={"detail": detail})}
    )

    code, output = _run(["decisions", "--limit", "100000"], capsys)

    assert code == 2 and len(fake.requests) == 1
    assert "Input is past a fake bound" in output["error"]["message"]


@pytest.mark.parametrize("limit", ["0", "-1", "many"])
def test_decisions_refuses_a_limit_that_is_not_positive(
    limit: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, output = _run(["decisions", "--limit", limit], capsys)

    assert (code, output["error"]["category"]) == (2, "invalid_input")


def test_decisions_help_states_no_page_size_of_clouds(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "inbox", "decisions", "--help"])

    help_text = " ".join(capsys.readouterr().out.split())
    assert "Cayu Cloud decides when it is left out" in help_text and "100" not in help_text
