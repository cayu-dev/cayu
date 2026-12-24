"""`cayu inbox recover`: recover an unknown-outcome tool call, locally and on Cayu Cloud."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")

from tests.cli.test_inbox_cli import _json
from tests.core.test_abandoned_session_resume import _replay_provider
from tests.server.test_inbox_recover import _calls, _Charge, _charge_app, _crash

import cayu.cli._inbox_client as inbox_client
import cayu.cli.inbox as inbox_cli
from cayu.cli import main
from cayu.storage import SQLiteSessionStore


def _crashed_project(monkeypatch, tmp_path, reconciler: str, status: str):
    """A project whose charge call crashed and was raised as a recovery item."""

    path = tmp_path / "recover.sqlite"
    ledger = tmp_path / "charges.json"
    _crash(path, ledger, "charge-" + uuid4().hex, reconciler, status)
    recovery_now = datetime.now(UTC) + timedelta(minutes=2)

    async def raise_the_item() -> None:
        app = _charge_app(
            SQLiteSessionStore(path, ownership_clock=lambda: recovery_now),
            _Charge(ledger),
            reconciler,
            _replay_provider(),
            clock=lambda: recovery_now,
        )
        await app.recover_abandoned_sessions(inactive_for_seconds=0)
        await app.aclose()

    asyncio.run(raise_the_item())
    monkeypatch.setattr(
        inbox_cli,
        "resolve_project",
        lambda target, **_kwargs: SimpleNamespace(
            root=tmp_path, target=target or "app:build", service_target=None
        ),
    )
    monkeypatch.setattr(inbox_cli, "project_context", lambda _root: nullcontext())
    monkeypatch.setattr(
        inbox_cli,
        "build_project_app",
        lambda _target, **_kwargs: _charge_app(
            SQLiteSessionStore(path), _Charge(ledger), reconciler, _replay_provider()
        ),
    )
    return ledger


def _the_item(capsys) -> dict:
    assert main(["inbox", "list", "--json"]) == 0
    [item] = _json(capsys)["items"]
    return item


def test_a_local_lookup_recovers_the_call_and_continues_the_session(
    monkeypatch, tmp_path, capsys
) -> None:
    ledger = _crashed_project(monkeypatch, tmp_path, "lookup", "succeeded")
    item = _the_item(capsys)
    assert item["recovery"]["evidence"] == "lookup"

    assert main(["inbox", "show", item["id"]]) == 0
    shown = capsys.readouterr().out
    assert f"cayu inbox recover {item['id']} --reason TEXT" in shown
    assert "(charge_id)" in shown

    with pytest.raises(SystemExit):
        main(["inbox", "recover", item["id"], "--json"])
    capsys.readouterr()
    assert main(["inbox", "recover", item["id"], "--reason", "Ask the bank.", "--json"]) == 0
    recovered = _json(capsys)
    assert recovered["decision"] == "recover"
    settlement = recovered["item"]["settlement"]
    assert (settlement["decision"], settlement["reason"]) == ("recover", "Ask the bank.")
    assert recovered["session_status"] == "completed"
    assert _calls(ledger) == 1

    # The settled item names the receipt the reconciler looked up.
    assert main(["inbox", "show", item["id"], "--json"]) == 0
    evidence = _json(capsys)["item"]["settlement"]["evidence"]
    assert (evidence["receipt_id"], evidence["source"]) == ("ch_1", "reconciler")
    assert main(["inbox", "show", item["id"]]) == 0
    assert "receipt ch_1 (tests.charge, completed, vouched by reconciler)" in (
        capsys.readouterr().out
    )


def test_a_local_structured_lookup_shows_the_receipt_it_settled_on(
    monkeypatch, tmp_path, capsys
) -> None:
    _crashed_project(monkeypatch, tmp_path, "lookup", "succeeded")
    item = _the_item(capsys)
    structured = '{"charge_id": "ch_1"}'
    recover = ["inbox", "recover", item["id"], "--reason", "Saw it.", "--structured", structured]
    assert main(recover) == 0
    capsys.readouterr()
    assert main(["inbox", "show", item["id"], "--json"]) == 0
    evidence = _json(capsys)["item"]["settlement"]["evidence"]
    assert (evidence["receipt_id"], evidence["receipt_schema"], evidence["source"]) == (
        "ch_1",
        "tests.charge",
        "reconciler",
    )


def test_a_local_pointer_from_a_file_settles_an_attested_call(
    monkeypatch, tmp_path, capsys
) -> None:
    _crashed_project(monkeypatch, tmp_path, "attested", "succeeded")
    item = _the_item(capsys)
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"charge_id": "ch_1"}))

    assert (
        main(["inbox", "recover", item["id"], "--reason", "Saw it.", "--outcome", "completed"]) == 1
    )
    assert "--outcome and --message go together" in capsys.readouterr().err
    assert (
        main(
            [
                "inbox",
                "recover",
                item["id"],
                "--reason",
                "Saw it.",
                "--structured",
                "@" + str(evidence),
            ]
        )
        == 0
    )
    assert f"Recovered {item['id']}" in capsys.readouterr().out
    # The person attested to the effect; the receipt says so.
    assert main(["inbox", "show", item["id"]]) == 0
    assert "(tests.charge.attested, completed, vouched by operator)" in capsys.readouterr().out


def test_a_call_no_reconciler_checks_is_refused_before_anything_is_sent(
    monkeypatch, tmp_path, capsys
) -> None:
    _crashed_project(monkeypatch, tmp_path, "none", "succeeded")
    item = _the_item(capsys)
    assert main(["inbox", "show", item["id"]]) == 0
    hint = capsys.readouterr().out
    assert "It can't be recovered here" in hint
    assert "Organization admin" not in hint
    assert main(["inbox", "recover", item["id"], "--reason", "It went through.", "--json"]) == 1
    assert _json(capsys)["error"]["code"] == "not_recoverable"


_RECOVERY = {
    "id": "inbox_r",
    "kind": "recovery",
    "session_id": "s1",
    "agent_name": "bugs",
    "tool_name": "charge_card",
    "title": "Manual recovery required",
    "decisions": ["recover", "dismiss"],
    "recovery": {"evidence": "lookup", "evidence_schema": None, "answer_required": False},
}
_PENDING = {"id": "inbox_r", "kind": "recovery", "status": "pending", "item": _RECOVERY}
_SETTLED = {
    "id": "inbox_r",
    "kind": "recovery",
    "status": "settled",
    "settlement": {"decision": "recover", "decided_by": {"subject": "user_1"}},
}


def _cloud(monkeypatch, settle, states):
    """A Cloud whose settle answers ``settle`` and whose reads go through ``states``.

    A state is a body Cloud answers with, or an ``httpx.Response`` it answers as is.
    """

    import httpx

    import cayu.cli._cloud_api as cloud_api
    import cayu.cli.cloud as cloud_cli

    sent: list[dict] = []
    reads = iter(states)

    def answer(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            state = next(reads)
            return state if isinstance(state, httpx.Response) else httpx.Response(200, json=state)
        sent.append(json.loads(request.content))
        return httpx.Response(settle[0], json=settle[1])

    real_client = httpx.Client
    monkeypatch.setattr(
        cloud_api.httpx,
        "Client",
        lambda **options: real_client(transport=httpx.MockTransport(answer), **options),
    )
    client = cloud_api.CloudApiClient(api_url="https://cloud.example", api_key="k")
    monkeypatch.setattr(cloud_cli, "cloud_client", lambda **_kwargs: client)
    monkeypatch.setattr(cloud_cli, "resolve_application_id", lambda _client, name: name)
    monkeypatch.setattr(inbox_client, "_RECOVER_POLL_SECONDS", 0)
    return sent


def _chosen(monkeypatch, organization: str) -> str:
    """Choose ``organization`` by the variable; the options that name the inbox again."""

    where = "--application 'Month-end close' --context 'my ctx.json'"
    if not organization:
        return where
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", organization)
    return f"{where} --organization {organization}"


_RECOVER = ["inbox", "recover", "inbox_r", "--application", "bugs", "--reason", "Checked."]


@pytest.mark.parametrize("recovery", [_RECOVERY["recovery"], None])
def test_recovery_without_choices_explains_who_can_act(monkeypatch, capsys, recovery):
    state = {**_PENDING, "item": {**_RECOVERY, "decisions": [], "recovery": recovery}}
    sent = _cloud(monkeypatch, (500, {}), [state, state])
    assert main(["inbox", "show", "inbox_r", "--application", "bugs"]) == 0
    hint = " ".join(capsys.readouterr().out.split())
    assert "someone with full access" in hint
    assert "cayu inbox recover" not in hint
    assert "cayu inbox dismiss" not in hint
    assert main([*_RECOVER, "--json"]) == 1
    assert "someone with full access" in _json(capsys)["error"]["message"]
    assert not sent


def test_a_cloud_recovery_sends_the_evidence_and_reads_back_a_slow_check(
    monkeypatch, capsys
) -> None:
    unknown = {
        "detail": {"code": "decision_outcome_unknown", "message": "The Agent didn't answer."}
    }
    sent = _cloud(monkeypatch, (502, unknown), [_PENDING, _PENDING, _SETTLED])
    structured = '{"charge_id": "ch_1"}'
    assert main([*_RECOVER, "--structured", structured, "--json"]) == 0
    assert sent == [
        {"decision": "recover", "reason": "Checked.", "structured": {"charge_id": "ch_1"}}
    ]
    recovered = _json(capsys)
    assert recovered["item"]["settlement"]["decision"] == "recover"


@pytest.mark.parametrize("prefix", [[], ["cloud"]])
@pytest.mark.parametrize("command", ["recover", "dismiss"])
def test_cloud_role_in_help(prefix, command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([*prefix, "inbox", command, "--help"])
    assert exit_info.value.code == 0
    assert "Organization admin or developer" in " ".join(capsys.readouterr().out.split())


def test_cloud_dismissal_guidance_names_the_role_before_sending(monkeypatch, capsys):
    item = {**_RECOVERY, "decisions": ["dismiss"], "recovery": None}
    state = {**_PENDING, "item": item}
    sent = _cloud(monkeypatch, (500, {}), [state, state])
    assert main(["inbox", "show", "inbox_r", "--application", "bugs"]) == 0
    hint = " ".join(capsys.readouterr().out.split())
    assert "Organization admin or developer" in hint
    assert "cayu inbox dismiss inbox_r --reason TEXT --application bugs" in hint
    assert main([*_RECOVER, "--context", "my ctx.json", "--json"]) == 1
    message = _json(capsys)["error"]["message"]
    assert "Organization admin or developer" in message
    assert "their own login for the same Cloud and Organization" in message
    assert "replace --context" in message
    assert "--application bugs --context 'my ctx.json'" in message
    assert not sent


def test_an_older_cloud_says_it_cant_recover(monkeypatch, capsys) -> None:
    refused = {
        "detail": [
            {"loc": ["body", "decision"], "msg": "Input should be ...", "type": "literal_error"}
        ]
    }
    _cloud(monkeypatch, (422, refused), [_PENDING])
    assert main([*_RECOVER, "--json"]) == 1
    error = _json(capsys)["error"]
    assert error["code"] == "recover_unsupported"
    assert "This Cayu Cloud can't recover a tool call yet." in error["message"]
    assert "Organization admin or developer" in error["message"]


def test_an_agent_that_cant_recover_shows_clouds_message(monkeypatch, capsys) -> None:
    message = "The Agent refused to recover this item: its Cayu may not recover tool calls yet."
    _cloud(
        monkeypatch,
        (422, {"detail": {"code": "recover_unsupported", "message": message}}),
        [_PENDING],
    )
    assert main([*_RECOVER, "--json"]) == 1
    error = _json(capsys)["error"]
    assert error["code"] == "recover_unsupported"
    assert message in error["message"]
    assert "This Cayu Cloud" not in error["message"]


def test_recover_unsupported_reads_plainly_without_clouds_message() -> None:
    import httpx

    import cayu.cli._cloud_api as cloud_api

    refused = cloud_api._rejection(
        httpx.Response(422, json={"detail": {"code": "recover_unsupported"}})
    )
    assert refused.code == "recover_unsupported"
    assert "its Cayu may not recover tool calls from the inbox yet" in str(refused)


def test_an_older_clouds_refusal_of_another_decision_is_not_about_recovering() -> None:
    import cayu.cli._cloud_api as cloud_api

    refused = cloud_api.CloudApiError(
        "api_request_rejected",
        "Cayu Cloud API returned HTTP 422.",
        status_code=422,
        rejected_fields=(("body.decision", "literal_error"),),
    )
    assert inbox_client._cloud_refusal(refused, {"decision": "acknowledge"}).code == "http_422"
    assert inbox_client._cloud_refusal(refused, {"decision": "recover"}).code == (
        "recover_unsupported"
    )


def test_a_check_that_leaves_the_call_unknown_names_the_new_item(monkeypatch, capsys) -> None:
    again = {**_PENDING, "id": "inbox_r2", "item": {**_RECOVERY, "id": "inbox_r2"}}
    detail = {"code": "outcome_still_unknown", "message": "Nothing found.", "item": again}
    _cloud(monkeypatch, (409, {"detail": detail}), [_PENDING])
    assert main(_RECOVER) == 1
    assert "It waits again as inbox_r2." in capsys.readouterr().err


def test_a_slow_check_read_back_through_errors_and_another_persons_settlement(
    monkeypatch, capsys
) -> None:
    import httpx

    unknown = {"detail": {"code": "decision_outcome_unknown", "message": "No answer."}}
    dismissed = {**_SETTLED, "settlement": {"decision": "dismiss", "decided_by": {"subject": "b"}}}
    # The first read back fails; the CLI reads again.
    _cloud(monkeypatch, (502, unknown), [_PENDING, httpx.Response(503), _PENDING, dismissed])
    assert main([*_RECOVER, "--json"]) == 1
    refused = _json(capsys)
    assert refused["error"]["code"] == "already_settled"
    assert refused["item"]["settlement"]["decision"] == "dismiss"


def test_a_superseded_item_stops_the_read_back_and_names_its_replacement(
    monkeypatch, capsys
) -> None:
    unknown = {"detail": {"code": "decision_outcome_unknown", "message": "No answer."}}
    superseded = {**_PENDING, "status": "superseded", "session_id": "s1"}
    again = {**_RECOVERY, "id": "inbox_r2", "status": "pending"}
    listing = {"items": [again], "agents": [], "next_cursor": None, "complete": True}
    # Nothing is read after the replacement lookup: another read of the old id would fail.
    _cloud(monkeypatch, (502, unknown), [_PENDING, superseded, listing])
    assert main(_RECOVER) == 1
    assert "it waits again as inbox_r2." in capsys.readouterr().err


@pytest.mark.parametrize("organization", ["", "org_demo"])
def test_an_unconfirmed_recovery_points_back_to_the_same_cloud_inbox(
    monkeypatch, capsys, organization: str
) -> None:
    import itertools

    import httpx

    unknown = {"detail": {"code": "decision_outcome_unknown", "message": "No answer."}}
    _cloud(
        monkeypatch,
        (502, unknown),
        itertools.chain([_PENDING], itertools.repeat(httpx.Response(503))),
    )
    where = _chosen(monkeypatch, organization)
    monkeypatch.setattr(inbox_client, "_RECOVER_WAIT_SECONDS", 0.05)
    recover = ["inbox", "recover", "inbox_r", "--reason", "Checked."]
    assert main([*recover, "--application", "Month-end close", "--context", "my ctx.json"]) == 1
    error = capsys.readouterr().err
    assert "isn't settled" not in error
    assert "Couldn't confirm whether the item settled." in error
    assert f"`cayu inbox show inbox_r {where}`" in error
    assert f"`cayu inbox list --session SESSION_ID {where}`" in error


@pytest.mark.parametrize("organization", ["", "org_demo"])
def test_recovery_hints_keep_the_quoted_inbox_options(
    monkeypatch, capsys, organization: str
) -> None:
    structured = {
        **_PENDING,
        "item": {
            **_RECOVERY,
            "recovery": {
                "evidence": "structured",
                "evidence_schema": {"properties": {"charge_id": {"type": "string"}}},
                "answer_required": False,
            },
        },
    }
    _cloud(monkeypatch, (500, {}), [structured])
    where = _chosen(monkeypatch, organization)
    show = ["inbox", "show", "inbox_r", "--application", "Month-end close"]
    assert main([*show, "--context", "my ctx.json"]) == 0
    assert (
        "The tool's reconciler checks the effect you name with --structured JSON naming the "
        f"effect (charge_id): `cayu inbox recover inbox_r --reason TEXT --structured JSON "
        f"{where}`."
    ) in " ".join(capsys.readouterr().out.split())


def test_local_hints_keep_the_target_and_reviewer(monkeypatch, tmp_path, capsys) -> None:
    _crashed_project(monkeypatch, tmp_path, "none", "succeeded")
    item = _the_item(capsys)
    options = ["--target", "payments:build", "--reviewer", "local:ops lead"]
    assert main(["inbox", "show", item["id"], *options]) == 0
    assert (
        f"`cayu inbox dismiss {item['id']} --reason TEXT --target payments:build "
        "--reviewer 'local:ops lead'`."
    ) in " ".join(capsys.readouterr().out.split())
