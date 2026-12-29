"""The routes for calls whose charge isn't known, at the server's own boundary."""

from __future__ import annotations

import base64
from decimal import Decimal

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from pydantic import SecretStr
from tests.runtime.test_pending_request_charges import Provider, limit

from cayu import AgentSpec, CayuApp
from cayu.budgets import BudgetPolicy
from cayu.budgets.base import InMemoryBudgetLedger
from cayu.messages import Message
from cayu.runtime._event_projection import public_event_envelope_alias
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.server import ServerConfig, create_server
from cayu.sessions.base import RunRequest
from cayu.storage import SQLiteSessionStore
from cayu.vaults.redaction import REDACTED_SECRET, SecretRedactor

_CHARGES = "/api/budgets/request-charges"
_PRIVATE = "private-example-session"
#: A secret that is also a part of an amount.
_DIGITS = "98765"
_KEY = base64.urlsafe_b64encode(bytes(range(32))).decode().rstrip("=")
_CODEC = PublicAuthorityAliasCodec(
    PublicAuthorityAliasKeyring(active_key_id="test", keys={"test": SecretStr(_KEY)})
)


@pytest.fixture
def served(tmp_path):
    """A server that shows its one session, and so its causal budget key, as an alias.

    The id became a secret after the session ran: a new session isn't started under one.
    """

    store = SQLiteSessionStore(tmp_path / "state.sqlite", public_authority_alias_codec=_CODEC)
    ledger = InMemoryBudgetLedger()
    cap = limit("1").model_copy(update={"scope": "causal", "key": _PRIVATE})

    def app(**options) -> CayuApp:
        made = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            enable_logging=False,
            budget_policy=BudgetPolicy(limits=(cap,)),
            **options,
        )
        made.register_provider(Provider(charges={"r0": "0.0004"}), default=True)
        made.register_agent(AgentSpec(name="assistant", model="model"))
        return made

    async def one_call() -> None:
        request = RunRequest(
            agent_name="assistant", session_id=_PRIVATE, messages=[Message.text("user", "go")]
        )
        async for _ in app().run(request):
            pass

    serving = app(secret_redactor=SecretRedactor([_PRIVATE, _DIGITS]))
    with TestClient(create_server(serving, config=ServerConfig.local_development())) as client:
        client.portal.call(one_call)
        yield client, ledger
        client.portal.call(store.close)


def test_a_secret_in_what_somebody_wrote_is_not_shown(served) -> None:
    client, ledger = served
    [session] = client.get("/api/sessions").json()["sessions"]
    params = {"scope": "causal", "key": session["id"], "include_settled": True}
    [call] = client.get(_CHARGES, params=params).json()["calls"]
    ref = {"reservation_id": call["reservation_id"], "request_id": "r0"}

    async def by_hand():
        # Without the application that knows the secret, as the command does on a store.
        return await ledger.settle_request_charge(
            **ref, amount=None, settled_by=_PRIVATE, reason=f"invoice for {_PRIVATE}"
        )

    assert client.portal.call(by_hand).changed
    settle = ref | {"amount": "0.0005", "reason": "invoice"}
    listed = client.get(_CHARGES, params=params)
    asked = client.post(_CHARGES + "/ask", json=ref)
    settled = client.post(_CHARGES + "/settle", json=settle)
    for answer in (listed.json()["calls"][0], asked.json(), settled.json()):
        assert answer["reason"] == f"invoice for {REDACTED_SECRET}"
        assert answer["settled_by"] == REDACTED_SECRET
    assert _PRIVATE not in listed.text + asked.text + settled.text


def test_a_secret_in_a_new_reason_is_not_kept(served) -> None:
    client, ledger = served
    [session] = client.get("/api/sessions").json()["sessions"]
    params = {"scope": "causal", "key": session["id"]}
    [call] = client.get(_CHARGES, params=params).json()["calls"]
    ref = {"reservation_id": call["reservation_id"], "request_id": "r0"}
    amount = f"0.00{_DIGITS}"
    settle = ref | {"amount": amount, "reason": f"invoice for {_PRIVATE}"}
    settled = client.post(_CHARGES + "/settle", json=settle)
    assert (settled.json()["changed"], _PRIVATE in settled.text) == (True, False)
    # An amount is no text: it stays what was settled.
    listed = client.get(_CHARGES, params=params | {"include_settled": True})
    asked = client.post(_CHARGES + "/ask", json=ref)
    assert settled.json()["amount"] == amount
    assert [row["charged"] for row in (listed.json()["calls"][0], asked.json())] == [amount] * 2
    kept = client.portal.call(
        lambda: ledger.list_late_request_charges(scope="causal", key=_PRIVATE, include_settled=True)
    )
    assert kept.entries[0].reason == f"invoice for {REDACTED_SECRET}"


def test_a_session_shown_as_an_alias_is_one_here_too(served) -> None:
    client, _ = served
    [session] = client.get("/api/sessions").json()["sessions"]
    alias = session["causal_budget_id"]
    assert alias == session["id"] != _PRIVATE

    listed = client.get(_CHARGES, params={"scope": "causal", "key": alias})
    [call] = listed.json()["calls"]
    assert (call["request_id"], call["session_id"]) == ("r0", alias)
    ref = {"reservation_id": call["reservation_id"], "request_id": "r0"}
    asked = client.post(_CHARGES + "/ask", json=ref)
    assert (asked.json()["session_id"], Decimal(asked.json()["charged"])) == (
        alias,
        Decimal("0.0004"),
    )
    settle = ref | {"amount": "0.0005", "reason": "invoice"}
    settled = client.post(_CHARGES + "/settle", json=settle)
    # The provider was first, so its amount stays.
    assert (settled.json()["changed"], Decimal(settled.json()["amount"])) == (
        False,
        Decimal("0.0004"),
    )
    assert _PRIVATE not in listed.text + asked.text + settled.text

    other = public_event_envelope_alias("another-session", field_name="session_id", codec=_CODEC)
    unknown = client.get(_CHARGES, params={"scope": "causal", "key": other})
    assert unknown.status_code == 409 and "not found" in unknown.json()["detail"]


def test_a_call_that_is_not_named_is_refused(served) -> None:
    client, _ = served
    alias = client.get("/api/sessions").json()["sessions"][0]["id"]
    params = {"scope": "causal", "key": alias}
    reservation = client.get(_CHARGES, params=params).json()["calls"][0]["reservation_id"]
    for ref in (("", "r0"), (reservation, "")):
        body = {"reservation_id": ref[0], "request_id": ref[1]}
        assert client.post(_CHARGES + "/ask", json=body).status_code == 422
        settle = body | {"amount": None, "reason": "invoice"}
        assert client.post(_CHARGES + "/settle", json=settle).status_code == 422
    assert client.get(_CHARGES, params={"scope": "causal"}).status_code == 422
    missing = {"reservation_id": reservation, "request_id": "r9"}
    assert client.post(_CHARGES + "/ask", json=missing).status_code == 404
