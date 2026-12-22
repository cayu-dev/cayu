"""An inbox list read with ``review_purpose`` says what each approval is about, per person."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
pytest.importorskip("jwt")

from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient
from tests.server.test_inbox_protected_review_proxy import _keyring
from tests.server.test_proxy_identity import FakeJwks, _as, _auth, _token
from tests.server.test_server_inbox import _app, _pause

from cayu.approvals import ToolArgumentReview
from cayu.server import ServerConfig, create_server


def test_each_person_sees_the_line_their_own_review_shows() -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    alice = _as(_token(key, role="member", sub="alice"))
    bob = _as(_token(key, role="member", sub="bob"))
    policy = ToolArgumentReview(
        {"record": ("note",)},
        purpose="inbox",
        authorize_recipient=lambda context, **_: context.recipient == "alice",
    )
    app = _app(
        human_review_policy=policy,
        public_authority_alias_keyring=_keyring(),
    )
    server = create_server(app, config=ServerConfig.protected(_auth(FakeJwks(key))))
    with TestClient(server) as client:
        _pause(client, app, "reviewed", "approver")

        def listed(who, **params):
            answer = client.get("/api/inbox", params=params, headers=who)
            assert answer.status_code == 200, answer.text
            assert answer.headers["cache-control"] == "private, no-store"
            [item] = answer.json()["items"]
            return item

        # Nothing is read of a review unless the list asks for it.
        plain = listed(alice)
        assert plain["review"] is None
        item = listed(alice, review_purpose="inbox")
        assert item["review"] == {
            "status": "permitted",
            "label": "note",
            "text": "proposed",
            "calls": 1,
        }
        assert {**item, "review": None} == plain
        assert item["arguments"] is None
        # A review the search leaves out is neither read nor audited.
        audited = []
        policy.audit = lambda **event: audited.append(event)  # type: ignore[method-assign]
        params = {"review_purpose": "inbox", "q": "no such words"}
        assert client.get("/api/inbox", params=params, headers=alice).json()["items"] == []
        assert audited == []
        assert listed(alice, review_purpose="inbox", q="record")["review"] is not None
        assert len(audited) == 1
        # Refused by the policy: the item is still listed, with nothing of its content.
        assert listed(bob, review_purpose="inbox")["review"] is None
        assert listed(alice, review_purpose="another")["review"] is None


def test_a_line_about_the_next_pause_is_not_shown_on_this_one() -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    alice = _as(_token(key, role="member", sub="alice"))
    app = _app(
        human_review_policy=ToolArgumentReview({"record": ("note",)}, purpose="inbox"),
        public_authority_alias_keyring=_keyring(),
    )
    server = create_server(app, config=ServerConfig.protected(_auth(FakeJwks(key))))
    with TestClient(server) as client:
        _pause(client, app, "reviewed", "approver")
        inspect = app.inspect_human_review

        async def moved_on(*args, **kwargs):
            view = await inspect(*args, **kwargs)
            return view.model_copy(update={"interaction_id": "another-approval"})

        app.inspect_human_review = moved_on
        params = {"review_purpose": "inbox"}
        [item] = client.get("/api/inbox", params=params, headers=alice).json()["items"]
        assert item["review"] == {
            "status": "unavailable",
            "label": None,
            "text": None,
            "calls": 0,
        }
