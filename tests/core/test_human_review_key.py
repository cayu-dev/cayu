"""``CAYU_HUMAN_REVIEW_KEY``: the review key an app without an alias keyring derives from."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
from datetime import timedelta

import pytest
from pydantic import SecretStr
from tests.core.test_human_review import decision, make_app, pause, resolve

from cayu import CayuApp
from cayu.approvals import HumanReviewConflict, ToolArgumentReview
from cayu.approvals.review import (
    HUMAN_REVIEW_KEY_ENV,
    HumanReviewContext,
    _human_review_key_from_environment,
    derive_human_review_binding_key,
)
from cayu.cli._local_alias_keys import read_store_keyring
from cayu.knowledge.checks import KnowledgeChecks
from cayu.runtime.public_authority import PublicAuthorityAliasKeyring
from cayu.storage import SQLiteSessionStore

EXPLICIT = b"test-fixture-only-binding-key-32-bytes"
CONTEXT = HumanReviewContext(recipient="operator", purpose="approvals")


def _encoded(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


REVIEW_KEY = b"r" * 32


def _keyring(raw: bytes = b"k" * 32) -> PublicAuthorityAliasKeyring:
    return PublicAuthorityAliasKeyring(active_key_id="k", keys={"k": SecretStr(_encoded(raw))})


def _policy(**options) -> ToolArgumentReview:
    return ToolArgumentReview({"side_effect": ("value",)}, **options)


def _from_review_key(raw: bytes, purpose: str) -> bytes:
    return hmac.digest(raw, b"cayu:human-review-key:v1\x00" + purpose.encode(), hashlib.sha256)


@pytest.fixture
def review_key(monkeypatch: pytest.MonkeyPatch) -> bytes:
    monkeypatch.setenv(HUMAN_REVIEW_KEY_ENV, _encoded(REVIEW_KEY))
    return REVIEW_KEY


def test_the_binding_key_comes_from_explicit_then_keyring_then_the_environment(
    tmp_path, monkeypatch: pytest.MonkeyPatch, review_key: bytes
) -> None:
    explicit = _policy(binding_key=EXPLICIT)
    CayuApp(human_review_policy=explicit, public_authority_alias_keyring=_keyring())
    assert explicit.binding_key == EXPLICIT

    # An app with a keyring keeps the key it derived before the review key existed.
    keyed = _policy()
    CayuApp(human_review_policy=keyed, public_authority_alias_keyring=_keyring())
    assert keyed.binding_key == derive_human_review_binding_key(_keyring(), purpose="approvals")

    store = SQLiteSessionStore(tmp_path / "plain.sqlite")
    fallback = _policy()
    CayuApp(session_store=store, human_review_policy=fallback)
    assert fallback.binding_key == _from_review_key(review_key, "approvals")
    # Distinct per purpose, never the review key itself, never the keyring's for the same bytes.
    filing = _policy(purpose="filing")
    CayuApp(session_store=store, human_review_policy=filing)
    same_bytes = _policy()
    CayuApp(human_review_policy=same_bytes, public_authority_alias_keyring=_keyring(review_key))
    keys = {fallback.binding_key, filing.binding_key, same_bytes.binding_key, review_key}
    assert len(keys) == 4

    monkeypatch.delenv(HUMAN_REVIEW_KEY_ENV)
    with pytest.raises(ValueError, match=f"set {HUMAN_REVIEW_KEY_ENV}") as refused:
        CayuApp(session_store=store, human_review_policy=_policy())
    assert "Cayu Cloud sets CAYU_HUMAN_REVIEW_KEY for a deployed Agent" in str(refused.value)
    assert "cayu keys generate --review-key --env-file .env" in str(refused.value)


def test_every_process_with_the_same_review_key_derives_the_same_key(
    tmp_path, monkeypatch: pytest.MonkeyPatch, review_key: bytes
) -> None:
    first, second = _policy(), _policy()
    CayuApp(session_store=SQLiteSessionStore(tmp_path / "a.sqlite"), human_review_policy=first)
    CayuApp(session_store=SQLiteSessionStore(tmp_path / "b.sqlite"), human_review_policy=second)
    assert first.binding_key == second.binding_key

    # The key is read when the app is built: a later change doesn't reach a built policy,
    # and a policy can't serve an app with another key.
    monkeypatch.setenv(HUMAN_REVIEW_KEY_ENV, _encoded(b"o" * 32))
    assert first.binding_key == _from_review_key(review_key, "approvals")
    with pytest.raises(ValueError, match="another app's review key"):
        CayuApp(session_store=SQLiteSessionStore(tmp_path / "c.sqlite"), human_review_policy=first)


@pytest.mark.parametrize(
    "value",
    [
        "",
        _encoded(b"s" * 31),
        _encoded(b"r" * 32) + "=",
        base64.b64encode(b"\xfb" * 32).decode().rstrip("="),
        " " + _encoded(b"r" * 32),
        _encoded(b"r" * 32)[:-1] + "B",
        _encoded(b"l" * 513),
        "not base64 at all, but long enough to be forty-three characters",
    ],
    ids=["empty", "short", "padded", "standard", "space", "noncanonical", "long", "text"],
)
def test_a_malformed_or_short_review_key_fails_the_build_without_repeating_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(HUMAN_REVIEW_KEY_ENV, value)
    store = SQLiteSessionStore(tmp_path / "plain.sqlite")
    # Refused even where it wouldn't be used: an explicit binding_key, an app with a keyring,
    # an app without a policy.
    for options in (
        {"session_store": store, "human_review_policy": _policy()},
        {"session_store": store, "human_review_policy": _policy(binding_key=EXPLICIT)},
        {"human_review_policy": _policy(), "public_authority_alias_keyring": _keyring()},
        {"session_store": store},
    ):
        with pytest.raises(ValueError, match=HUMAN_REVIEW_KEY_ENV) as refused:
            CayuApp(**options)
        if value.strip():
            assert value.strip() not in str(refused.value)


def test_the_longest_and_shortest_review_keys_are_accepted() -> None:
    for raw in (b"a" * 32, b"b" * 512, bytes(range(256)) * 2):
        assert _human_review_key_from_environment({HUMAN_REVIEW_KEY_ENV: _encoded(raw)}) == raw
    assert _human_review_key_from_environment({}) is None


def test_the_knowledge_review_seal_uses_the_review_key_without_a_keyring(
    tmp_path, review_key: bytes
) -> None:
    def checks() -> KnowledgeChecks:
        return KnowledgeChecks(ask_on_cannot_tell=True, ask_wait=timedelta(hours=1))

    one, two, keyed = checks(), checks(), checks()
    for registry, name in ((one, "a"), (two, "b")):
        store = SQLiteSessionStore(tmp_path / f"{name}.sqlite")
        CayuApp(session_store=store, knowledge_checks=registry)
    assert (
        one._review_key == two._review_key == _from_review_key(review_key, "knowledge review wait")
    )
    CayuApp(knowledge_checks=keyed, public_authority_alias_keyring=_keyring())
    assert keyed._review_key == derive_human_review_binding_key(
        _keyring(), purpose="knowledge review wait"
    )
    with pytest.raises(ValueError, match="another app's key"):
        CayuApp(knowledge_checks=one, public_authority_alias_keyring=_keyring())


def test_a_store_without_a_keyring_reviews_with_the_review_key_and_stays_unbound(
    tmp_path, monkeypatch: pytest.MonkeyPatch, review_key: bytes
) -> None:
    path = tmp_path / "sessions.sqlite"

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        app, _, tool = make_app(store, _policy(attest_listed_arguments=True), approval=True)
        await pause(app)
        view = await app.inspect_human_review("review-session", context=CONTEXT)
        assert view.status == "permitted", view
        await store.close()

        # A restart with a new review key finds the open view stale; a new inspection decides.
        monkeypatch.setenv(HUMAN_REVIEW_KEY_ENV, _encoded(b"n" * 32))
        store = SQLiteSessionStore(path)
        app, _, tool = make_app(store, _policy(attest_listed_arguments=True), approval=True)
        with pytest.raises(HumanReviewConflict):
            await resolve(app, decision(view, approval=True))
        assert tool.calls == []
        fresh = await app.inspect_human_review("review-session", context=CONTEXT)
        assert fresh.reference != view.reference
        await resolve(app, decision(fresh, approval=True))
        assert tool.calls == [{"value": "morning"}]
        await store.close()

        # The store recorded no keyring, so a worker with neither key still opens it.
        monkeypatch.delenv(HUMAN_REVIEW_KEY_ENV)
        store = SQLiteSessionStore(path)
        CayuApp(session_store=store, enable_logging=False)
        assert await store.load_checkpoint("review-session") is not None
        await store.close()

    asyncio.run(scenario())
    recorded = read_store_keyring(path)
    assert recorded is not None and not recorded.requires_keyring
