"""Deliveries Cayu Cloud signs for an Agent become one task each (`cayu.server.cloud_webhooks`)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt.algorithms import ECAlgorithm

from cayu import CayuApp
from cayu.releases import ReleaseIdentity
from cayu.server.cloud_webhooks import (
    CloudDeliveryVerifier,
    CloudWebhookDelivery,
    DeliveryRefused,
)
from cayu.server.oidc import OidcSigningKeys
from cayu.sessions.memory import InMemorySessionStore
from cayu.tasks._own_tasks import handle_task_type
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import TaskRetryPolicy
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest

ISSUER = "https://api.cloud.example"
AUDIENCE = "cayu-agent:app_1"
JWKS_URL = "https://portal.cloud.example/v1/agent-sign-in/jwks"
KID = "cloud-key"
KEY = ec.generate_private_key(ec.SECP256R1())
OTHER_KEY = ec.generate_private_key(ec.SECP256R1())
GITHUB_BODY = json.dumps({"action": "opened", "issue": {"number": 7}}).encode()


def _jwks() -> dict[str, Any]:
    jwk = ECAlgorithm.to_jwk(KEY.public_key(), as_dict=True)
    return {"keys": [{**jwk, "kid": KID, "use": "sig", "alg": "ES256"}]}


def _signing_keys() -> OidcSigningKeys:
    def serve(request: httpx.Request) -> httpx.Response:
        if str(request.url) == JWKS_URL:
            return httpx.Response(200, json=_jwks())
        return httpx.Response(404)

    return OidcSigningKeys(
        ISSUER,
        jwks_url=JWKS_URL,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(serve)),
    )


def _token(
    body: bytes,
    *,
    delivery: str = "whd_1",
    key: Any = KEY,
    kid: str = KID,
    token_type: str = "cayu-webhook-delivery+jwt",
    source: dict[str, str] | None = None,
    sender: str = "github",
    sender_delivery_id: str | None = "gh-delivery-1",
    issued: int = 0,
    audience: str = AUDIENCE,
) -> str:
    """A delivery token signed the way Cayu Cloud signs one, ``issued`` seconds from now."""

    now = int(time.time()) + issued
    claims = {
        "iss": ISSUER,
        "aud": audience,
        "org": "org_1",
        "iat": now,
        "nbf": now,
        "exp": now + 300,
        "jti": delivery,
        **(source or {"kind": "endpoint", "endpoint": "whe_1", "endpoint_name": "github-issues"}),
        "sender": sender,
        "delivery_id": sender_delivery_id,
        "received_at": "2026-12-19T08:00:00Z",
        "body_sha256": hashlib.sha256(body).hexdigest(),
    }
    return jwt.encode(claims, key, algorithm="ES256", headers={"kid": kid, "typ": token_type})


def _headers(body: bytes, **options: Any) -> dict[str, str]:
    return {
        "x-cayu-cloud-delivery": _token(body, **options),
        "x-github-event": "issues",
        "x-hub-signature-256": "sha256=checked-by-cloud",
        "content-type": "application/json",
    }


SLACK = {"kind": "connector", "connection": "con_1", "slot": "slack"}
MENTION = json.dumps({"event": {"type": "app_mention", "text": "<@U1> hi"}}).encode()


def _verifier() -> CloudDeliveryVerifier:
    return CloudDeliveryVerifier(issuer=ISSUER, audience=AUDIENCE, signing_keys=_signing_keys())


def _app() -> CayuApp:
    return CayuApp(
        session_store=InMemorySessionStore(), task_store=InMemoryTaskStore(), enable_logging=False
    )


def _client(app: CayuApp, *, max_body_bytes: int | None = None) -> httpx.AsyncClient:
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    if max_body_bytes is not None:
        receiver.max_body_bytes = max_body_bytes
    server = FastAPI()
    server.include_router(receiver._router(_verifier()))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://agent")


def _subscribed(task: Any = None) -> CayuApp:
    app = _app()
    app.require_connection("slack", connectors=("slack",))
    app.on_webhook_endpoint(
        "github-issues", task=task or TaskCreate(type="triage", assigned_agent_name="triager")
    )
    app.on_connection_event(
        "slack", events=["app_mention"], task=TaskCreate(type="reply", assigned_agent_name="helper")
    )
    return app


def _receiving(task: Any = None, *, max_body_bytes: int | None = None) -> tuple[CayuApp, Any]:
    app = _subscribed(task)
    return app, _client(app, max_body_bytes=max_body_bytes)


async def _tasks(app: CayuApp) -> list[Any]:
    assert app.task_store is not None
    return list(await app.task_store.list_tasks(TaskQuery()))


def test_a_delivery_becomes_a_task_naming_its_endpoint_and_sender() -> None:
    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            response = await client.post(
                "/.cayu/webhooks/github-issues", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
        assert response.status_code == 202
        [task] = await _tasks(app)
        assert response.json() == {"task_id": task.id, "duplicate": False}
        assert (task.type, task.assigned_agent_name) == ("triage", "triager")
        assert task.input["endpoint_name"] == "github-issues"
        assert task.input["endpoint"] == "whe_1"
        assert task.input["sender"] == "github"
        assert task.input["sender_delivery_id"] == "gh-delivery-1"
        assert task.input["delivery_id"] == "whd_1"
        assert task.input["organization"] == "org_1"
        assert json.loads(task.input["body"]) == {"action": "opened", "issue": {"number": 7}}
        assert task.input["headers"]["x-github-event"] == "issues"
        assert "x-cayu-cloud-delivery" not in task.input["headers"]

    asyncio.run(scenario())


def test_the_same_delivery_twice_makes_one_task() -> None:
    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            first = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
            # Each send carries a new token for the same delivery id.
            again = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
            racing = await asyncio.gather(
                *(
                    client.post(
                        "/.cayu/webhooks/x",
                        content=GITHUB_BODY,
                        headers=_headers(GITHUB_BODY, delivery="whd_2"),
                    )
                    for _ in range(5)
                )
            )
        assert (first.status_code, again.status_code) == (202, 202)
        assert again.json() == {"task_id": first.json()["task_id"], "duplicate": True}
        assert {response.status_code for response in racing} == {202}
        assert sorted(response.json()["duplicate"] for response in racing) == [
            False,
            True,
            True,
            True,
            True,
        ]
        assert len(await _tasks(app)) == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("retried", [False, True])
def test_a_delivery_sent_again_after_its_task_was_deleted_makes_none(retried: bool) -> None:
    policy = TaskRetryPolicy(max_attempts=2, max_elapsed_seconds=3600) if retried else None

    async def scenario() -> None:
        app, client = _receiving(TaskCreate(type="triage", retry_policy=policy))
        assert app.task_store is not None
        async with client:

            async def send() -> httpx.Response:
                return await client.post(
                    "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
                )

            first = await send()
            task_id = first.json()["task_id"]
            last = task_id
            if retried:
                # The delivery's own task fails and a second attempt, under its own id, ends it.
                claimed = await app.task_store.claim_task("worker")
                assert claimed is not None and claimed.retry_series is not None
                settled = await app.task_store.settle_task_retry_attempt(
                    TaskRetrySettlementRequest(
                        task_id=task_id,
                        worker_id="worker",
                        claim_generation=claimed.claim_generation,
                        lease_expires_at=claimed.lease_expires_at,
                        causal_budget_id=claimed.retry_series.causal_budget_id,
                        idempotency_key="first",
                        disposition=TaskRetryAttemptDisposition.RETRYABLE_FAILURE,
                        error={"message": "busy"},
                    )
                )
                assert settled.successor is not None
                last = settled.successor.id
            await app.task_store.cancel_task(last)
            await app.delete_task(task_id)
            again = await send()
        assert again.status_code == 202
        assert again.json() == {"task_id": task_id, "duplicate": True}
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_a_delivery_sent_again_finds_its_task_without_running_the_task_function() -> None:
    calls: list[str] = []

    def once(delivery: CloudWebhookDelivery) -> TaskCreate:
        # What the first task has since processed is gone, so a second run would refuse it.
        calls.append(delivery.delivery_id)
        if len(calls) > 1:
            raise LookupError("the issue was already triaged")
        return TaskCreate(type="triage")

    async def scenario() -> None:
        app, client = _receiving(once)
        async with client:
            first = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
            again = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
        assert (first.status_code, again.status_code) == (202, 202)
        assert again.json() == {"task_id": first.json()["task_id"], "duplicate": True}
        assert calls == ["whd_1"]
        assert len(await _tasks(app)) == 1

    asyncio.run(scenario())


# Each makes its token inside the test: one made while the tests are collected can have
# expired by the time its test runs, and an expired token rightly gets another answer.
@pytest.mark.parametrize(
    "make_headers",
    [
        pytest.param(lambda: {}, id="missing"),
        pytest.param(lambda: {"x-cayu-cloud-delivery": "not-a-token"}, id="malformed"),
        pytest.param(lambda: _headers(GITHUB_BODY, key=OTHER_KEY), id="another-key"),
        pytest.param(lambda: _headers(b"another body"), id="another-body"),
        pytest.param(
            lambda: _headers(GITHUB_BODY, token_type="cayu-proxy-identity+jwt"), id="not-delivery"
        ),
    ],
)
def test_a_bad_or_missing_token_gets_401_and_no_task(
    make_headers: Callable[[], dict[str, str]],
) -> None:
    async def scenario() -> None:
        app, client = _receiving()
        headers = make_headers()
        async with client:
            response = await client.post("/.cayu/webhooks/x", content=GITHUB_BODY, headers=headers)
        assert response.status_code == 401
        assert response.json() == {"code": "unauthenticated"}
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_two_tokens_get_401() -> None:
    async def scenario() -> None:
        app, client = _receiving()
        token = _token(GITHUB_BODY)
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=[("x-cayu-cloud-delivery", token), ("x-cayu-cloud-delivery", token)],
            )
        assert response.status_code == 401
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_an_oversized_body_gets_413_and_no_task() -> None:
    async def scenario() -> None:
        app, client = _receiving(max_body_bytes=64)
        body = b"x" * 65
        async with client:
            response = await client.post("/.cayu/webhooks/x", content=body, headers=_headers(body))
        assert response.status_code == 413
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_a_key_not_fetched_yet_asks_cloud_to_send_again() -> None:
    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(GITHUB_BODY, key=OTHER_KEY, kid="rotated-key"),
            )
        # Cloud drops a 401 for good; a key it just started signing with gets 503.
        assert response.status_code == 503
        assert await _tasks(app) == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "issued", [pytest.param(-600, id="expired"), pytest.param(600, id="not-yet-valid")]
)
def test_a_token_outside_its_window_asks_cloud_to_send_again(issued: int) -> None:
    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(GITHUB_BODY, issued=issued),
            )
            forged = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(GITHUB_BODY, issued=issued, key=OTHER_KEY),
            )
            another_agents = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(GITHUB_BODY, issued=issued, audience="cayu-agent:app_2"),
            )
        # Cloud signs every send afresh, so a retry carries a live token.
        assert (response.status_code, response.json()) == (503, {"code": "unavailable"})
        assert (forged.status_code, another_agents.status_code) == (401, 401)
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_a_body_that_isnt_text_is_kept_as_base64() -> None:
    body = b'{"a":"x\x00y"}\xff'

    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            response = await client.post("/.cayu/webhooks/x", content=body, headers=_headers(body))
        assert response.status_code == 202
        [task] = await _tasks(app)
        assert "body" not in task.input
        assert base64.b64decode(task.input["body_base64"]) == body

    asyncio.run(scenario())


def test_a_delivery_that_cant_become_a_task_gets_422_and_no_task() -> None:
    def refused(delivery: CloudWebhookDelivery) -> TaskCreate:
        raise ValueError("this payload has no task")

    async def scenario() -> None:
        app, client = _receiving(refused)
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
        # Cloud drops it instead of holding the Agent's later deliveries behind a retry.
        assert response.status_code == 422
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_an_external_wait_route_cant_take_clouds_prefix() -> None:
    from cayu.external_wait_hosting import _delivery_path

    with pytest.raises(ValueError, match="outside /.cayu"):
        _delivery_path("/.cayu/webhooks/waits")


def test_a_slack_mention_reaches_its_slot_and_others_are_refused() -> None:
    message = json.dumps({"event": {"type": "message", "text": "hi"}}).encode()

    async def scenario() -> None:
        app, client = _receiving()
        async with client:
            taken = await client.post(
                "/.cayu/webhooks/connections/slack",
                content=MENTION,
                headers=_headers(MENTION, source=SLACK, sender="slack", sender_delivery_id="Ev1"),
            )
            other_event = await client.post(
                "/.cayu/webhooks/connections/slack",
                content=message,
                headers=_headers(message, delivery="whd_6", source=SLACK, sender="slack"),
            )
            other_slot = await client.post(
                "/.cayu/webhooks/connections/other",
                content=MENTION,
                headers=_headers(
                    MENTION, delivery="whd_3", source={**SLACK, "slot": "other"}, sender="slack"
                ),
            )
            other_endpoint = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(
                    GITHUB_BODY,
                    delivery="whd_4",
                    source={"kind": "endpoint", "endpoint": "whe_2", "endpoint_name": "other"},
                ),
            )
            later_kind = await client.post(
                "/.cayu/webhooks/x",
                content=GITHUB_BODY,
                headers=_headers(GITHUB_BODY, delivery="whd_5", source={"kind": "email"}),
            )
        assert taken.status_code == 202
        # Cloud drops a 4xx other than 408, 425 and 429, so none of these is sent again.
        refused = (other_event, other_slot, other_endpoint, later_kind)
        assert [response.status_code for response in refused] == [404, 404, 404, 404]
        [task] = await _tasks(app)
        assert (task.type, task.assigned_agent_name) == ("reply", "helper")
        assert (task.input["kind"], task.input["slot"], task.input["connection"]) == (
            "connector",
            "slack",
            "con_1",
        )
        assert task.input["event"] == "app_mention"
        assert (task.input["sender"], task.input["sender_delivery_id"]) == ("slack", "Ev1")
        assert "endpoint_name" not in task.input

    asyncio.run(scenario())


def _mail(event: object, **fields: Any) -> bytes:
    return json.dumps({"event": event, "event_id": "evt_1", **fields}).encode()


def test_an_email_event_reaches_the_handler_that_names_it_once() -> None:
    async def scenario() -> None:
        app = _app()
        app.require_connection("email", connectors=("agent-email",))
        app.on_connection_event("email", events=["mail.new"], task=TaskCreate(type="read-mail"))
        source = {"kind": "connector", "connection": "mail_1", "slot": "email"}

        async def deliver(client: httpx.AsyncClient, body: bytes, jti: str) -> httpx.Response:
            headers = _headers(body, delivery=jti, source=source, sender="email")
            path = "/.cayu/webhooks/connections/email"
            return await client.post(path, content=body, headers=headers)

        taken = _mail("mail.new", message={"id": "msg_1"})
        async with _client(app) as client:
            first = await deliver(client, taken, "whd_1")
            again = await deliver(client, taken, "whd_1")
            # Events no handler names, one with no name, and one whose name can't be one: each
            # answer is final, so the mail waits instead of holding later deliveries back.
            refused = [
                await deliver(client, _mail(event), f"whd_{place}")
                for place, event in enumerate(("mail.reply", "mail", None, 7, "Mail!"), start=2)
            ]
        assert (first.status_code, again.status_code) == (202, 202)
        assert first.json() == {"task_id": again.json()["task_id"], "duplicate": False}
        assert again.json()["duplicate"] is True
        assert [answer.status_code for answer in refused] == [404] * 5
        [task] = await _tasks(app)
        assert (task.type, task.input["event"], task.input["sender"]) == (
            "read-mail",
            "mail.new",
            "email",
        )
        assert json.loads(task.input["body"])["message"] == {"id": "msg_1"}

    asyncio.run(scenario())


def test_a_handler_for_mail_takes_every_email_event() -> None:
    events = ("mail.new", "mail.reply", "mail.bounced", "mail.complained")
    app = _app()
    app.on_connection_event("email", events=["mail"], task=TaskCreate(type="mail"))
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    claims = {
        "jti": "whd_1",
        "org": "org_1",
        "kind": "connector",
        "connection": "mail_1",
        "slot": "email",
        "sender": "email",
        "received_at": "2026-12-19T08:00:00Z",
    }
    for event in events:
        delivery = CloudWebhookDelivery.from_claims(claims, {}, _mail(event))
        assert delivery.event == event
        assert receiver._matching(receiver.slots["email"], delivery) is not None


EMAIL = {"kind": "connector", "connection": "mail_1", "slot": "email"}


async def _deliver_mail(client: httpx.AsyncClient, event: str, jti: str) -> httpx.Response:
    body = _mail(event)
    headers = _headers(body, delivery=jti, source=EMAIL, sender="email")
    return await client.post("/.cayu/webhooks/connections/email", content=body, headers=headers)


def test_a_handlers_steps_run_before_and_after_its_task_is_kept() -> None:
    async def scenario() -> None:
        app = _app()
        store = app.task_store
        assert store is not None
        app.require_connection("email", connectors=("agent-email",))
        seen: list[tuple[str, int]] = []
        failures: dict[str, Exception] = {}

        def step(name: str) -> Any:
            async def run(delivery: CloudWebhookDelivery) -> None:
                assert delivery.event == "mail.new"
                seen.append((name, len(await store.list_tasks(TaskQuery()))))
                if name in failures:
                    raise failures[name]

            return run

        app.on_connection_event(
            "email",
            events=["mail.new"],
            task=TaskCreate(type="read-mail"),
            check=step("check"),
            confirm=step("confirm"),
        )
        async with _client(app) as client:

            async def answer(jti: str) -> tuple[int, str | None]:
                response = await _deliver_mail(client, "mail.new", jti)
                return response.status_code, response.json().get("code")

            # Refused, or failing for now, before there is a task: none is created.
            failures["check"] = DeliveryRefused("no such session")
            assert await answer("whd_1") == (404, "refused")
            failures["check"] = ConnectionError("down")
            assert await answer("whd_1") == (503, "unavailable")
            assert seen == [("check", 0), ("check", 0)]
            # A failure once the task is kept: the next send finds the task and only confirms.
            del failures["check"]
            failures["confirm"] = ConnectionError("down")
            seen.clear()
            assert await answer("whd_1") == (503, "unavailable")
            failures.clear()
            assert await answer("whd_1") == (202, None)
            assert await answer("whd_1") == (202, None)
            assert seen == [("check", 0), *[("confirm", 1)] * 3]
            failures["confirm"] = DeliveryRefused("not for this Agent")
            assert await answer("whd_1") == (404, "refused")

    asyncio.run(scenario())


@pytest.mark.parametrize("default_first", [True, False])
def test_a_default_handler_takes_what_the_applications_own_leave(default_first: bool) -> None:
    async def scenario() -> None:
        app = _app()
        app.require_connection("email", connectors=("agent-email",))

        def default() -> None:
            events = ["mail.reply", "mail.bounced"]
            app.on_connection_event("email", events=events, task=TaskCreate(type="d"), default=True)

        if default_first:
            default()
        app.on_connection_event("email", events=["mail.reply"], task=TaskCreate(type="own"))
        if not default_first:
            default()
        [slot] = app.connection_slots()
        assert slot.events == ("mail.bounced", "mail.reply")
        async with _client(app) as client:
            for place, event in enumerate(slot.events):
                assert (await _deliver_mail(client, event, f"whd_{place}")).status_code == 202
        assert app.task_store is not None
        tasks = await app.task_store.list_tasks(TaskQuery())
        assert {task.input["event"]: task.type for task in tasks} == {
            "mail.bounced": "d",
            "mail.reply": "own",
        }

    asyncio.run(scenario())


def test_a_broad_default_keeps_the_events_a_narrower_handler_leaves() -> None:
    app = _app()
    app.require_connection("email", connectors=("agent-email",))
    app.on_connection_event("email", events=["mail"], task=TaskCreate(type="d"), default=True)
    app.on_connection_event("email", events=["mail.reply"], task=TaskCreate(type="own"))
    [slot] = app.connection_slots()
    assert slot.events == ("mail",)
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    claims = {**EMAIL, "jti": "j", "org": "o", "sender": "email", "received_at": "now"}
    for event, kind in (("mail.reply", "own"), ("mail.new", "d")):
        delivery = CloudWebhookDelivery.from_claims(claims, {}, _mail(event))
        found = receiver._matching(receiver.slot_handlers("email"), delivery)
        assert found is not None and isinstance(found.task, TaskCreate)
        assert found.task.type == kind


@pytest.mark.parametrize("default_first", [True, False])
def test_a_slots_default_events_count_toward_its_limit(default_first: bool) -> None:
    app = _app()
    app.require_connection("code")

    def add(count: int, *, default: bool) -> None:
        events = [f"{'default' if default else 'own'}.e{number}" for number in range(count)]
        app.on_connection_event("code", events=events, task=TaskCreate(type="t"), default=default)

    add(20, default=default_first)
    with pytest.raises(ValueError, match="at most 32 events"):
        add(13, default=not default_first)
    add(12, default=not default_first)
    assert len(app.connection_slots()[0].events) == 32


def test_the_service_asks_for_a_proof_of_a_worker_as_it_starts() -> None:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        release_identity=ReleaseIdentity(id="r1"),
        enable_logging=False,
    )

    async def handle(app: CayuApp, task: Any, worker_id: str) -> None:
        raise AssertionError("A probe isn't an event.")

    handle_task_type(app, "example.v1", handle)
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    server = FastAPI()
    server.include_router(receiver._router(_verifier()))
    for _ in range(2):
        with TestClient(server):
            pass
    [probe] = asyncio.run(_tasks(app))
    assert (probe.type, probe.input) == ("example.v1", {"own_task_probe": True})


def test_an_unsubscribed_delivery_is_refused_without_reading_its_body() -> None:
    app = _subscribed()
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    server = FastAPI()
    server.include_router(receiver._router(_verifier()))
    reads: list[Any] = []

    async def receive() -> dict[str, Any]:
        reads.append(1)
        return {"type": "http.request", "body": MENTION, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            sent.append(message["status"])

    def scope(token: str) -> dict[str, Any]:
        return {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/.cayu/webhooks/connections/other",
            "raw_path": b"/.cayu/webhooks/connections/other",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"x-cayu-cloud-delivery", token.encode())],
            "server": ("agent", 80),
            "client": ("cloud", 1234),
        }

    sent: list[int] = []
    for source in ({**SLACK, "slot": "other"}, {"kind": "endpoint", "endpoint_name": "other"}):
        asyncio.run(server(scope(_token(MENTION, source=source, sender="slack")), receive, send))
    assert sent == [404, 404]
    assert reads == []


def test_one_slot_sends_each_event_to_its_own_task() -> None:
    opened = json.dumps({"action": "opened", "number": 1}).encode()
    closed = json.dumps({"action": "closed", "number": 1}).encode()
    pushed = json.dumps({"ref": "refs/heads/main"}).encode()
    code = {"kind": "connector", "connection": "con_2", "slot": "code"}

    async def scenario() -> None:
        app = _app()
        app.on_connection_event(
            "code", events=["pull_request.opened"], task=TaskCreate(type="review")
        )
        app.on_connection_event("code", events=["push"], task=TaskCreate(type="build"))
        app.require_connection("code", connectors=("github-app",))
        sends = [
            (opened, "pull_request", "whd_g1"),
            (pushed, "push", "whd_g2"),
            (closed, "pull_request", "whd_g3"),
        ]
        async with _client(app) as client:
            answers = [
                await client.post(
                    "/.cayu/webhooks/connections/code",
                    content=body,
                    headers={
                        **_headers(body, delivery=delivery, source=code),
                        "x-github-event": event,
                    },
                )
                for body, event, delivery in sends
            ]
        assert [answer.status_code for answer in answers] == [202, 202, 404]
        tasks = {task.type: task for task in await _tasks(app)}
        assert set(tasks) == {"review", "build"}
        assert tasks["review"].input["event"] == "pull_request.opened"
        assert tasks["build"].input["event"] == "push"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("first", "second"),
    [("app_mention", "app_mention"), ("pull_request", "pull_request.opened")],
)
def test_one_event_has_one_handler(first: str, second: str) -> None:
    app = _app()
    app.on_connection_event("code", events=[first], task=TaskCreate(type="a"))
    with pytest.raises(ValueError, match="already has a handler"):
        app.on_connection_event("code", events=[second], task=TaskCreate(type="b"))
    app.on_webhook_endpoint("hooks", task=TaskCreate(type="a"))
    with pytest.raises(ValueError, match="already has a handler"):
        app.on_webhook_endpoint("hooks", task=TaskCreate(type="b"))


@pytest.mark.parametrize(
    ("events", "error"),
    [
        pytest.param("app_mention", TypeError, id="one-string"),
        pytest.param([], ValueError, id="none"),
        pytest.param(["App Mention"], ValueError, id="not-a-name"),
        pytest.param(["a.b.c"], ValueError, id="too-deep"),
        pytest.param([f"e{index}" for index in range(33)], ValueError, id="too-many"),
    ],
)
def test_a_slot_names_its_events(events: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        _app().on_connection_event("slack", events=events, task=TaskCreate(type="t"))


def test_a_refused_subscription_leaves_nothing_behind() -> None:
    app = _app()
    with pytest.raises(ValueError, match="overlap"):
        app.on_connection_event(
            "code", events=["pull_request", "pull_request.opened"], task=TaskCreate(type="t")
        )
    receiver = app._cloud_webhook_receiver
    assert receiver is not None
    assert receiver.slots == {}


@pytest.mark.parametrize("name", ["GitHub_Issues", "-hooks", "a" * 65, " hooks"])
def test_names_are_clouds(name: str) -> None:
    with pytest.raises(ValueError, match="lowercase letters"):
        _app().on_webhook_endpoint(name, task=TaskCreate(type="t"))
    with pytest.raises(ValueError, match="lowercase letters"):
        _app().on_connection_event(name, events=["app_mention"], task=TaskCreate(type="t"))


def test_an_async_task_function_is_refused() -> None:
    async def build(delivery: CloudWebhookDelivery) -> TaskCreate:
        return TaskCreate(type="t")

    with pytest.raises(TypeError, match="not async"):
        _app().on_webhook_endpoint("hooks", task=build)


def test_an_undeclared_slot_stops_the_service_from_starting(tmp_path: Path) -> None:
    from tests.server.test_external_wait_delivery_route import _service

    app = _app()
    app.on_connection_event("slack", events=["app_mention"], task=TaskCreate(type="t"))
    with pytest.raises(ValueError, match=r"app.require_connection\('slack'"):
        _service(app, tmp_path)


def test_subscribing_after_the_service_is_built_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.server.test_external_wait_delivery_route import _service

    _without_clouds_variables(monkeypatch)
    app = _app()
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="t"))
    _service(app, tmp_path)
    with pytest.raises(ValueError, match="before create_agent_service"):
        app.on_webhook_endpoint("other", task=TaskCreate(type="t"))


def test_a_first_subscription_after_the_service_is_built_is_refused(tmp_path: Path) -> None:
    from tests.server.test_external_wait_delivery_route import _service

    app = _app()
    _service(app, tmp_path)
    with pytest.raises(ValueError, match="before create_agent_service"):
        app.on_webhook_endpoint("github-issues", task=TaskCreate(type="t"))
    assert app._cloud_webhook_receiver is None


def _without_clouds_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CAYU_WEBHOOK_DELIVERY_ISSUER",
        "CAYU_WEBHOOK_DELIVERY_AUDIENCE",
        "CAYU_WEBHOOK_DELIVERY_JWKS_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _with_clouds_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAYU_WEBHOOK_DELIVERY_ISSUER", ISSUER)
    monkeypatch.setenv("CAYU_WEBHOOK_DELIVERY_AUDIENCE", AUDIENCE)
    monkeypatch.setenv("CAYU_WEBHOOK_DELIVERY_JWKS_URL", JWKS_URL)
    monkeypatch.setattr(
        CloudDeliveryVerifier,
        "from_environment",
        classmethod(lambda cls, **options: _verifier()),
    )


def test_a_task_function_that_fails_gets_422_not_a_retry() -> None:
    def broken(delivery: CloudWebhookDelivery) -> TaskCreate:
        return TaskCreate(type=json.loads(delivery.body)["missing"])

    async def scenario() -> None:
        app, client = _receiving(broken)
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
        # A 500 would have Cloud resend it, failing the same way, ahead of later deliveries.
        assert (response.status_code, response.json()) == (422, {"code": "task_refused"})
        assert await _tasks(app) == []

    asyncio.run(scenario())


def test_a_send_back_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    async def scenario() -> None:
        _, client = _receiving()
        async with client:
            for delivery in ("whd_a", "whd_b"):
                response = await client.post(
                    "/.cayu/webhooks/x",
                    content=GITHUB_BODY,
                    headers=_headers(GITHUB_BODY, delivery=delivery, issued=-600),
                )
                assert response.status_code == 503

    with caplog.at_level("WARNING", logger="cayu.server.cloud_webhooks"):
        asyncio.run(scenario())
    [warning] = [record for record in caplog.records if record.name == "cayu.server.cloud_webhooks"]
    assert "outside its live window" in warning.getMessage()


def test_a_function_builds_each_deliverys_task() -> None:
    def task_for(delivery: CloudWebhookDelivery) -> TaskCreate:
        return TaskCreate(
            type=f"{delivery.sender}-event",
            input={"event": delivery.headers["x-github-event"]},
            concurrency_key=f"agent/{delivery.endpoint_name}",
        )

    async def scenario() -> None:
        app, client = _receiving(task_for)
        async with client:
            response = await client.post(
                "/.cayu/webhooks/x", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
            )
        assert response.status_code == 202
        [task] = await _tasks(app)
        assert (task.type, task.input) == ("github-event", {"event": "issues"})

    asyncio.run(scenario())


def test_a_template_that_sets_the_task_id_or_input_is_refused() -> None:
    app = _app()
    with pytest.raises(ValueError, match="sets neither task_id nor input"):
        app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage", input={"a": 1}))
    with pytest.raises(ValueError, match="sets neither task_id nor input"):
        app.on_connection_event(
            "slack", events=["app_mention"], task=TaskCreate(type="t", task_id="fixed")
        )


def test_the_verifier_reads_clouds_variables() -> None:
    with pytest.raises(Exception, match="CAYU_WEBHOOK_DELIVERY_JWKS_URL"):
        CloudDeliveryVerifier.from_environment(
            environ={
                "CAYU_WEBHOOK_DELIVERY_ISSUER": ISSUER,
                "CAYU_WEBHOOK_DELIVERY_AUDIENCE": AUDIENCE,
            }
        )
    with pytest.raises(Exception, match="https"):
        CloudDeliveryVerifier.from_environment(
            environ={
                "CAYU_WEBHOOK_DELIVERY_ISSUER": ISSUER,
                "CAYU_WEBHOOK_DELIVERY_AUDIENCE": AUDIENCE,
                "CAYU_WEBHOOK_DELIVERY_JWKS_URL": "http://127.0.0.1:9/jwks",
            }
        )
    assert isinstance(
        CloudDeliveryVerifier.from_environment(
            environ={
                "CAYU_WEBHOOK_DELIVERY_ISSUER": ISSUER,
                "CAYU_WEBHOOK_DELIVERY_AUDIENCE": AUDIENCE,
                "CAYU_WEBHOOK_DELIVERY_JWKS_URL": JWKS_URL,
            }
        ),
        CloudDeliveryVerifier,
    )


def test_a_maintained_service_mounts_the_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.server.test_external_wait_delivery_route import _service

    _with_clouds_variables(monkeypatch)
    app = _app()
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    service = _service(app, tmp_path)
    with TestClient(service.asgi_app) as client:
        response = client.post(
            "/.cayu/webhooks/github-issues", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
        )
    assert response.status_code == 202


def test_a_service_without_clouds_variables_starts_without_the_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from tests.server.test_external_wait_delivery_route import _service

    _without_clouds_variables(monkeypatch)
    app = _app()
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    with caplog.at_level("WARNING", logger="cayu.server.cloud_webhooks"):
        service = _service(app, tmp_path)
    [warning] = [record for record in caplog.records if record.name == "cayu.server.cloud_webhooks"]
    assert "CAYU_WEBHOOK_DELIVERY_ISSUER" in warning.getMessage()
    with TestClient(service.asgi_app) as client:
        response = client.post(
            "/.cayu/webhooks/github-issues", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
        )
    assert response.status_code in {404, 405}


_FACTORY = """from cayu import CayuApp
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore


def build_app():
    app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    app.require_connection("slack", connectors=("slack",))
    app.on_connection_event("slack", events=["app_mention"], task=TaskCreate(type="reply"))
    return app
"""

_AUTH = """from fastapi import HTTPException


async def operator(request):
    if request.headers.get("x-operator") != "yes":
        raise HTTPException(status_code=401, detail="operator login required")
    return {"subject": "operator"}
"""


def test_cayu_serve_takes_deliveries_without_auth_and_keeps_auth_on_other_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.cli import main

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "receiving_project:build_app"\n\n'
        '[tool.cayu.serve]\nauth = "receiving_auth:operator"\n',
        encoding="utf-8",
    )
    (project / "receiving_project.py").write_text(_FACTORY, encoding="utf-8")
    (project / "receiving_auth.py").write_text(_AUTH, encoding="utf-8")
    for module in ("receiving_project", "receiving_auth"):
        sys.modules.pop(module, None)
    launched: dict[str, Any] = {}
    uvicorn = ModuleType("uvicorn")
    uvicorn.run = lambda server, **options: launched.update(server=server)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    monkeypatch.chdir(project)
    _with_clouds_variables(monkeypatch)

    assert main(["serve", "--host", "127.0.0.1"]) == 0

    assert (
        "Cayu Cloud webhooks: POST /.cayu/webhooks/... "
        "(endpoint github-issues, slot slack (app_mention))"
    ) in capsys.readouterr().out
    client = TestClient(launched["server"])
    delivered = client.post(
        "/.cayu/webhooks/github-issues", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
    )
    assert delivered.status_code == 202
    assert client.post("/.cayu/webhooks/github-issues", content=GITHUB_BODY).status_code == 401
    assert client.get("/api/tasks").status_code == 401
    assert client.get("/api/tasks", headers={"x-operator": "yes"}).status_code == 200


def _serve_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str, body: str
) -> dict[str, Any]:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        f'[tool.cayu]\nfactory = "{module}:build_app"\n', encoding="utf-8"
    )
    (project / f"{module}.py").write_text(
        "from cayu import CayuApp\nfrom cayu.tasks.creation import TaskCreate\n"
        "from cayu.tasks.memory import InMemoryTaskStore\n\n\ndef build_app():\n"
        "    app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)\n"
        f"{body}    return app\n",
        encoding="utf-8",
    )
    sys.modules.pop(module, None)
    launched: dict[str, Any] = {}
    uvicorn = ModuleType("uvicorn")
    uvicorn.run = lambda server, **options: launched.update(server=server)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
    monkeypatch.chdir(project)
    return launched


def test_cayu_serve_starts_without_clouds_variables_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from cayu.cli import main

    launched = _serve_project(
        tmp_path,
        monkeypatch,
        "unbound_project",
        "    app.require_connection('slack')\n"
        "    app.on_connection_event('slack', events=['app_mention'], task=TaskCreate(type='t'))\n",
    )
    _without_clouds_variables(monkeypatch)

    with caplog.at_level("WARNING", logger="cayu.server.cloud_webhooks"):
        assert main(["serve", "--dev"]) == 0

    assert "Cayu Cloud webhooks" not in capsys.readouterr().out
    [warning] = [record for record in caplog.records if record.name == "cayu.server.cloud_webhooks"]
    assert "CAYU_WEBHOOK_DELIVERY_ISSUER" in warning.getMessage()
    response = TestClient(launched["server"]).post(
        "/.cayu/webhooks/connections/slack", content=MENTION
    )
    assert response.status_code in {404, 405}


def test_cayu_serve_refuses_an_undeclared_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.cli import main

    _serve_project(
        tmp_path,
        monkeypatch,
        "undeclared_project",
        "    app.on_connection_event('slack', events=['app_mention'], task=TaskCreate(type='t'))\n",
    )
    _without_clouds_variables(monkeypatch)

    assert main(["serve", "--dev"]) != 0
    assert "app.require_connection('slack'" in capsys.readouterr().err


_SUBSCRIBING_ROUTES = """from fastapi import APIRouter
from cayu.tasks.creation import TaskCreate


def subscribe(app, development):
    app.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    return APIRouter()


def subscribe_undeclared(app, development):
    app.on_connection_event("slack", events=["app_mention"], task=TaskCreate(type="t"))
    return APIRouter()
"""


@pytest.mark.parametrize(
    ("target", "served"),
    [("subscribe", True), ("subscribe_undeclared", False)],
)
def test_cayu_serve_sees_a_router_targets_subscriptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    target: str,
    served: bool,
) -> None:
    from cayu.cli import main

    module = f"subscribing_project_{target}"
    launched = _serve_project(tmp_path, monkeypatch, module, "")
    pyproject = tmp_path / "project" / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8")
        + f'\n[tool.cayu.serve]\nrouters = ["subscribing_routes_{target}:{target}"]\n',
        encoding="utf-8",
    )
    (tmp_path / "project" / f"subscribing_routes_{target}.py").write_text(
        _SUBSCRIBING_ROUTES, encoding="utf-8"
    )
    sys.modules.pop(f"subscribing_routes_{target}", None)
    _with_clouds_variables(monkeypatch)

    if not served:
        assert main(["serve", "--dev"]) != 0
        assert "app.require_connection('slack'" in capsys.readouterr().err
        return
    assert main(["serve", "--dev"]) == 0
    response = TestClient(launched["server"]).post(
        "/.cayu/webhooks/github-issues", content=GITHUB_BODY, headers=_headers(GITHUB_BODY)
    )
    assert response.status_code == 202


_CODE_EVENT_ROUTES = """from fastapi import APIRouter
from cayu.tasks.creation import TaskCreate


def subscribe(app, development):
    app.on_connection_event(
        "code", events=["pull_request.opened"], task=TaskCreate(type="review")
    )
    return APIRouter()
"""


def test_a_router_targets_events_are_in_the_manifest_its_eval_targets_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cayu.cli import main

    launched = _serve_project(
        tmp_path,
        monkeypatch,
        "code_events_project",
        "    from cayu.agents import AgentSpec\n"
        "    from cayu.providers.demo import DemoModelProvider\n"
        "    app.register_provider(DemoModelProvider())\n"
        "    app.register_agent(AgentSpec(name='reviewer', provider_name='demo', model='demo'))\n"
        "    app.require_connection('code')\n",
    )
    pyproject = tmp_path / "project" / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8")
        + '\n[tool.cayu.serve]\nrouters = ["code_event_routes:subscribe"]\n'
        + '\n[project]\nname = "code-events"\n',
        encoding="utf-8",
    )
    (tmp_path / "project" / "code_event_routes.py").write_text(_CODE_EVENT_ROUTES, encoding="utf-8")
    sys.modules.pop("code_event_routes", None)
    _with_clouds_variables(monkeypatch)

    assert main(["serve", "--dev"]) == 0
    assert "slot code (pull_request.opened)" in capsys.readouterr().out
    with TestClient(launched["server"]) as client:
        catalog = client.get("/api/evals/targets")

    # The generated target captured the manifest with the router target's events, so the
    # application it runs on is still the one it published.
    assert catalog.status_code == 200
    [target] = catalog.json()["items"]
    assert target["execution_profile_ready"] is True
    assert target["execution_profile_diagnostics"] == []
