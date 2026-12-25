"""A connection slot's events: written from its ``on_connection_event`` handlers into the
Release's declaration, in Cloud's grammar, and left out where a Cloud predates them."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import warnings

import httpx
import pytest
from pydantic import ValidationError
from tests.core.test_cloud_inventory import RELEASE, _Cloud, _config
from tests.core.test_cloud_reporting import PRICE, _Provider, _respond

from cayu import AgentSpec, CayuApp, cloud_inventory
from cayu.cloud_inventory import CloudInventoryPublisher
from cayu.connections import ConnectionSlot
from cayu.connections.slots import CONNECTION_EVENT_PATTERN, MAX_SLOT_EVENTS
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore

#: The grammar Cayu Cloud's registry takes for a slot's events (agent-registry-v1).
_CLOUD_EVENT = re.compile(r"^[a-z][a-z0-9_]{0,63}(\.[a-z][a-z0-9_]{0,63})?$")
_CLOUD_MAX_EVENTS = 32
_CODE = {
    "name": "code",
    "connectors": ["github-app"],
    "scopes": ["pull_requests:read"],
    "events": ["issues", "pull_request.opened", "push"],
}
_CRM = {"name": "crm", "connectors": [], "scopes": []}


def _app() -> CayuApp:
    app = CayuApp(task_store=InMemoryTaskStore(), release_identity=RELEASE, enable_logging=False)
    app.register_provider(
        _Provider(name=PRICE.provider_name, response_factory=_respond), default=True
    )
    app.register_agent(AgentSpec(name="reviewer", model=PRICE.model))
    app.require_connection("code", connectors=("github-app",), scopes=("pull_requests:read",))
    app.require_connection("crm")
    return app


def _handling_app() -> CayuApp:
    app = _app()
    app.on_connection_event(
        "code", events=["push", "pull_request.opened"], task=TaskCreate(type="review")
    )
    app.on_connection_event("code", events=["issues"], task=TaskCreate(type="triage"))
    return app


def _slots(cloud: _Cloud) -> list[list[dict]]:
    return [
        json.loads(request.content).get("connection_slots")
        for request in cloud.requests
        if request.method == "PUT"
    ]


async def _registered(app: CayuApp, cloud: _Cloud) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
        publisher = CloudInventoryPublisher(app, _config(), client=client)
        await publisher.register()
        await publisher.register()


def test_a_slots_handlers_events_are_declared_only_on_that_slot():
    async def scenario():
        app = _handling_app()
        cloud = _Cloud()
        await _registered(app, cloud)
        assert _slots(cloud)[0] == [_CODE, _CRM]
        manifest = app.describe()
        assert [slot.model_dump(mode="json") for slot in manifest.connection_slots] == [
            _CODE,
            _CRM,
        ]
        await app.aclose()

    asyncio.run(scenario())


def test_slots_without_handlers_declare_no_events():
    async def scenario():
        app = _app()
        cloud = _Cloud()
        await _registered(app, cloud)
        assert _slots(cloud)[0] == [{key: _CODE[key] for key in _CODE if key != "events"}, _CRM]
        assert '"events"' not in app.describe().model_dump_json()
        await app.aclose()

    asyncio.run(scenario())


def test_a_slot_without_handlers_keeps_its_manifest_fingerprint():
    without = _app()
    other = _app()
    other.on_webhook_endpoint("github-issues", task=TaskCreate(type="triage"))
    handled = _handling_app()
    assert without.describe().fingerprint == other.describe().fingerprint
    assert handled.describe().fingerprint != without.describe().fingerprint


def test_slots_left_out_for_size_say_which_events_cloud_wont_send(monkeypatch, caplog):
    async def scenario():
        app = _handling_app()
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            await CloudInventoryPublisher(app, _config(), client=client).publish_once()
        size = len(cloud.requests[0].content)
        monkeypatch.setattr(cloud_inventory, "MAX_BODY_BYTES", size - 10)
        cloud = _Cloud()
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            with caplog.at_level(logging.WARNING, logger="cayu.cloud_inventory"):
                await CloudInventoryPublisher(app, _config(), client=client).publish_once()
        assert _slots(cloud) == [None]
        assert "or send connection events for code (on_connection_event)" in caplog.text
        await app.aclose()

    asyncio.run(scenario())


def test_the_handlers_are_the_only_source_of_a_slots_events():
    app = _app()
    declared = ConnectionSlot(name="crm", events=("push",))
    assert declared.declaration()["events"] == ["push"]
    app.on_connection_event("crm", events=["issues.opened"], task=TaskCreate(type="triage"))
    assert [slot.events for slot in app.connection_slots()] == [(), ("issues.opened",)]


@pytest.mark.parametrize(
    "event",
    ["push", "pull_request", "pull_request.opened", "a", "x" * 64 + ".y" + "z" * 63],
)
def test_an_event_cloud_takes_is_declared(event):
    assert _CLOUD_EVENT.fullmatch(event)
    assert ConnectionSlot(name="code", events=(event,)).declaration()["events"] == [event]


@pytest.mark.parametrize(
    "event",
    [
        "",
        "Push",
        "pull-request",
        "1push",
        "_push",
        "pull_request.",
        ".opened",
        "a.b.c",
        "x" * 65,
        "push.Opened",
    ],
)
def test_an_event_cloud_refuses_is_refused_here_too(event):
    assert not _CLOUD_EVENT.fullmatch(event)
    assert not CONNECTION_EVENT_PATTERN.fullmatch(event)
    with pytest.raises(ValidationError, match="An event is"):
        ConnectionSlot(name="code", events=(event,))


def test_a_slots_events_stay_within_clouds_limits():
    assert MAX_SLOT_EVENTS == _CLOUD_MAX_EVENTS
    most = tuple(f"event_{index:02d}" for index in range(_CLOUD_MAX_EVENTS))
    assert ConnectionSlot(name="code", events=most[::-1]).events == most
    with pytest.raises(ValidationError, match="at most 32"):
        ConnectionSlot(name="code", events=(*most, "one_more"))
    with pytest.raises(ValidationError, match="each event once"):
        ConnectionSlot(name="code", events=("push", "push"))
    with pytest.raises(ValidationError, match="pull_request, which takes every action"):
        ConnectionSlot(name="code", events=("pull_request.opened", "pull_request"))
    assert ConnectionSlot(name="code", events=("pull_request_review", "pull_request.opened"))


def _refused(code: str, message: str, **detail) -> httpx.Response:
    return httpx.Response(422, json={"error": {"code": code, "message": message, "detail": detail}})


_UNKNOWN_EVENTS = "`connection_slots[0]` has an unknown field `events`."


@pytest.mark.parametrize(
    ("refusal", "schema_kept"),
    [
        (
            _refused("connection_slots_invalid", _UNKNOWN_EVENTS, field="connection_slots[0]"),
            True,
        ),
        # Refused beside another part, the slots' refusal comes in `detail.also`, and both are
        # settled by the next registration.
        (
            _refused(
                "settings_schema_invalid",
                "refused",
                field="settings_schema",
                also=[
                    {
                        "code": "connection_slots_invalid",
                        "message": _UNKNOWN_EVENTS,
                        "field": "connection_slots[0]",
                    }
                ],
            ),
            False,
        ),
    ],
)
def test_a_cloud_before_slot_events_keeps_the_slots_and_says_which_events_it_wont_send(
    refusal, schema_kept, caplog
):
    async def scenario():
        app = _handling_app()
        cloud = _Cloud()
        cloud.next_errors.append(refusal)
        async with httpx.AsyncClient(transport=httpx.MockTransport(cloud)) as client:
            publisher = CloudInventoryPublisher(app, _config(), client=client)
            with caplog.at_level(logging.WARNING, logger="cayu.cloud_inventory"):
                await publisher.register()
            # Nothing changed since, so a pass that registers only on a change sends nothing.
            await publisher.register(if_changed=True)
            await publisher.register()
        first, *later = _slots(cloud)
        assert first == [_CODE, _CRM]
        without = [{key: _CODE[key] for key in _CODE if key != "events"}, _CRM]
        assert len(later) == 2 and all(slots == without for slots in later)
        bodies = [json.loads(request.content) for request in cloud.requests]
        assert ("settings_schema" in bodies[1]) is schema_kept
        assert cloud.current == RELEASE.id
        (warning,) = [
            record.getMessage() for record in caplog.records if "predates" in record.getMessage()
        ]
        assert "without their events for code" in warning
        assert "GitHub App events can't be routed" in warning
        assert "restart or redeploy the Agent" in warning
        await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("nested", [False, True])
def test_a_refused_settings_key_named_events_keeps_the_other_slots_events(nested):
    message = "`connection_slots[2].settings` has an unknown field `events`."
    item = {
        "code": "connection_slots_invalid",
        "message": message,
        "field": "connection_slots[2].settings",
    }

    async def scenario():
        app = _app()
        # A slot with settings and handlers of its own is read without a warning.
        app.require_connection("feed", connectors=["example"], settings={"events": ["orders"]})
        for slot in ("code", "feed"):
            app.on_connection_event(slot, events=["push"], task=TaskCreate(type="review"))
        cloud = _Cloud()
        cloud.next_errors.append(
            _refused("settings_schema_invalid", "refused", field="settings", also=[item])
            if nested
            else _refused(item["code"], message, field=item["field"])
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            await _registered(app, cloud)
        first, *later = _slots(cloud)
        code = {**_CODE, "events": ["push"]}
        assert [slot["name"] for slot in first] == ["code", "crm", "feed"]
        assert len(later) == 2 and all(slots == [code, _CRM] for slots in later)
        await app.aclose()

    asyncio.run(scenario())


def test_slot_events_cloud_refuses_for_another_reason_leave_out_the_slots(caplog):
    async def scenario():
        app = _handling_app()
        cloud = _Cloud()
        cloud.next_errors.append(
            _refused(
                "connection_slots_invalid",
                "`connection_slots[0].events` names a value that isn't an event.",
                field="connection_slots[0].events",
            )
        )
        with caplog.at_level(logging.WARNING, logger="cayu.cloud_inventory"):
            await _registered(app, cloud)
        first, *later = _slots(cloud)
        assert first == [_CODE, _CRM]
        assert later and all(slots is None for slots in later)
        assert not any("predates" in record.getMessage() for record in caplog.records)
        await app.aclose()

    asyncio.run(scenario())
