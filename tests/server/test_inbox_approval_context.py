"""An approval shows its tool's effect and, when untrusted content came first, why it was asked."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient
from tests.server.test_server_inbox import _as, _authenticate, _items, _portal

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    RunRequest,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import MessageRole
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.runtime._event_projection import public_event_id
from cayu.server import ServerConfig, create_server
from cayu.sessions.event_queries import EventQuery
from cayu.tools import TaintAwareToolPolicy
from cayu.vaults.redaction import REDACTED_SECRET


class _ReadPage(Tool):
    spec = ToolSpec(
        name="read_page",
        description="Read a web page.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="Page text.")


class _SendEmail(Tool):
    spec = ToolSpec(
        name="send_email",
        description="Send an email.",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.EXTERNAL,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="Sent.")


class _FlooredSendEmail(_SendEmail):
    approval_reason = "Sending an email needs a person's approval."


def _read_then_send(request: ModelRequest) -> list[ModelStreamEvent]:
    """Read a page, then (after it returned) send an email."""

    results = sum(message.role is MessageRole.TOOL for message in request.messages)
    if results == 0 and request.model == "read-then-send":
        call = ModelStreamEvent.tool_call(id="call-read", name="read_page", arguments={})
    elif results <= 1:
        call = ModelStreamEvent.tool_call(id="call-send", name="send_email", arguments={})
    else:
        return [
            ModelStreamEvent.text_delta("Done."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]
    return [call, ModelStreamEvent.completed({"finish_reason": "tool_calls"})]


def approval_context_app(**options: Any) -> CayuApp:
    """``reader`` reads a page, then sends an email, under a taint-aware policy; ``sender``
    sends one under the tool's own approval floor."""

    app = CayuApp(enable_logging=False, **options)
    app.register_provider(ScriptedModelProvider(response_factory=_read_then_send), default=True)
    app.register_agent(
        AgentSpec(name="reader", model="read-then-send"),
        tools=[_ReadPage(), _SendEmail()],
        tool_policy=TaintAwareToolPolicy(
            taint_sources={"read_page": ["untrusted_web"]},
            protected_tools={"send_email": ["untrusted_web"]},
        ),
    )
    app.register_agent(AgentSpec(name="sender", model="send"), tools=[_FlooredSendEmail()])
    return app


def _pause(client: TestClient, app: CayuApp, agent: str) -> None:
    async def run() -> None:
        async for _event in app.run(
            RunRequest(agent_name=agent, session_id=agent, messages=[Message.text("user", "go")])
        ):
            pass

    _portal(client).call(run)


def test_an_approval_shows_the_effect_the_matched_label_and_its_source_call() -> None:
    app = approval_context_app()
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "reader")
        _pause(client, app, "sender")
        (source,) = _portal(client).call(
            app.session_store.query_events,
            EventQuery(session_id="reader", event_type=EventType.TOOL_CALL_COMPLETED, limit=2),
        )
        items = {item["agent_name"]: item for item in _items(client, "signer")}

        tainted = items["reader"]
        assert tainted["tool_name"] == "send_email"
        assert tainted["approval"] == {
            "tool_effect": "external",
            "policy": "taint_aware",
            "matched_taint_labels": ["untrusted_web"],
            "taint_sources": [
                {
                    "tool_name": "read_page",
                    "event_id": public_event_id(source.sequence),
                    "taint_labels": ["untrusted_web"],
                }
            ],
            "calls": [
                {"tool_name": "send_email", "on_grant": "eligible", "reason": tainted["detail"]}
            ],
        }
        # The source's event id names the event that recorded its result.
        events = client.get(
            "/api/sessions/reader/events",
            params={"event_id": public_event_id(source.sequence)},
            headers=_as("signer"),
        )
        assert events.status_code == 200, events.text
        assert [(event["type"], event["tool_name"]) for event in events.json()["events"]] == [
            ("tool.call.completed", "read_page")
        ]

        # A plain approval floor shows the effect and no labels.
        assert items["sender"]["approval"] == {
            "tool_effect": "external",
            "policy": "approval_floor",
            "matched_taint_labels": [],
            "taint_sources": [],
            "calls": [
                {
                    "tool_name": "send_email",
                    "on_grant": "eligible",
                    "reason": items["sender"]["detail"],
                }
            ],
        }

        # The single-item read carries the same context, and a label finds its approvals.
        detail = client.get(f"/api/inbox/{tainted['id']}", headers=_as("signer"))
        assert detail.json()["item"]["approval"] == tainted["approval"]
        found = client.get("/api/inbox", params={"q": "untrusted_web"}, headers=_as("signer"))
        assert [item["id"] for item in found.json()["items"]] == [tainted["id"]]


def test_a_secret_equal_to_an_effect_or_policy_name_leaves_the_approval_readable() -> None:
    """Effect and policy are closed names, so redaction leaves them; labels stay redacted."""

    app = _app_redacting(approval_context_app())
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "reader")
        [item] = _items(client, "signer")
        assert item["approval"]["tool_effect"] == "external"
        assert item["approval"]["policy"] == "taint_aware"
        assert item["approval"]["matched_taint_labels"] == [REDACTED_SECRET]
        actions = client.get("/api/pending-actions", headers=_as("signer"))
        assert actions.status_code == 200, actions.text
        [action] = actions.json()["actions"]
        assert action["approval_context"]["tool_effect"] == "external"


def _app_redacting(app: CayuApp) -> CayuApp:
    """``app`` as if secrets equal to an effect, a policy kind and a label were registered."""

    redact = app.redact_json

    def redact_json(value: Any) -> Any:
        if isinstance(value, str) and value in {"external", "taint_aware", "untrusted_web"}:
            return REDACTED_SECRET
        return redact(value)

    app.redact_json = redact_json  # type: ignore[method-assign]
    return app
