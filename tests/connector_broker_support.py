"""A fake connection broker for connector toolkit tests: it answers each request the way Cayu
Cloud's broker does, from a fake connector, and records what it was sent."""

from __future__ import annotations

import base64
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx

from cayu import AgentSpec
from cayu.connections import CloudConnectionBroker
from cayu.connections._asker import ServingRequest, remember
from cayu.connectors._common import ANSWER_BUDGET_BYTES, MAX_TERMINAL_PAYLOAD_BYTES
from cayu.sessions.records import Session, SessionStatus
from cayu.tools import ToolContext, ToolPolicyRequest, ToolResult
from tests._session_provenance import fixture_session_invocation

BROKER = "https://api.example.test/v1/agent-connections"
_T = TypeVar("_T")


@dataclass(frozen=True)
class Sent:
    slot: str
    method: str
    path: str
    query: dict[str, Any]
    headers: dict[str, str]
    body: bytes
    #: The asking person's identity the call forwarded (``X-Cayu-Identity``), if any.
    asker: str | None = None

    def json(self) -> Any:
        return json.loads(self.body)


@dataclass(frozen=True)
class Answer:
    status: int = 200
    body: Any = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Refusal:
    """The broker's own refusal, never reaching the connector."""

    status: int
    code: str
    message: str = "Refused."
    headers: dict[str, str] = field(default_factory=dict)


Connector = Callable[[Sent], Answer | Refusal]


class FakeBroker:
    """``slots``: what the broker lists as the Agent's slots (``GET``), as Cayu Cloud does."""

    def __init__(self, connector: Connector, *, slots: list[dict[str, Any]] | None = None) -> None:
        self.connector = connector
        self.slots = slots or []
        self.listed = 0
        self.sent: list[Sent] = []
        self.client = CloudConnectionBroker(
            url=BROKER, token="cayu_conn_test", transport=httpx.MockTransport(self._handle)
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            self.listed += 1
            return httpx.Response(200, json={"items": self.slots, "models": []})
        slot = request.url.path.removeprefix("/v1/agent-connections/").removesuffix("/request")
        document = json.loads(request.content)
        sent = Sent(
            slot=slot,
            method=document["method"],
            path=document["path"],
            query=document["query"],
            headers=document["headers"],
            body=base64.b64decode(document["body"]),
            asker=request.headers.get("x-cayu-identity"),
        )
        self.sent.append(sent)
        answer = self.connector(sent)
        if isinstance(answer, Refusal):
            return httpx.Response(
                answer.status,
                headers=answer.headers,
                json={"detail": {"code": answer.code, "message": answer.message}},
            )
        body = answer.body if isinstance(answer.body, bytes) else json.dumps(answer.body).encode()
        return httpx.Response(
            200,
            json={
                "status": answer.status,
                "headers": [[name.lower(), value] for name, value in answer.headers.items()],
                "body": base64.b64encode(body).decode(),
            },
        )


async def served(
    identity: str,
    work: Callable[[], Awaitable[_T]],
    *,
    subject: str = "person-1",
    tenant: str | None = "org-1",
) -> _T:
    """``work``'s answer, run as a request whose proxy identity ``identity``, naming
    ``subject`` of ``tenant``, the server's ``ProxyIdentityAuth`` verified is served."""

    answered: list[_T] = []

    async def app(_scope: Any, _receive: Any, _send: Any) -> None:
        remember(identity, subject=subject, tenant=tenant)
        answered.append(await work())

    await ServingRequest(app)({"type": "http"}, None, None)  # type: ignore[arg-type]
    return answered[0]


def context(**kwargs: Any) -> ToolContext:
    return ToolContext(session_id="session-1", **kwargs)


def policy_request(tool_name: str, **arguments: Any) -> ToolPolicyRequest:
    """A tool policy's request for one call to ``tool_name`` with ``arguments``."""

    return ToolPolicyRequest(
        session=Session(
            id="s",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            invocation=fixture_session_invocation("s"),
            status=SessionStatus.RUNNING,
        ),
        agent=AgentSpec(name="assistant", model="fake-model"),
        tool_name=tool_name,
        tool_call_id="call_1",
        arguments=arguments,
    )


def assert_within_budgets(result: ToolResult) -> None:
    """The model's answer within its budget, and the whole result within the tool's declared
    terminal payload."""

    assert len(result.content.encode()) <= ANSWER_BUDGET_BYTES
    whole = json.dumps(result.model_dump(mode="json"), ensure_ascii=False).encode()
    assert len(whole) <= MAX_TERMINAL_PAYLOAD_BYTES
