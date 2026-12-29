"""An approval's and a question's item list every call that settling them lets run."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.core.test_human_review import identity
from tests.server import test_scoped_inbox as scoped
from tests.server.test_server_inbox import (
    _as,
    _authenticate,
    _items,
    _portal,
    _settle,
    _wait_for_status,
)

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
from cayu.approvals.user_input import PendingUserInput
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.server import ServerConfig, create_server
from cayu.sessions import _pending_approval_reader
from cayu.tools import (
    AllowAllToolPolicy,
    ApprovalFloorToolPolicy,
    PlannedToolRun,
    TaintAwareToolPolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    ToolPolicyResult,
)
from cayu.tools.user_input import ASK_USER_TOOL_NAME, UserInputTool
from cayu.vaults.redaction import REDACTED_SECRET


def _tool(name: str, ran: list[str]) -> Tool:
    class _Recorded(Tool):
        execution_profile_identity = identity(f"calls-{name}")
        spec = ToolSpec(
            name=name,
            description="Record that it ran.",
            input_schema={"type": "object", "properties": {}},
            effect=ToolEffect.EXTERNAL,
        )

        async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
            ran.append(name)
            return ToolResult(content="Ran.")

    return _Recorded()


class _Scripted(ScriptedModelProvider):
    # A stable identity here and below, so another process may settle what this one paused.
    execution_profile_identity = identity("calls-provider")


class ByName(ToolPolicy):
    """``ask_*`` needs approval, ``refuse_*`` is denied, the rest and ``ask_user`` are allowed."""

    execution_profile_identity = identity("calls-policy")

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name.startswith("ask_") and request.tool_name != ASK_USER_TOOL_NAME:
            return ToolPolicyResult(
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
                reason=f"{request.tool_name} needs a person.",
            )
        if request.tool_name.startswith("refuse_"):
            return ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Not on this desk.")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


TOOLS = ("ask_send", "ask_publish", "allow_read", "refuse_delete")


class _Planning(ToolPolicy):
    """Sends what runs in a place to a person."""

    execution_profile_identity = identity("calls-planning")

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.place is None:
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Runs a command."
        )


def planning_tool() -> Tool:
    """A tool that plans one run of another tool in a copy."""

    inner = _tool("run_in_copy", [])
    inner.runs_in_place = True

    class _Plans(type(_tool("ask_send", []))):
        runs_tools = (inner,)

        async def planned_runs(self, args: dict) -> tuple[PlannedToolRun, ...]:
            return (PlannedToolRun("run_in_copy", {"note": "private note"}, "copy"),)

    return _Plans()


def calls_app(
    names: tuple[str, ...],
    ran: list[str],
    *,
    policy: ToolPolicy | None = None,
    planning: bool = False,
    extra: tuple[Tool, ...] = (),
    **options: Any,
) -> CayuApp:
    """An agent whose first step calls ``names`` together."""

    def respond(request: ModelRequest) -> list[ModelStreamEvent]:
        if any(message.role is MessageRole.TOOL for message in request.messages):
            return [
                ModelStreamEvent.text_delta("Done."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        return [
            *(
                ModelStreamEvent.tool_call(
                    id=f"call-{index}",
                    name=name,
                    arguments={"question": "Which city?"} if name == ASK_USER_TOOL_NAME else {},
                )
                for index, name in enumerate(names)
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(enable_logging=False, **options)
    app.register_provider(_Scripted(response_factory=respond), default=True)
    app.register_agent(
        AgentSpec(name="desk", model="scripted"),
        tools=[
            UserInputTool(),
            *(
                planning_tool() if planning and name == "ask_send" else _tool(name, ran)
                for name in TOOLS
            ),
            *extra,
        ],
        tool_policy=policy or (_Planning() if planning else ByName()),
    )
    return app


async def pause(app: CayuApp) -> None:
    request = RunRequest(
        agent_name="desk", session_id="desk", messages=[Message.text("user", "go")]
    )
    async for _event in app.run(request):
        pass


ROUNDS = {
    "one": ("ask_send",),
    "two": ("allow_read", "ask_send"),
    "several-that-ask": ("ask_send", "ask_publish"),
    "denied": ("ask_send", "refuse_delete"),
    "unknown-tool": ("ask_send", "made_up_by_the_model"),
    "many": ("allow_read", "ask_send", "refuse_delete", "made_up_by_the_model") * 5
    + ("ask_publish",),
}


def test_a_call_lists_the_runs_it_plans_without_their_arguments() -> None:
    app = calls_app(("ask_send",), [], planning=True)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        [item] = _items(client, "signer")
        [call] = item["approval"]["calls"]
        assert call["planned_runs"] == [
            {
                "tool_name": "run_in_copy",
                "place": "copy",
                "needs_approval": True,
                "reason": "Runs a command.",
            }
        ]
        assert "private note" not in str(item)
        found = client.get("/api/inbox", params={"q": "run_in_copy"}, headers=_as("signer")).json()
        assert found["items"]


@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.parametrize("names", ROUNDS.values(), ids=ROUNDS)
def test_the_listed_calls_are_the_ones_that_run(names: tuple[str, ...], decision: str) -> None:
    ran: list[str] = []
    app = calls_app(names, ran)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        assert ran == []
        [item] = _items(client, "signer")
        calls = item["approval"]["calls"]
        outcomes = {
            "ask_send": ("ask_send", "eligible", "ask_send needs a person."),
            "ask_publish": ("ask_publish", "eligible", "ask_publish needs a person."),
            "allow_read": ("allow_read", "eligible", None),
            "refuse_delete": ("refuse_delete", "denied", "Not on this desk."),
            "made_up_by_the_model": (None, "withheld", None),
        }
        # A step with an unknown tool publishes no policy reason, here as in the item's detail.
        reasons = "made_up_by_the_model" not in names
        assert [(call["tool_name"], call["on_grant"], call["reason"]) for call in calls] == [
            (tool, on_grant, reason if reasons else None)
            for tool, on_grant, reason in (outcomes[name] for name in names)
        ]
        # The first call that asked is the one the item names, with the same reason.
        assert item["tool_name"] == "ask_send"
        assert item["detail"] == ("ask_send needs a person." if reasons else "Approval required")
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("signer")).json()
        assert state["item"]["approval"]["calls"] == calls
        # Search and its counts find the item by any call it lists.
        for name in {tool for tool, _on_grant, _reason in outcomes.values() if tool}:
            found = client.get("/api/inbox", params={"q": name}, headers=_as("signer")).json()
            assert len(found["items"]) == (name in names), name
            counted = client.get("/api/inbox/counts", params={"q": name}, headers=_as("signer"))
            assert counted.json()["total_count"] == (name in names), name
        [action] = client.get("/api/pending-actions", headers=_as("signer")).json()["actions"]
        assert "approval_calls" not in action

        settled = _settle(client, item["id"], "signer", decision=decision)
        assert settled.status_code == 200, settled.text
        _wait_for_status(client, app, "desk")
        promised = [call["tool_name"] for call in calls if call["on_grant"] == "eligible"]
        assert sorted(ran) == (sorted(promised) if decision == "approve" else [])


def _item_with(change: Callable[[CayuApp], None]) -> dict:
    app = calls_app(("ask_send", "refuse_delete"), [])
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        change(app)
        [item] = _items(client, "signer")
        return item


def test_calls_that_cannot_be_read_are_absent_not_empty(monkeypatch) -> None:
    def unreadable(_app: CayuApp) -> None:
        monkeypatch.setattr(_pending_approval_reader, "approval_calls", lambda _pending: None)

    item = _item_with(unreadable)
    assert item["tool_name"] == "ask_send"
    assert "calls" not in item["approval"]


def test_the_calls_are_redacted_like_the_item(monkeypatch) -> None:
    def secrets(app: CayuApp) -> None:
        redact = app.redact_json

        def redact_json(value: Any) -> Any:
            if isinstance(value, str) and value in {"refuse_delete", "Not on this desk.", "denied"}:
                return REDACTED_SECRET
            return redact(value)

        monkeypatch.setattr(app, "redact_json", redact_json)

    item = _item_with(secrets)
    # What approving does is a closed word, so it stays readable.
    assert item["approval"]["calls"][1] == {
        "tool_name": REDACTED_SECRET,
        "on_grant": "denied",
        "reason": REDACTED_SECRET,
    }


def test_a_member_finds_and_reads_the_calls_of_their_own_conversations_only() -> None:
    app = calls_app(("ask_send", "ask_publish"), [], resource_access_policy=scoped.People())
    with scoped._client(app) as client:
        scoped._pause(client, app, "alice", "letters", agent="desk")
        # Found by the call that didn't ask first.
        [item] = scoped._items(client, "alice", q="ask_publish")
        assert [call["tool_name"] for call in item["approval"]["calls"]] == [
            "ask_send",
            "ask_publish",
        ]

        async def counted(person: str, q: str) -> int | None:
            access = await app.access(person)
            return (await access.inbox.counts(q=q)).total_count

        portal = _portal(client)
        assert portal.call(counted, "alice", "ask_publish") == 1
        assert portal.call(counted, "alice", "refuse_delete") == 0
        for other in ("bob", "carol"):
            assert scoped._items(client, other) == []
            assert portal.call(counted, other, "ask_publish") == 0


QUESTIONS = {
    "alone": ("ask_user",),
    "first": ("ask_user", "allow_read", "refuse_delete"),
    "last": ("allow_read", "made_up_by_the_model", "ask_user"),
}


@pytest.mark.parametrize("names", QUESTIONS.values(), ids=QUESTIONS)
def test_a_question_lists_the_calls_that_its_answer_lets_run(names: tuple[str, ...]) -> None:
    ran: list[str] = []
    app = calls_app(names, ran)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        assert ran == []
        [item] = _items(client, "signer")
        assert (item["kind"], item["question"], item["approval"]) == (
            "question",
            "Which city?",
            None,
        )
        outcomes = {
            "ask_user": ("ask_user", "eligible"),
            "allow_read": ("allow_read", "eligible"),
            "refuse_delete": ("refuse_delete", "denied"),
            "made_up_by_the_model": (None, "withheld"),
        }
        calls = item["question_calls"]
        assert calls == [
            {"tool_name": tool, "on_grant": on_grant, "reason": None}
            for tool, on_grant in (outcomes[name] for name in names)
        ]
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("signer")).json()
        assert state["item"]["question_calls"] == calls
        for name in ("allow_read", "refuse_delete", "made_up_by_the_model"):
            found = client.get("/api/inbox", params={"q": name}, headers=_as("signer")).json()
            listed = name in names and name != "made_up_by_the_model"
            assert len(found["items"]) == listed, name
        [action] = client.get("/api/pending-actions", headers=_as("signer")).json()["actions"]
        assert "question_calls" not in action

        settled = _settle(client, item["id"], "signer", decision="answer", answer="Oslo")
        assert settled.status_code == 200, settled.text
        _wait_for_status(client, app, "desk")
        assert ran == [name for name in names if name == "allow_read"]


def test_a_question_lists_the_runs_that_a_call_of_its_step_plans() -> None:
    app = calls_app(("ask_user", "ask_send"), [], policy=AllowAllToolPolicy(), planning=True)
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        [item] = _items(client, "signer")
        assert item["kind"] == "question"
        asking, sends = item["question_calls"]
        assert "planned_runs" not in asking
        assert sends["planned_runs"] == [
            {"tool_name": "run_in_copy", "place": "copy", "needs_approval": False, "reason": None}
        ]
        assert "private note" not in str(item)
        found = client.get("/api/inbox", params={"q": "run_in_copy"}, headers=_as("signer")).json()
        assert len(found["items"]) == 1


class _Letter(Tool):
    runs_in_any_session = True
    spec = ToolSpec(
        name="hold_letter",
        input_schema={"type": "object"},
        effect=ToolEffect.EXTERNAL,
        execution_profile_identity=identity("calls-hold-letter"),
    )

    def __init__(self, ran: list[str]) -> None:
        super().__init__()
        self.ran = ran

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        self.ran.append("hold_letter")
        return ToolResult(content="Sent.")


class HoldsLetters(ByName):
    execution_profile_identity = identity("calls-hold-policy")

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        if request.tool_name == "hold_letter":
            return ToolPolicyResult(decision=ToolPolicyDecision.HOLD, reason="Read it first.")
        return await super().authorize(request)


def test_a_call_held_beside_a_question_has_its_own_item_and_waits_on_after_the_answer() -> None:
    ran: list[str] = []
    names = ("hold_letter", "ask_user", "allow_read")
    app = calls_app(names, ran, policy=HoldsLetters(), extra=(_Letter(ran),))
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        items = {item["kind"]: item for item in _items(client, "signer")}
        assert set(items) == {"question", "approval"}
        assert [call["tool_name"] for call in items["question"]["question_calls"]] == [
            "ask_user",
            "allow_read",
        ]
        assert items["approval"]["tool_name"] == "hold_letter"

        answered = _settle(
            client, items["question"]["id"], "signer", decision="answer", answer="Oslo"
        )
        assert answered.status_code == 200, answered.text
        _wait_for_status(client, app, "desk")
        assert ran == ["allow_read"]
        [waiting] = _items(client, "signer")
        assert waiting["id"] == items["approval"]["id"]


def test_a_questions_calls_that_cannot_be_read_are_absent(monkeypatch) -> None:
    monkeypatch.setattr(_pending_approval_reader, "question_calls", lambda _pending: None)
    app = calls_app(("ask_user", "allow_read"), [])
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        [item] = _items(client, "signer")
        assert item["question"] == "Which city?"
        assert "question_calls" not in item


def test_a_question_stored_without_policy_evidence_lists_its_calls_too() -> None:
    app = calls_app(("ask_user", "allow_read", "refuse_delete", "made_up"), [])

    async def stored() -> dict[str, Any]:
        await pause(app)
        checkpoint = await app.session_store.load_checkpoint("desk")
        assert checkpoint is not None
        return checkpoint["pending_user_input"]

    question = asyncio.run(stored())
    # An earlier release stored each call's decision and no evidence beside it.
    for call in question["tool_calls"]:
        del call["policy_evidence"]
    calls = _pending_approval_reader.question_calls(PendingUserInput.model_validate(question))
    assert [(call.tool_name, call.on_grant) for call in calls] == [
        ("ask_user", "eligible"),
        ("allow_read", "eligible"),
        ("refuse_delete", "denied"),
        (None, "withheld"),
    ]


TAINT_REASON = "Tool call is protected after untrusted data entered the session."


def reading_waits() -> ToolPolicy:
    """``ask_send`` waits and brings outside text in, after which ``allow_read`` waits too."""

    protected = TaintAwareToolPolicy(
        taint_sources={"ask_send": ["mail"]}, protected_tools={"allow_read": ["mail"]}
    )
    return ApprovalFloorToolPolicy({"ask_send": "A person decides."}, inner=protected)


def test_a_call_that_waits_because_of_an_earlier_waiting_one_is_listed_with_its_reason() -> None:
    app = calls_app(("ask_send", "allow_read"), [], policy=reading_waits())
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(pause, app)
        [item] = _items(client, "signer")
        assert [
            (call["tool_name"], call["on_grant"], call["reason"])
            for call in item["approval"]["calls"]
        ] == [
            ("ask_send", "eligible", "A person decides."),
            ("allow_read", "eligible", TAINT_REASON),
        ]
