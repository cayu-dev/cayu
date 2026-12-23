"""Asking an agent about the approval or question it is waiting on."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import contextmanager
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from tests.server.test_server_inbox import (
    _QUESTION,
    _ApproveNotes,
    _as,
    _authenticate,
    _items,
    _NoteTool,
    _pause,
    _portal,
    _settle,
    _wait_for_status,
)

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.budgets.base import BudgetLimit
from cayu.context import StructuredOutputSpec
from cayu.deadlines import ExecutionDeadline
from cayu.evals import ScriptedModelProvider
from cayu.messages import MessageRole
from cayu.providers import ModelRequest, ModelStreamEvent
from cayu.providers.hosted import OpenAIWebSearch
from cayu.runtime import RequireFinalTool
from cayu.server import ServerConfig, create_server
from cayu.session_metadata import INBOX_ASK_METADATA_KEY
from cayu.sessions.requests import ForkSessionRequest
from cayu.storage import SQLiteSessionStore
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.worker import TaskHandlerOutcome, run_task_worker
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AllowAllToolPolicy
from cayu.tools.policy_router import ToolPolicyRouter
from cayu.tools.user_input import UserInputTool

BUDGET = BudgetLimit.usd(5, scope="causal", key="paused", allow_unpriced=True)


def _text(message: Message) -> str:
    return "".join(getattr(part, "text", "") for part in message.content)


class _Model:
    """Pauses the agent, then answers what it is asked; ``broken`` fails the next answer."""

    def __init__(self) -> None:
        self.asked: list[ModelRequest] = []
        self.broken = False
        self.held = False

    def __call__(self, request: ModelRequest) -> list[ModelStreamEvent]:
        if any("side conversation" in _text(message) for message in request.messages):
            self.asked.append(request)
            if self.broken:
                self.broken = False
                raise RuntimeError("The provider is down.")
            text = f"Answer {len(self.asked)}."
        elif any(message.role is MessageRole.TOOL for message in request.messages):
            text = "Finished."
        else:
            name, arguments = (
                ("ask_user", {"question": _QUESTION, "options": ["staging", "production"]})
                if request.model == "ask"
                else ("record", {"note": "a private note"})
            )
            return [
                ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        return [
            ModelStreamEvent.text_delta(text),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]


class _Provider(ScriptedModelProvider):
    """Holds an answer back while the model's ``held`` is set."""

    def __init__(self, model: _Model) -> None:
        super().__init__(response_factory=model)
        self._model = model

    async def stream(self, request: ModelRequest):
        while self._model.held:
            await asyncio.sleep(0.01)
        async for event in super().stream(request):
            yield event


@pytest.fixture(params=["memory", "sqlite"])
def served(request, tmp_path):
    model = _Model()
    options = (
        {}
        if request.param == "memory"
        else {"session_store": SQLiteSessionStore(tmp_path / "ask.db")}
    )
    app = CayuApp(enable_logging=False, **options)
    app.register_provider(_Provider(model), default=True)
    app.register_agent(AgentSpec(name="asker", model="ask"), tools=[UserInputTool()])
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool()],
        tool_policy=_ApproveNotes(),
    )
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        yield client, app, model


def _ask(client: TestClient, item_id: str, question: str, person: str = "signer"):
    return client.post(
        f"/api/inbox/{item_id}/ask", json={"question": question}, headers=_as(person)
    )


def _conversation(client: TestClient, item_id: str, person: str = "signer") -> dict:
    """The conversation once nothing is being answered."""

    for _attempt in range(500):
        response = client.get(f"/api/inbox/{item_id}/ask", headers=_as(person))
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "private, no-store"
        if not response.json()["answering"]:
            return response.json()
        time.sleep(0.01)
    raise AssertionError("The agent never answered.")


def test_a_person_asks_and_asks_again_and_the_request_stays_as_it_was(served) -> None:
    client, app, model = served
    _pause(client, app, "paused", "approver")
    (item,) = _items(client, "signer")
    before = _portal(client).call(app.session_store.load_checkpoint, "paused")
    assert _conversation(client, item["id"]) == {
        "item_id": item["id"],
        "session_id": None,
        "messages": [],
        "answering": False,
        "failed": False,
    }

    asked = _ask(client, item["id"], "Why this one?")
    assert asked.status_code == 200, asked.text
    _conversation(client, item["id"])
    again = _ask(client, item["id"], "And if I refuse?")
    assert again.status_code == 200, again.text
    told = _conversation(client, item["id"])

    assert [(one["sender"], one["text"]) for one in told["messages"]] == [
        ("person", "Why this one?"),
        ("agent", "Answer 1."),
        ("person", "And if I refuse?"),
        ("agent", "Answer 2."),
    ]
    first, second = model.asked
    # It can only talk, it knows what waits, and the second question follows the first.
    assert [list(request.tools) for request in model.asked] == [[], []]
    briefing = next(_text(one) for one in first.messages if "side conversation" in _text(one))
    assert "record" in briefing
    assert "Approve the September correction package." in briefing
    assert "a private note" not in str(first.messages)
    assert [_text(one) for one in second.messages][-3:] == [
        "Why this one?",
        "Answer 1.",
        "And if I refuse?",
    ]
    assert sum("side conversation" in _text(one) for one in second.messages) == 1

    # The paused session took no part, so the request is decided as ever.
    assert _portal(client).call(app.session_store.load_checkpoint, "paused") == before
    assert [one["id"] for one in _items(client, "signer")] == [item["id"]]
    assert _settle(client, item["id"], "signer", decision="approve").status_code == 200
    _wait_for_status(client, app, "paused")
    # Afterwards it can be read and takes no more questions.
    assert _conversation(client, item["id"])["messages"] == told["messages"]
    refused = _ask(client, item["id"], "Too late?")
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "already_settled"
    assert len(model.asked) == 2


def test_a_question_says_what_it_asked(served) -> None:
    client, app, model = served
    _pause(client, app, "paused", "asker")
    (item,) = _items(client, "signer")
    assert _ask(client, item["id"], "What is the difference?").status_code == 200
    assert _conversation(client, item["id"])["messages"][-1]["text"] == "Answer 1."
    said = " ".join(_text(one) for one in model.asked[0].messages)
    assert _QUESTION in said
    assert "staging, production" in said


def test_each_person_has_a_conversation_of_their_own(served) -> None:
    client, app, model = served
    _pause(client, app, "paused", "approver")
    (item,) = _items(client, "signer")
    assert _ask(client, item["id"], "Why?").status_code == 200
    mine = _conversation(client, item["id"])
    assert _conversation(client, item["id"], "bystander")["messages"] == []
    assert _ask(client, item["id"], "Who asked?", "bystander").status_code == 200
    theirs = _conversation(client, item["id"], "bystander")
    assert theirs["session_id"] != mine["session_id"]
    assert "Why?" not in [_text(one) for one in model.asked[1].messages]
    assert _conversation(client, item["id"]) == mine


def test_a_question_without_an_answer_says_so_and_can_be_asked_again(served) -> None:
    client, app, model = served
    _pause(client, app, "paused", "approver")
    (item,) = _items(client, "signer")
    model.broken = True
    assert _ask(client, item["id"], "Why?").status_code == 200
    failed = _conversation(client, item["id"])
    assert failed["failed"] is True
    assert _ask(client, item["id"], "Why, again?").status_code == 200
    told = _conversation(client, item["id"])
    assert told["failed"] is False
    assert told["messages"][-1] == {"sender": "agent", "text": "Answer 2."}


def test_a_blank_question_and_an_unknown_item_are_refused(served) -> None:
    client, app, _model = served
    _pause(client, app, "paused", "approver")
    (item,) = _items(client, "signer")
    assert _ask(client, item["id"], "  ").status_code == 422
    _portal(client).call(lambda: app.delete_session("paused", finished_only=False))
    assert _ask(client, item["id"], "Why?").status_code == 404
    gone = client.get(f"/api/inbox/{item['id']}/ask", headers=_as("signer"))
    assert gone.status_code == 404


def test_the_paused_runs_budget_holds_for_its_answers(served) -> None:
    client, app, _model = served

    async def pause() -> None:
        async for _event in app.run(
            RunRequest(
                agent_name="approver",
                session_id="paused",
                messages=[Message.text("user", "go")],
                budget_limits=(BUDGET,),
            )
        ):
            pass

    seen = []
    resume = app.resume

    def watched(request):
        seen.append(request)
        return resume(request)

    app.resume = watched
    _portal(client).call(pause)
    (item,) = _items(client, "signer")
    assert _ask(client, item["id"], "Why?").status_code == 200
    _conversation(client, item["id"])
    (request,) = seen
    assert [limit.key for limit in request.budget_limits] == [BUDGET.key]
    source = _portal(client).call(app.session_store.load, "paused")
    fork = _portal(client).call(app.session_store.load, request.session_id)
    assert fork.causal_budget_id == source.causal_budget_id
    assert fork.metadata[INBOX_ASK_METADATA_KEY]["asked_by"] == "signer"


def test_one_question_at_a_time_and_the_request_can_be_decided_meanwhile(served) -> None:
    client, app, model = served
    _pause(client, app, "paused", "approver")
    (item,) = _items(client, "signer")
    model.held = True
    asked = _ask(client, item["id"], "Why?")
    assert asked.status_code == 200, asked.text
    assert asked.json()["answering"] is True
    assert asked.json()["failed"] is False
    busy = _ask(client, item["id"], "Well?")
    assert (busy.status_code, busy.json()["detail"]) == (
        409,
        "The agent is still answering your last question.",
    )
    assert _settle(client, item["id"], "signer", decision="deny").status_code == 200
    model.held = False
    assert _conversation(client, item["id"])["messages"][-1]["text"] == "Answer 1."


def test_a_session_paused_inside_a_task_can_be_asked() -> None:
    tasks = InMemoryTaskStore()
    model = _Model()
    app = CayuApp(enable_logging=False, task_store=tasks)
    app.register_provider(_Provider(model), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool()],
        tool_policy=_ApproveNotes(),
    )

    async def pause(runtime, task, worker_id):
        async for _event in runtime.run(
            RunRequest(
                agent_name="approver",
                session_id="paused",
                task_id=task.id,
                task_worker_id=worker_id,
                task_lease_expires_at=task.lease_expires_at,
                messages=[Message.text("user", "go")],
            )
        ):
            pass
        return TaskHandlerOutcome.SESSION_INTERRUPTED

    async def work() -> None:
        await tasks.create_task(
            TaskCreate(task_id="job-1", type="job", assigned_agent_name="approver")
        )
        await run_task_worker(
            app, tasks, pause, worker_id="worker", query=TaskQuery(type="job"), max_tasks=1
        )

    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(work)
        before = _portal(client).call(tasks.load_task, "job-1")
        (item,) = _items(client, "signer")
        asked = _ask(client, item["id"], "Why?")
        assert asked.status_code == 200, asked.text
        assert _conversation(client, item["id"])["messages"][-1]["text"] == "Answer 1."
        assert _portal(client).call(tasks.load_task, "job-1") == before


class _LookUp(Tool):
    """Reads something, as its ``effect`` says."""

    def __init__(self, name: str, effect: ToolEffect = ToolEffect.NONE) -> None:
        super().__init__(
            ToolSpec(
                name=name,
                description="Look an order up.",
                input_schema={"type": "object", "properties": {}, "additionalProperties": False},
                effect=effect,
            )
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content="The order was signed on Monday.")


def test_an_application_may_let_an_answer_look_things_up() -> None:
    offered: list[list[str]] = []
    answers = _Model()

    def model(request: ModelRequest) -> list[ModelStreamEvent]:
        if not any("side conversation" in _text(message) for message in request.messages):
            return answers(request)
        offered.append(sorted(tool["name"] for tool in request.tools))
        if request.tools and request.messages[-1].role is not MessageRole.TOOL:
            return [
                ModelStreamEvent.text_delta("Let me check."),
                ModelStreamEvent.tool_call(id="look", name="find_order", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        return [
            ModelStreamEvent.text_delta("It was signed on Monday."),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ]

    app = CayuApp(enable_logging=False, inbox_ask_tools=True)
    app.register_provider(ScriptedModelProvider(response_factory=model), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[
            _NoteTool(),
            _LookUp("find_order"),
            _LookUp("send_order", ToolEffect.EXTERNAL),
            _LookUp("read_ledger"),
        ],
        # Neither what changes something nor what a person approves is ever offered.
        tool_policy=ToolPolicyRouter(
            {"record": _ApproveNotes(), "read_ledger": _ApproveNotes()},
            default=AllowAllToolPolicy(),
        ),
    )
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "paused", "approver")
        (item,) = _items(client, "signer")
        before = _portal(client).call(app.session_store.load_checkpoint, "paused")
        assert _ask(client, item["id"], "When was it signed?").status_code == 200
        told = _conversation(client, item["id"])

        assert offered == [["find_order"], ["find_order"]]
        assert [one["text"] for one in told["messages"]] == [
            "When was it signed?",
            "Let me check.",
            "It was signed on Monday.",
        ]
        assert not told["failed"]
        assert _portal(client).call(app.session_store.load_checkpoint, "paused") == before

        # Once the setting is off the answer can still be read, and no question reaches the tool.
        app._inbox_ask_tools = False
        assert _conversation(client, item["id"]) == told
        assert _ask(client, item["id"], "Are you sure?").status_code == 200
        assert [one["text"] for one in _conversation(client, item["id"])["messages"]] == [
            "Are you sure?",
            "It was signed on Monday.",
        ]
        assert offered[-1] == []

        # Turned on again: a third conversation, not the first one.
        app._inbox_ask_tools = True
        assert _ask(client, item["id"], "And who signed?").status_code == 200
        assert _conversation(client, item["id"])["messages"][0]["text"] == "And who signed?"


def test_changing_the_setting_while_the_agent_answers_loses_nothing() -> None:
    model = _Model()
    app = CayuApp(enable_logging=False, inbox_ask_tools=True)
    app.register_provider(_Provider(model), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool(), _LookUp("find_order")],
        tool_policy=ToolPolicyRouter({"record": _ApproveNotes()}, default=AllowAllToolPolicy()),
    )
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "paused", "approver")
        (item,) = _items(client, "signer")
        model.held = True
        asked = _ask(client, item["id"], "Why?").json()
        app._inbox_ask_tools = False
        told = client.get(f"/api/inbox/{item['id']}/ask", headers=_as("signer")).json()
        assert told["answering"] is True and told["session_id"] == asked["session_id"]
        assert _ask(client, item["id"], "Well?").status_code == 409
        model.held = False
        assert [one["text"] for one in _conversation(client, item["id"])["messages"]] == [
            "Why?",
            "Answer 1.",
        ]


def test_words_before_a_lookup_are_not_the_answer() -> None:
    paused = _Model()

    def model(request: ModelRequest) -> list[ModelStreamEvent]:
        if not any("side conversation" in _text(message) for message in request.messages):
            return paused(request)
        if request.messages[-1].role is MessageRole.TOOL:
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        return [
            ModelStreamEvent.text_delta("Let me check."),
            ModelStreamEvent.tool_call(id="look", name="find_order", arguments={}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(enable_logging=False, inbox_ask_tools=True)
    app.register_provider(ScriptedModelProvider(response_factory=model), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool(), _LookUp("find_order")],
        tool_policy=ToolPolicyRouter({"record": _ApproveNotes()}, default=AllowAllToolPolicy()),
    )
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "paused", "approver")
        (item,) = _items(client, "signer")
        assert _ask(client, item["id"], "When was it signed?").status_code == 200
        told = _conversation(client, item["id"])
        assert told["messages"][-1]["text"] == "Let me check."
        assert told["failed"] is True


def test_an_agent_this_server_no_longer_has_cannot_be_asked() -> None:
    app = CayuApp(enable_logging=False, inbox_ask_tools=True)
    app.register_provider(_Provider(_Model()), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool()],
        tool_policy=_ApproveNotes(),
    )
    with TestClient(
        create_server(app, config=ServerConfig.protected(_authenticate)),
        raise_server_exceptions=False,
    ) as client:
        _pause(client, app, "paused", "approver")
        (item,) = _items(client, "signer")
        app._agents.pop("approver")
        asked = _ask(client, item["id"], "Why?")
        assert asked.status_code == 409, asked.text


def test_looking_things_up_is_a_setting_that_is_off_by_default() -> None:
    (setting,) = [
        one
        for one in CayuApp(enable_logging=False).managed_settings()
        if one.key == "inbox.ask_tools"
    ]
    assert (setting.default, setting.applies) == (False, "live")
    app = CayuApp(enable_logging=False, inbox_ask_tools=True)
    assert app.managed_setting_value("inbox.ask_tools") is True


def _run(client: TestClient, app: CayuApp, **options) -> None:
    async def run() -> None:
        async for _event in app.run(
            RunRequest(
                **{
                    "agent_name": "approver",
                    "session_id": "paused",
                    "messages": [Message.text("user", "go")],
                    **options,
                }
            )
        ):
            pass

    _portal(client).call(run)


class _Searching(ScriptedModelProvider):
    def preflight_hosted_tools(self, **_options) -> None:
        """It takes the agent's web search."""


@contextmanager
def _serving(answer, *, store=None, **agent):
    """An agent paused on an approval, which answers what it is asked with ``answer``'s events."""

    model = _Model()
    asked: list[ModelRequest] = []

    def respond(request: ModelRequest) -> list[ModelStreamEvent]:
        if not any("side conversation" in _text(message) for message in request.messages):
            return model(request)
        asked.append(request)
        return answer(request)

    app = CayuApp(enable_logging=False, session_store=store)
    app.register_provider(_Searching(response_factory=respond), default=True)
    app.register_agent(
        AgentSpec(name="approver", model="approve"),
        tools=[_NoteTool()],
        tool_policy=_ApproveNotes(),
        **agent,
    )
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        yield client, app, asked


def _says(text: str, reason: str = "stop"):
    return lambda _request: [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": reason}),
    ]


def test_an_agent_with_a_structured_output_answers_in_it() -> None:
    def answer(request: ModelRequest) -> list[ModelStreamEvent]:
        (tool,) = request.tools
        return [
            ModelStreamEvent.text_delta("Here it is."),
            ModelStreamEvent.tool_call(
                id="submit", name=tool["name"], arguments={"output": {"why": "It is due."}}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    spec = StructuredOutputSpec(
        name="Answer",
        json_schema={
            "type": "object",
            "properties": {"why": {"type": "string"}},
            "required": ["why"],
            "additionalProperties": False,
        },
    )
    with _serving(answer) as (client, app, _asked):
        _run(client, app, structured_output=spec)
        (item,) = _items(client, "signer")
        assert _ask(client, item["id"], "Why?").status_code == 200
        told = _conversation(client, item["id"])
    assert told["failed"] is False
    question, given = told["messages"]
    assert question == {"sender": "person", "text": "Why?"}
    assert (given["sender"], json.loads(given["text"])) == ("agent", {"why": "It is due."})


def test_an_answer_is_one_turn_without_the_agents_web_search() -> None:
    """The policy that holds the paused work to its end, and the search, are not for it."""

    with _serving(
        _says("Because it is due."),
        loop_policies=[RequireFinalTool(["record"])],
        hosted_tools=[OpenAIWebSearch()],
    ) as (client, app, asked):
        _run(client, app)
        (item,) = _items(client, "signer")
        assert _ask(client, item["id"], "Why?").status_code == 200
        told = _conversation(client, item["id"])
    assert [one["text"] for one in told["messages"]] == ["Why?", "Because it is due."]
    assert told["failed"] is False
    assert [request.hosted_tools for request in asked] == [()]


def test_an_answer_cut_off_is_not_an_answer() -> None:
    with _serving(_says("Because it", "length")) as (client, app, _asked):
        _run(client, app)
        (item,) = _items(client, "signer")
        assert _ask(client, item["id"], "Why?").status_code == 200
        assert _conversation(client, item["id"])["failed"] is True


def test_a_run_out_of_time_is_refused_with_the_reason(monkeypatch) -> None:
    with _serving(_says("Late.")) as (client, app, asked):
        _run(client, app, execution_deadline=ExecutionDeadline.after(3600))
        (item,) = _items(client, "signer")

        class Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime.now(tz) + timedelta(hours=2)

        monkeypatch.setattr("cayu.deadlines.datetime", Later)
        refused = _ask(client, item["id"], "Why?")
    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"].startswith("The time its run was given has passed")
    assert asked == []


def test_a_conversation_starts_after_what_was_compacted(tmp_path) -> None:
    store = SQLiteSessionStore(tmp_path / "ask.db")
    with _serving(_says("Because it is due."), store=store) as (client, app, asked):
        _run(client, app, messages=[Message.text("user", text) for text in ("old", "older", "go")])

        def drop_the_oldest(connection) -> None:
            with connection:
                connection.execute(
                    "DELETE FROM cayu_transcript_messages WHERE sequence IN "
                    "(SELECT sequence FROM cayu_transcript_messages ORDER BY sequence LIMIT 2)"
                )

        _portal(client).call(store._run_write, drop_the_oldest)
        kept = _portal(client).call(app.session_store.load_transcript, "paused")
        assert len(kept) < _portal(client).call(app.session_store.load_transcript_cursor, "paused")
        (item,) = _items(client, "signer")
        assert _ask(client, item["id"], "Why?").status_code == 200
        told = _conversation(client, item["id"])
    assert [one["text"] for one in told["messages"]] == ["Why?", "Because it is due."]
    assert "go" in [_text(message) for message in asked[0].messages]


@pytest.mark.parametrize("request_type", [RunRequest, ForkSessionRequest])
def test_no_caller_marks_a_session_as_one_that_only_answers(request_type) -> None:
    named = (
        {"agent_name": "approver", "messages": [Message.text("user", "go")]}
        if request_type is RunRequest
        else {"source_session_id": "paused"}
    )
    with pytest.raises(ValueError, match="runtime-owned inbox-ask authority"):
        request_type(**named, metadata={INBOX_ASK_METADATA_KEY: {}})
