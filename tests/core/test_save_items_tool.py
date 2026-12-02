from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import ToolCompletionPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.tools import (
    ItemRefused,
    SaveItemsTool,
    ToolContext,
    ToolEffect,
    tool_result_payload_bytes,
)
from cayu.tools._terminal_bounds import (
    DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES,
    MIN_TOOL_TERMINAL_PAYLOAD_BYTES,
)

IDENTITY = ExecutionProfileBehaviorIdentity(
    name="tests:save-reviews", behavior_version="1", implementation_version="1"
)
SCHEMA = {
    "type": "object",
    "required": ["id", "verdict"],
    "properties": {"id": {"type": "string"}, "verdict": {"enum": ["ok", "flag"]}},
}


class Store:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], object] = {}
        self.calls: list[dict[str, object]] = []

    async def keep(self, ctx: ToolContext, kept: dict[str, object]) -> None:
        self.calls.append(kept)
        for key, value in kept.items():
            self.rows[(ctx.session_id, key)] = value


def check(ctx: ToolContext, item: dict) -> dict:
    if item["verdict"] == "flag" and not item.get("reason"):
        raise ItemRefused("A flagged item needs a reason.")
    return {**item, "checked": True}


def tool(store: Store, **options) -> SaveItemsTool:
    arguments = {
        "name": "save_reviews",
        "description": "Save the review of each transaction.",
        "item_schema": SCHEMA,
        "key": "id",
        "check": check,
        "keep": store.keep,
        "identity": IDENTITY,
    }
    return SaveItemsTool(**{**arguments, **options})


def run(save: SaveItemsTool, items: object):
    return asyncio.run(save.run(ToolContext(session_id="s"), {"items": items}))


def test_keeps_the_items_that_pass_and_refuses_each_other_with_its_problems() -> None:
    store = Store()
    result = run(
        tool(store),
        [
            {"id": "t1", "verdict": "ok"},
            {"id": "t2", "verdict": "flag"},
            {"id": "t3", "verdict": "maybe"},
            {"verdict": "ok"},
            {"id": "t1", "verdict": "ok"},
            "t5",
            {"id": "t6", "verdict": "flag", "reason": "duplicate charge"},
        ],
    )

    assert result.is_error
    assert store.calls == [
        {
            "t1": {"id": "t1", "verdict": "ok", "checked": True},
            "t6": {"id": "t6", "verdict": "flag", "reason": "duplicate charge", "checked": True},
        }
    ]
    assert store.rows.keys() == {("s", "t1"), ("s", "t6")}
    assert result.structured is not None
    assert list(result.structured["kept"]) == ["t1", "t6"]
    refused = {item["index"]: item for item in result.structured["refused"]}
    assert sorted(refused) == [1, 2, 3, 4, 5]
    assert refused[1]["key"] == "t2"
    assert list(refused[1]["problems"]) == ["A flagged item needs a reason."]
    assert "verdict" in refused[2]["problems"][0]
    assert refused[3]["key"] is None
    assert any("id must be" in problem for problem in refused[3]["problems"])
    assert "more than once" in refused[4]["problems"][0]
    assert refused[5]["key"] is None
    assert "Kept 2 of 7: t1, t6." in result.content
    assert "- t2: A flagged item needs a reason." in result.content
    assert "- item 5:" in result.content


def test_a_call_that_refuses_nothing_succeeds_and_awaits_an_async_check() -> None:
    store = Store()

    async def checked(ctx: ToolContext, item: dict) -> dict:
        return item

    result = run(tool(store, check=checked, item_schema={"type": "object"}), [{"id": 7}])

    assert not result.is_error
    assert store.rows == {("s", "7"): {"id": 7}}
    assert result.content == "Kept 1 of 1: 7."


def test_a_call_that_keeps_nothing_does_not_call_keep() -> None:
    store = Store()

    result = run(tool(store), [{"id": "t2", "verdict": "flag"}])

    assert result.is_error
    assert store.calls == []
    assert result.content.startswith("Kept 0 of 1.")


@pytest.mark.parametrize("items", [None, [], {"id": "t1"}])
def test_items_must_be_a_nonempty_list(items) -> None:
    store = Store()

    result = run(tool(store), items)

    assert result.is_error
    assert store.calls == []


def test_declares_its_effect_identity_schema_and_bound() -> None:
    spec = tool(Store()).spec

    assert spec.effect is ToolEffect.IDEMPOTENT
    assert spec.execution_profile_identity == IDENTITY
    assert spec.parallel_safe is False
    assert spec.max_terminal_payload_bytes == DEFAULT_RECORD_TOOL_TERMINAL_PAYLOAD_BYTES
    items = spec.input_schema["properties"]["items"]
    assert items["items"] == {"type": "object"}
    assert '"enum":["ok","flag"]' in items["description"]
    assert spec.input_schema["required"] == ["items"]

    custom = tool(Store(), effect=ToolEffect.EXTERNAL, max_terminal_payload_bytes=1).spec
    assert custom.effect is ToolEffect.EXTERNAL
    assert custom.max_terminal_payload_bytes == MIN_TOOL_TERMINAL_PAYLOAD_BYTES


def test_a_long_refusal_keeps_whole_items_and_counts_the_rest() -> None:
    def refuse(ctx: ToolContext, item: dict) -> dict:
        raise ItemRefused(f"{item['id']} needs a reason; " + "x" * 4096)

    store = Store()
    save = tool(store, check=refuse, max_terminal_payload_bytes=MIN_TOOL_TERMINAL_PAYLOAD_BYTES)
    items = [{"id": f"t{index}", "verdict": "ok"} for index in range(64)]

    result = asyncio.run(
        save.run(
            ToolContext(session_id="s", max_terminal_payload_bytes=MIN_TOOL_TERMINAL_PAYLOAD_BYTES),
            {"items": items},
        )
    )

    assert result.is_error
    assert tool_result_payload_bytes(result) <= MIN_TOOL_TERMINAL_PAYLOAD_BYTES
    assert result.structured is not None
    assert "terminal_payload_truncated" not in result.structured
    listed = list(result.structured["refused"])
    omitted = result.structured["items_omitted"]
    assert 0 < len(listed) < len(items)
    assert len(listed) + omitted == len(items)
    assert [item["key"] for item in listed] == [f"t{index}" for index in range(len(listed))]
    lines = result.content.split("\n")
    assert lines[1] == "Refused 64; fix these and send only them again:"
    refused_lines = lines[2:-1]
    assert refused_lines == [
        f"- t{index}: t{index} needs a reason; " + "x" * 4096 for index in range(len(listed))
    ]
    assert lines[-1].startswith(f"- {omitted} more refused, not listed for room.")
    # Without a runtime context it uses its own declared bound, the same way.
    assert run(save, items) == result


def test_a_first_refusal_too_long_to_list_whole_is_shortened_not_dropped() -> None:
    def refuse(ctx: ToolContext, item: dict) -> dict:
        raise ItemRefused(f"{item['id']} echoes: " + "x" * 40_000)

    save = tool(Store(), check=refuse, max_terminal_payload_bytes=MIN_TOOL_TERMINAL_PAYLOAD_BYTES)
    items = [{"id": "t0", "verdict": "ok"}, {"id": "t1", "verdict": "ok"}]

    result = asyncio.run(
        save.run(
            ToolContext(session_id="s", max_terminal_payload_bytes=MIN_TOOL_TERMINAL_PAYLOAD_BYTES),
            {"items": items},
        )
    )

    assert result.is_error
    assert tool_result_payload_bytes(result) <= MIN_TOOL_TERMINAL_PAYLOAD_BYTES
    assert result.structured is not None
    assert "terminal_payload_truncated" in result.structured
    assert "- t0: t0 echoes: x" in result.content
    assert [item["key"] for item in result.structured["refused"]] == ["t0", "t1"]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"item_schema": {"type": "nope"}}, ValueError),
        ({"key": " "}, ValueError),
        ({"key": 1}, TypeError),
        ({"check": "check"}, TypeError),
        ({"identity": None}, TypeError),
    ],
)
def test_construction_refuses_a_bad_declaration(options, error) -> None:
    with pytest.raises(error):
        tool(Store(), **options)


def test_ItemRefused_needs_a_problem() -> None:
    with pytest.raises(ValueError):
        ItemRefused()
    with pytest.raises(ValueError):
        ItemRefused(" ")


def _save(call_id: str, *items: dict) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(
            name="save_reviews", arguments={"items": list(items)}, id=call_id
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def test_the_run_ends_on_the_call_that_refuses_nothing() -> None:
    async def scenario() -> None:
        session_store = InMemorySessionStore()
        store = Store()
        provider = ScriptedModelProvider(
            [
                _save(
                    "c1",
                    {"id": "t1", "verdict": "ok"},
                    {"id": "t2", "verdict": "flag"},
                    {"id": "t3", "verdict": "maybe"},
                ),
                _save(
                    "c2",
                    {"id": "t2", "verdict": "flag", "reason": "card testing"},
                    {"id": "t3", "verdict": "ok"},
                ),
            ]
        )
        app = CayuApp(session_store=session_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="my-agent", model="scripted-model"), tools=[tool(store)])
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="my-agent",
                    session_id="s",
                    messages=[Message.text("user", "Review these.")],
                    tool_completion=ToolCompletionPolicy(tool_names=["save_reviews"]),
                )
            )
        ]

        assert (await session_store.load("s")).status == SessionStatus.COMPLETED, [
            (event.type, event.payload) for event in events
        ]
        assert len(provider.requests) == 2
        assert store.rows.keys() == {("s", "t1"), ("s", "t2"), ("s", "t3")}
        assert [list(call) for call in store.calls] == [["t1"], ["t2", "t3"]]
        first = next(event for event in events if event.type == "tool.call.failed")
        refused = first.payload["result"]["structured"]["refused"]
        assert [item["key"] for item in refused] == ["t2", "t3"]
        completed = next(event for event in events if event.type == "session.completed")
        assert completed.payload["tool_completion"]["result"]["structured"] == {
            "kept": ["t2", "t3"],
            "refused": [],
        }

    asyncio.run(scenario())
