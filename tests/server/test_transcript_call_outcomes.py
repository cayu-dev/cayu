"""A transcript page tells a call that nobody carried out from one that ran and failed."""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.core.test_held_tool_call_proposals import SendMail
from tests.core.test_held_tool_call_rules import Clock, _decide
from tests.core.test_held_tool_calls import MAIL, PerTool, calls, make_app, proposals, say, turn

import cayu.runtime
from cayu.approvals import ToolApprovalDecision
from cayu.events import Event, EventType
from cayu.runtime._event_projection import _POLICY_DENIAL_DECISIONS
from cayu.server import ServerConfig, create_server
from cayu.server._transcript_parts import _outcome, add_outcomes
from cayu.sessions._tool_round_publication_rules import _TOOL_ROUND_TERMINAL_EVENT_TYPES
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import ToolPolicyDecision
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec


class _Named(Tool):
    def __init__(self, name: str) -> None:
        self.spec = ToolSpec(
            name=name,
            input_schema={"type": "object"},
            effect=ToolEffect.NONE,
            max_terminal_payload_bytes=65536,
        )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        # A tool can write what it likes into its result, a decision too.
        return ToolResult(
            content="No route.",
            is_error=True,
            structured={"decision": "deny", "metadata": {"held_tool_call": "x"}, "pad": "p" * 600},
        )


def test_only_a_call_that_was_not_carried_out_has_an_outcome() -> None:
    policy = PerTool(
        send_mail=ToolPolicyDecision.HOLD,
        ban=ToolPolicyDecision.DENY,
        pay=ToolPolicyDecision.REQUIRE_APPROVAL,
    )
    step = calls(MAIL, ("ban", {}), ("pay", {}), first=1)
    app, _ = make_app(
        [calls(("lookup", {}), first=9), step, say()],
        [SendMail(), _Named("ban"), _Named("pay"), _Named("lookup")],
        policy=policy,
    )

    async def talk() -> str:
        await turn(app)
        [held] = await proposals(app)
        await _decide(app, "talk", ToolApprovalDecision.DENY)
        return held

    held = asyncio.run(talk())
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        for params in ({}, {"max_part_bytes": 256}):
            page = client.get("/api/sessions/talk/transcript", params=params).json()
            results = {
                part["tool_name"]: part
                for message in page["messages"]
                for part in message["content"]
                if part["type"] == "tool_result"
            }
            assert all(part["is_error"] for part in results.values())
            assert {name: part.get("outcome") for name, part in results.items()} == {
                "lookup": None,
                "send_mail": "held",
                "ban": "denied",
                "pay": "denied",
            }
            assert results["send_mail"]["held_session_id"] == held
            assert [name for name, part in results.items() if "held_session_id" in part] == [
                "send_mail"
            ]
        for message in client.get("/api/sessions/talk/transcript").json()["messages"]:
            single = client.get(f"/api/sessions/talk/transcript/{message['index']}")
            assert single.json() == message


FAILED, BLOCKED, DENIED, COMPLETED = (
    EventType.TOOL_CALL_FAILED,
    EventType.TOOL_CALL_BLOCKED,
    EventType.TOOL_CALL_APPROVAL_DENIED,
    EventType.TOOL_CALL_COMPLETED,
)
BY_POLICY = {"denied_by": "tool_policy"}
SIMULATED = {"simulated": True}
RAN: tuple[dict, None] = ({}, None)


def _held(status: str, denied_by: str = "tool_policy") -> dict:
    marks = {"held_tool_call": "waits", "held_tool_call_status": status}
    return {"denied_by": denied_by, "metadata": marks}


# Every place in the runtime that publishes the terminal of a call: file, function and type, and
# for each of its places what the event carries and what that means. ``None``: the call failed,
# or whether it ran isn't known. A completed call has no error to explain.
PUBLISHED: dict[tuple[str, str, EventType], list[tuple[dict, str | None]]] = {
    ("_closed_subagent_calls", "settle_closed_subagent_calls", FAILED): [RAN],
    ("_durable_tool_round", "_interrupted_tool_call_event", FAILED): [RAN],
    ("_durable_tool_round", "_limit_reached_tool_call_event", FAILED): [RAN],
    ("_durable_tool_round", "publish_recovered", BLOCKED): [
        ({"blocked_by": "tool_exposure"}, "not_run")
    ],
    ("_durable_tool_round", "publish_recovered", FAILED): [RAN],
    ("_incomplete_session_recovery", "_publish_stranded_approval_denial", DENIED): [
        ({"expired": False}, "denied")
    ],
    ("_loop_policy_closure", "policy_blocked_event", BLOCKED): [
        ({"blocked_by": "loop_policy"}, "not_run")
    ],
    ("_loop_policy_closure", "unexposed_policy_blocked_event", BLOCKED): [
        ({"blocked_by": "tool_exposure"}, "not_run")
    ],
    ("_paused_tool_round", "reject_policy", BLOCKED): [
        ({"blocked_by": "policy_evaluation_ambiguous"}, "not_run")
    ],
    ("_paused_tool_round", "reject_policy", FAILED): [
        ({"registration_state": "unregistered_at_policy_plan"}, None)
    ],
    ("_recovery_coordinator", "_recover_terminal_foreground_effects_at_human_gate", FAILED): [RAN],
    ("_recovery_coordinator", "_recover_tool_round_claimed", FAILED): [RAN],
    ("_recovery_coordinator", "_settle_tool_effect_reconciliation", FAILED): [RAN],
    ("_recovery_coordinator", "continue_tool_approval_resolution", BLOCKED): [
        (BY_POLICY, "denied")
    ],
    ("_recovery_coordinator", "continue_tool_approval_resolution", DENIED): [
        # Its last event says that it expired, beside the one of that type.
        ({"expired": True}, "not_run")
    ],
    ("_recovery_coordinator", "continue_user_input_resolution", BLOCKED): [(BY_POLICY, "denied")],
    ("_recovery_coordinator", "recover_tool_approval", FAILED): [RAN],
    ("_recovery_coordinator", "recover_user_input", FAILED): [RAN],
    ("_session_abandonment", "with_recorded_ending", DENIED): [({}, "denied")],
    ("_structured_output_tool_round", "_structured_output_tool_terminal_event", FAILED): [RAN],
    ("_tool_effect_preparation_recovery", "settle_prepared_tool_effects", FAILED): [RAN],
    ("_tool_invocation/invocation", "execute", BLOCKED): [
        ({"blocked_by": "tool_exposure"}, "not_run"),
        ({"blocked_by": "fork_controller_allowance"}, "not_run"),
        ({**BY_POLICY, **SIMULATED}, "denied"),
        (_held("pending_approval", "held"), "held"),
        ({"blocked_by": "before_tool_call_hook"}, "not_run"),
        ({**BY_POLICY, "blocked_by": "tool_policy_reauthorization"}, "denied"),
        ({"blocked_by": "workspace_in_use"}, "not_run"),
        ({"denied_by": "command_policy"}, "denied"),
    ],
    ("_tool_invocation/invocation", "execute", FAILED): [
        ({"blocked_by": "targeted_tool_native"}, "not_run"),
        ({"blocked_by": "mcp_catalogue_authority"}, "not_run"),
        # The tool isn't registered, or its workspace can't be observed.
        RAN,
        RAN,
        (SIMULATED, "not_run"),
        ({"short_circuited_by": "before_tool_call_hook"}, "not_run"),
        RAN,
    ],
    ("_tool_invocation/terminal", "settle_admission_refusal", FAILED): [RAN],
    ("_tool_round_continuation", "_stage_simulated_sibling", BLOCKED): [
        ({**BY_POLICY, **SIMULATED}, "denied")
    ],
    ("_tool_round_continuation", "_stage_simulated_sibling", FAILED): [(SIMULATED, "not_run")],
    ("_tool_round_continuation", "fence_restarted", BLOCKED): [({"recovered": True}, "not_run")],
    ("_tool_round_executor", "_abnormal_tool_termination_items", FAILED): [RAN],
    # It prepares a result as it would be published and publishes nothing.
    ("_tool_round_staging", "tool_result_as_published", FAILED): [RAN],
}
# What the same places publish of a denial that isn't one: a limit, invalid arguments, or a held
# call that a person didn't refuse.
OTHER_DENIALS = [
    ({"denied_by": "fork_tool_call_limit"}, "not_run"),
    ({**BY_POLICY, "metadata": {"reason": "invalid_arguments"}}, "not_run"),
    (_held("completed", "held"), "held"),
    (_held("denied"), "denied"),
    (_held("blocked"), "denied"),
    (_held("expired"), "not_run"),
    (_held("closed"), "not_run"),
    (_held("failed"), None),
    (_held("unknown"), None),
    (_held("deleted"), None),
]


def _places() -> dict[tuple[str, str, EventType], int]:
    """The places that name a terminal's type for an event, read from the runtime's source."""

    folder = Path(cayu.runtime.__file__).parent
    names = {kind.name: kind for kind in _TOOL_ROUND_TERMINAL_EVENT_TYPES}
    found: Counter[tuple[str, str, EventType]] = Counter()

    def read(node: ast.AST, module: str, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inside = function
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                inside = child.name
            value = None
            if (isinstance(child, ast.keyword) and child.arg in ("type", "event_type")) or (
                isinstance(child, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "event_type"
                    for target in child.targets
                )
            ):
                value = child.value
            if value is not None and not isinstance(value, ast.Compare):
                kinds = {
                    names[item.attr]
                    for item in ast.walk(value)
                    if isinstance(item, ast.Attribute) and item.attr in names
                }
                found.update((module, inside, kind) for kind in kinds if kind is not COMPLETED)
            read(child, module, inside)

    for path in sorted(folder.rglob("*.py")):
        if "TOOL_CALL_" in (text := path.read_text(encoding="utf-8")):
            read(ast.parse(text), path.relative_to(folder).with_suffix("").as_posix(), "")
    return dict(found)


def test_every_place_that_publishes_a_terminal_has_a_line() -> None:
    """A new place needs a line in ``PUBLISHED`` that says what its event means."""

    assert _places() == {place: len(events) for place, events in PUBLISHED.items()}
    assert {kind for _, _, kind in PUBLISHED} | {COMPLETED} == _TOOL_ROUND_TERMINAL_EVENT_TYPES
    # Who can deny a call, by the runtime's own list.
    named = {
        payload["denied_by"]
        for payload, _ in (
            *OTHER_DENIALS,
            *(item for items in PUBLISHED.values() for item in items),
        )
        if "denied_by" in payload
    }
    assert named == set(_POLICY_DENIAL_DECISIONS)


@pytest.mark.parametrize(
    ("kind", "payload", "expected"),
    [
        *(
            pytest.param(place[-1], *event, id=f"{place[0]}-{place[1]}-{index}")
            for place, events in PUBLISHED.items()
            for index, event in enumerate(events)
        ),
        *((BLOCKED, *event) for event in OTHER_DENIALS),
    ],
)
def test_what_each_terminal_says_of_its_call(kind, payload, expected) -> None:
    event = Event(type=kind, session_id="talk", payload=payload)
    assert _outcome(event, str).get("outcome") == expected


def test_an_approval_nobody_answered_in_time_was_not_denied() -> None:
    clock = Clock()

    class Asks(PerTool):
        async def authorize(self, request):
            decided = await super().authorize(request)
            if decided.decision is ToolPolicyDecision.REQUIRE_APPROVAL:
                decided.approval_expires_in_seconds = 60
            return decided

    app, _ = make_app(
        [calls(("pay", {})), say()],
        [_Named("pay")],
        policy=Asks(pay=ToolPolicyDecision.REQUIRE_APPROVAL),
        clock=clock,
    )

    async def talk() -> None:
        await turn(app)
        clock.now += timedelta(minutes=5)
        await _decide(app, "talk", ToolApprovalDecision.APPROVE)

    asyncio.run(talk())
    [result] = _results(app)
    assert (result["is_error"], result["outcome"]) == (True, "not_run")


def _results(app) -> list[dict]:
    with TestClient(create_server(app, config=ServerConfig.local_development())) as client:
        page = client.get("/api/sessions/talk/transcript").json()
    return [
        part
        for message in page["messages"]
        for part in message["content"]
        if part["type"] == "tool_result"
    ]


@pytest.mark.parametrize("durable", [False, True], ids=["memory", "sqlite"])
def test_only_the_calls_of_the_page_are_read(durable, tmp_path, monkeypatch) -> None:
    """The model gives two calls one ID: a denied one, and later one that fails."""

    store = SQLiteSessionStore(tmp_path / "s.db") if durable else InMemorySessionStore()
    app, _ = make_app(
        [calls(("ban", {})), say(), calls(("lookup", {})), say()],
        [_Named("ban"), _Named("lookup")],
        policy=PerTool(ban=ToolPolicyDecision.DENY),
        store=store,
    )

    async def talk() -> list[list[dict]]:
        await turn(app)
        await turn(app, "Again.")
        window = await store.load_transcript_window("talk", start_index=0, limit=100)
        errors = [
            record
            for record in window.records
            if any(getattr(part, "is_error", False) for part in record.message.content)
        ]
        asked: list[tuple[str, ...]] = []
        load = store.load_tool_round_lifecycle_events_for_round

        async def counted(session_id, tool_call_ids, *, tool_round_identity):
            asked.append(tuple(tool_call_ids))
            return await load(session_id, tool_call_ids, tool_round_identity=tool_round_identity)

        monkeypatch.setattr(store, "load_tool_round_lifecycle_events_for_round", counted)
        shown = []
        for record in errors:
            page = [record.message.model_dump()]
            only = window.model_copy(update={"records": [record]})
            await add_outcomes(store, "talk", only, page, app)
            shown.append(page)
        assert asked == [("call_1",), ("call_1",)]
        # A page without an error reads nothing.
        whole = [record for record in window.records if record not in errors]
        page = window.model_copy(update={"records": whole})
        await add_outcomes(store, "talk", page, [each.message.model_dump() for each in whole], app)
        assert len(asked) == 2
        await app.aclose()
        return [page[0]["content"] for page in shown]

    [[banned], [failed]] = asyncio.run(talk())
    assert (banned["tool_name"], banned["outcome"]) == ("ban", "denied")
    assert failed["tool_name"] == "lookup" and "outcome" not in failed
