"""Anthropic's hosted web search, against the response shapes its documentation gives."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from cayu import AgentSpec, CayuApp, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    ModelPrice,
    PriceBook,
    default_price_book,
)
from cayu.evals import ScriptedModelProvider
from cayu.events import EventType
from cayu.messages import CitationPart, HostedToolCallPart, ProviderStatePart, TextPart
from cayu.providers import (
    AnthropicProvider,
    AnthropicWebSearch,
    AnthropicWebSearchLocation,
    HostedTool,
    HostedToolCapabilityError,
    ModelRequest,
    ModelStreamEvent,
    OpenAIWebSearch,
)
from cayu.providers._anthropic_search import settle_search_blocks
from cayu.providers.anthropic import (
    AnthropicProtocolError,
    anthropic_response_events,
    anthropic_stream_events,
    build_anthropic_payload,
)
from cayu.tool_inventory import tool_usage_contribution

MODEL = "claude-opus-5-5"
URL = "https://example.com/shannon"
QUESTION = Message.text("user", "When was Claude Shannon born?")
INTRO = {"type": "text", "text": "I'll search for that."}
CITED = {
    "type": "text",
    "text": "He was born on April 30, 1916.",
    "citations": [
        {
            "type": "web_search_result_location",
            "url": URL,
            "title": "Claude Shannon",
            "encrypted_index": "Eo8BCioIAhgB",
            "cited_text": "Claude Elwood Shannon (April 30, 1916",
        }
    ],
}


def _call(call_id: str = "srvtoolu_1", query: str = "claude shannon birth date") -> dict[str, Any]:
    return {
        "type": "server_tool_use",
        "id": call_id,
        "name": "web_search",
        "input": {"query": query},
    }


def _result(call_id: str = "srvtoolu_1") -> dict[str, Any]:
    return {
        "type": "web_search_tool_result",
        "tool_use_id": call_id,
        "content": [
            {
                "type": "web_search_result",
                "url": URL,
                "title": "Claude Shannon",
                "encrypted_content": "EqgfCioIARgB",
                "page_age": "April 30, 2025",
            }
        ],
    }


def _error(call_id: str = "srvtoolu_1") -> dict[str, Any]:
    return {
        "type": "web_search_tool_result",
        "tool_use_id": call_id,
        "content": {"type": "web_search_tool_result_error", "error_code": "unavailable"},
    }


def _tool_use(call_id: str = "toolu_1") -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": "lookup", "input": {}}


def _response(
    *content: dict[str, Any], stop_reason: str = "end_turn", searches: int | None = None
) -> dict[str, Any]:
    usage: dict[str, Any] = {"input_tokens": 100, "output_tokens": 20}
    if searches is not None:
        usage["server_tool_use"] = {"web_search_requests": searches}
    return {
        "id": "msg_1",
        "model": MODEL,
        "content": list(content),
        "stop_reason": stop_reason,
        "usage": usage,
    }


def _stream(response: dict[str, Any]) -> list[dict[str, Any]]:
    """The response as its documented stream: a result block arrives whole."""

    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {"id": "msg_1", "model": MODEL, "usage": {"input_tokens": 100}},
        }
    ]
    for index, block in enumerate(response["content"]):
        start = dict(block)
        deltas: list[dict[str, Any]] = []
        if block["type"] == "text":
            start = {"type": "text", "text": ""}
            half = len(block["text"]) // 2
            deltas = [
                {"type": "text_delta", "text": block["text"][:half]},
                *(
                    {"type": "citations_delta", "citation": citation}
                    for citation in block.get("citations", [])
                ),
                {"type": "text_delta", "text": block["text"][half:]},
            ]
        elif block["type"] in {"server_tool_use", "tool_use"}:
            start.pop("input")
            text = json.dumps(block["input"])
            deltas = [
                {"type": "input_json_delta", "partial_json": text[:5]},
                {"type": "input_json_delta", "partial_json": text[5:]},
            ]
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.extend(
            {"type": "content_block_delta", "index": index, "delta": delta} for delta in deltas
        )
        events.append({"type": "content_block_stop", "index": index})
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": response["stop_reason"]},
            "usage": response["usage"],
        }
    )
    events.append({"type": "message_stop"})
    return events


class FakeAnthropic:
    """Answers each request with the next response and keeps what was sent."""

    def __init__(self, *responses: dict[str, Any] | list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.sent: list[dict[str, Any]] = []

    async def count_message_tokens(self, **_: object) -> Mapping[str, Any]:
        return {"input_tokens": 100}

    async def create_message(self, **_: object) -> Mapping[str, Any]:
        raise AssertionError("The stream is used when there is one.")

    async def stream_message_events(self, *, payload: Mapping[str, Any], **_: object):
        sent = json.loads(json.dumps(payload))
        for message in sent["messages"]:
            for block in message["content"]:
                block.pop("cache_control", None)
        self.sent.append(sent)
        response = self.responses.pop(0)
        for event in response if isinstance(response, list) else _stream(response):
            yield event


class Lookup(Tool):
    spec = ToolSpec(
        name="lookup", description="Look.", input_schema={"type": "object", "properties": {}}
    )

    async def run(self, ctx, args) -> ToolResult:
        return ToolResult(content="found")


def _app(
    transport: FakeAnthropic,
    *,
    tools: tuple[Tool, ...] = (),
    max_uses: int | None = None,
    **options: Any,
) -> CayuApp:
    app = CayuApp(enable_logging=False, **options)
    app.register_provider(AnthropicProvider(api_key="unused", transport=transport), default=True)
    app.register_agent(
        AgentSpec(name="researcher", model=MODEL),
        tools=tools,
        hosted_tools=[AnthropicWebSearch(max_uses=max_uses)],
    )
    return app


def _run(app: CayuApp, session_id: str = "s") -> list[Any]:
    async def collect() -> list[Any]:
        request = RunRequest(agent_name="researcher", session_id=session_id, messages=[QUESTION])
        return [event async for event in app.run(request)]

    return asyncio.run(collect())


def _searches(events: list[Any]) -> list[tuple[str, object]]:
    return [
        (event.payload["status"], event.payload.get("billed_searches"))
        for event in events
        if event.type == EventType.MODEL_HOSTED_TOOL_CALL
    ]


def _assistant(app: CayuApp) -> list[Message]:
    transcript = asyncio.run(app.session_store.load_transcript("s"))
    return [message for message in transcript if message.role == "assistant"]


def _payload(*messages: Message, searching: bool = True) -> dict[str, Any]:
    return build_anthropic_payload(
        ModelRequest(
            model=MODEL,
            messages=list(messages),
            hosted_tools=(AnthropicWebSearch(),) if searching else (),
        )
    )


def _answered(*content: dict[str, Any], stop_reason: str = "end_turn") -> Message:
    """The assistant message a run stores for a response."""

    app = _app(FakeAnthropic(_response(*content, stop_reason=stop_reason)))
    _run(app)
    return _assistant(app)[-1]


def test_the_tool_is_sent_with_its_settings() -> None:
    tool = AnthropicWebSearch(
        max_uses=5,
        allowed_domains=("Example.com", "example.com/blog/*"),
        user_location=AnthropicWebSearchLocation(city="San Francisco", country="US"),
    )
    payload = build_anthropic_payload(
        ModelRequest(model=MODEL, messages=[QUESTION], hosted_tools=(tool,))
    )
    assert payload["tools"] == [
        {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 5,
            "allowed_domains": ["example.com", "example.com/blog/*"],
            "user_location": {"type": "approximate", "city": "San Francisco", "country": "US"},
        }
    ]
    assert _payload(QUESTION)["tools"] == [{"type": "web_search_20250305", "name": "web_search"}]


@pytest.mark.parametrize(
    "settings",
    [
        {"max_uses": 0},
        {"max_uses": True},
        {"allowed_domains": ("a.com",), "blocked_domains": ("b.com",)},
        {"allowed_domains": ("https://example.com",)},
        {"allowed_domains": ("*.example.com",)},
        {"allowed_domains": ("\u0430mazon.com",)},
        {"blocked_domains": ("a.com", "A.com")},
        {"blocked_domains": "a.com"},
        {"user_location": {}},
        {"user_location": {"country": "usa"}},
    ],
)
def test_settings_anthropic_refuses_are_refused_at_registration(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AnthropicWebSearch.model_validate(settings)


def test_the_provider_takes_only_its_own_search_and_no_tool_of_the_same_name() -> None:
    provider = AnthropicProvider(api_key="unused")
    provider.preflight_hosted_tools(model=MODEL, hosted_tools=(AnthropicWebSearch(),), options={})
    with pytest.raises(HostedToolCapabilityError):
        provider.preflight_hosted_tools(model=MODEL, hosted_tools=(OpenAIWebSearch(),), options={})
    with pytest.raises(HostedToolCapabilityError, match="web_search"):
        build_anthropic_payload(
            ModelRequest(
                model=MODEL,
                messages=[QUESTION],
                tools=[{"name": "web_search", "description": "", "input_schema": {}}],
                hosted_tools=(AnthropicWebSearch(),),
            )
        )


def test_a_search_is_recorded_cited_counted_and_sent_back_unchanged() -> None:
    content = (INTRO, _call(), _result(), CITED)
    transport = FakeAnthropic(_response(*content, searches=1), _response(INTRO))
    app = _app(transport)
    events = _run(app)
    assert _searches(events) == [
        ("in_progress", None),
        ("completed", 1),
    ]
    message = _assistant(app)[0]
    [search] = [part for part in message.content if type(part) is HostedToolCallPart]
    assert search.action is not None
    assert search.action.query == "claude shannon birth date"
    assert [source.url for source in search.action.sources] == [URL]
    [citation] = [part for part in message.content if type(part) is CitationPart]
    text = "".join(part.text for part in message.content if type(part) is TextPart)
    assert text[citation.start_index : citation.end_index] == CITED["text"]
    usage = asyncio.run(app.get_session_usage("s")).usage.hosted_tools
    assert usage.web_search_calls == 1
    asyncio.run(_resume(app))
    assert transport.sent[1]["messages"][1] == {"role": "assistant", "content": list(content)}


async def _resume(app: CayuApp) -> None:
    from cayu import ResumeRequest

    async for _ in app.resume(ResumeRequest(session_id="s", messages=[QUESTION])):
        pass


def test_a_failed_search_is_a_failed_call_that_costs_nothing() -> None:
    app = _app(FakeAnthropic(_response(_call(), _error(), INTRO, searches=0)))
    assert _searches(_run(app))[-1] == ("failed", 0)
    assert asyncio.run(app.get_session_usage("s")).usage.hosted_tools.web_search_calls == 0
    cost = asyncio.run(app.get_session_cost("s", default_price_book()))
    assert cost.line_items[0].web_search_calls == 0


def test_a_paused_turn_goes_on_in_another_step() -> None:
    paused = (INTRO, _call("a"), _result("a"), _call("b"))
    transport = FakeAnthropic(
        _response(*paused, stop_reason="pause_turn", searches=1),
        _response(_result("b"), CITED, searches=1),
    )
    app = _app(transport)
    events = _run(app)
    assert events[-1].type == EventType.SESSION_COMPLETED
    assert transport.sent[1]["messages"][1:] == [{"role": "assistant", "content": list(paused)}]
    assert transport.sent[1]["tools"] == transport.sent[0]["tools"]
    # The waiting search is counted once, when its result arrives.
    assert _searches(events) == [
        ("in_progress", None),
        ("completed", 1),
        ("in_progress", None),
        ("completed", 1),
    ]
    assert asyncio.run(app.get_session_usage("s")).usage.hosted_tools.web_search_calls == 2


def test_a_search_beside_an_application_tool_runs_after_its_result() -> None:
    first = (INTRO, _call(), _tool_use())
    second = (_result(), CITED)
    transport = FakeAnthropic(
        _response(*first, stop_reason="tool_use"),
        _response(*second, searches=1),
        _response(INTRO),
    )
    app = _app(transport, tools=(Lookup(),))
    events = _run(app)
    assert events[-1].type == EventType.SESSION_COMPLETED
    _question, assistant, results = transport.sent[1]["messages"]
    assert assistant == {"role": "assistant", "content": list(first)}
    assert [block["type"] for block in results["content"]] == ["tool_result"]
    assert _searches(events)[-1] == ("completed", 1)
    asyncio.run(_resume(app))
    assert [message["content"] for message in transport.sent[2]["messages"][1:4:2]] == [
        list(first),
        list(second),
    ]


def test_text_between_cited_passages_is_sent_back_as_it_came() -> None:
    blocks = [CITED, {"type": "text", "text": "\n\n"}, CITED, {"type": "text", "text": " "}]
    message = _answered(_call(), _result(), *blocks)
    assert _payload(QUESTION, message, QUESTION)["messages"][1]["content"] == [
        _call(),
        _result(),
        *blocks,
    ]
    # A change of whitespace alone is a change too, so the blocks no longer apply.
    changed = Message(
        role=message.role,
        content=tuple(
            TextPart(text=part.text.replace("\n\n", " ")) if type(part) is TextPart else part
            for part in message.content
        ),
    )
    sent = _payload(QUESTION, changed, QUESTION)["messages"][1]["content"]
    assert "\n\n" not in str(sent) and {block["type"] for block in sent} == {"text"}


def test_a_response_that_cites_an_earlier_search_keeps_its_citations() -> None:
    searched = (INTRO, _call(), _result())
    transport = FakeAnthropic(
        _response(*searched, stop_reason="pause_turn", searches=1),
        _response(CITED),
        _response(INTRO),
    )
    app = _app(transport)
    assert _run(app)[-1].type == EventType.SESSION_COMPLETED
    asyncio.run(_resume(app))
    assert [message["content"] for message in transport.sent[2]["messages"][1:3]] == [
        list(searched),
        [CITED],
    ]


def test_a_waiting_search_keeps_its_query_in_the_response_that_answers_it() -> None:
    transport = FakeAnthropic(
        _response(INTRO, _call(), stop_reason="pause_turn"), _response(_result(), CITED, searches=1)
    )
    app = _app(transport)
    _run(app)
    [search] = [part for part in _assistant(app)[-1].content if type(part) is HostedToolCallPart]
    assert search.action is not None and search.action.query == "claude shannon birth date"


@pytest.mark.parametrize("started", [True, False])
def test_a_lost_continuation_leaves_its_waiting_search_unknown_once_begun(started: bool) -> None:
    async def collect() -> list[Any]:
        async def raw():
            for event in _stream(_response(INTRO))[: 2 if started else 0]:
                yield event

        seen = []
        with pytest.raises(AnthropicProtocolError):
            async for event in anthropic_stream_events(raw(), waiting={"srvtoolu_1": "q"}):
                seen.append(event)
        return [event.payload["status"] for event in seen if "status" in event.payload]

    # Before the response begins, the request may not have run anything.
    assert asyncio.run(collect()) == (["outcome_unknown"] if started else [])


@pytest.mark.parametrize("stream", [False, True])
def test_a_continuation_that_stops_before_its_waiting_search_leaves_it_unknown(
    stream: bool,
) -> None:
    response = _response(INTRO, stop_reason="max_tokens")
    if stream:

        async def collect() -> list[Any]:
            async def raw():
                for event in _stream(response):
                    yield event

            return [
                event async for event in anthropic_stream_events(raw(), waiting={"srvtoolu_1": "q"})
            ]

        events = asyncio.run(collect())
    else:
        events = list(anthropic_response_events(response, waiting={"srvtoolu_1": "q"}))
    assert [event.payload["status"] for event in events if "status" in event.payload] == [
        "outcome_unknown"
    ]
    [completed] = [event for event in events if event.type == "completed"]
    assert completed.payload["hosted_tool_usage"] == {
        "web_search_calls": 0,
        "web_search_outcome_unknown": 1,
    }
    assert "provider_state" not in completed.payload


def test_a_continuation_that_stops_before_its_waiting_search_ends_it_in_the_session() -> None:
    app = _app(
        FakeAnthropic(
            _response(INTRO, _call(), stop_reason="pause_turn"),
            _response(INTRO, stop_reason="max_tokens"),
        )
    )
    assert _searches(_run(app)) == [("in_progress", None), ("outcome_unknown", None)]


def test_a_waiting_search_is_dropped_once_the_turn_is_over() -> None:
    app = _app(FakeAnthropic(_response(INTRO, _call(), stop_reason="max_tokens")))
    events = _run(app)
    assert _searches(events)[-1] == ("outcome_unknown", None)
    [message] = _assistant(app)
    assert _payload(QUESTION, message, QUESTION)["messages"][1]["content"] == [INTRO]
    assert _payload(QUESTION, message)["messages"][1]["content"] == [INTRO, _call()]


def _recorded_citation(*results: str) -> dict[str, Any]:
    [citation] = CITED["citations"]
    return {**CITED, "citations": [{**citation, "cayu_cited_results": list(results)}]}


def test_a_citation_is_recorded_with_every_result_its_page_may_come_from() -> None:
    events = anthropic_response_events(
        _response(_call("srvtoolu_2"), _result("srvtoolu_2"), CITED),
        results={URL: ("srvtoolu_1",), "https://other.example": ("srvtoolu_3",)},
    )
    [completed] = [event for event in events if event.type == "completed"]
    layout = completed.payload["provider_state"][0]["state"]["content"]
    assert layout[-1] == _recorded_citation("srvtoolu_1", "srvtoolu_2")


def test_a_citation_goes_back_only_with_every_result_it_may_cite() -> None:
    def user(text: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def assistant(*content: dict[str, Any]) -> dict[str, Any]:
        return {"role": "assistant", "content": list(content)}

    def settled(*messages: dict[str, Any]) -> list[dict[str, Any]]:
        return settle_search_blocks(list(messages), late_note_indexes=set())[0]

    uncited = {"type": "text", "text": CITED["text"]}
    # The paused response that searched was trimmed away whole.
    assert settled(user("q1"), assistant(_recorded_citation("srvtoolu_1")), user("q2")) == [
        user("q1"),
        assistant(uncited),
        user("q2"),
    ]
    # Its call was trimmed, and a later search found the same page: still ambiguous.
    two = (_call("srvtoolu_2"), _result("srvtoolu_2"))
    cited = _recorded_citation("srvtoolu_1", "srvtoolu_2")
    assert settled(user("q"), assistant(_result(), *two, cited)) == [
        user("q"),
        assistant(*two, uncited),
    ]
    # With every result it may cite sent, it goes back as it came.
    assert settled(user("q"), assistant(_call(), _result(), *two, cited)) == [
        user("q"),
        assistant(_call(), _result(), *two, CITED),
    ]
    # A result left without its call elsewhere doesn't touch an intact turn's citations.
    assert settled(
        user("q1"),
        assistant(_result("srvtoolu_gone"), uncited),
        user("q2"),
        assistant(_call(), _result(), _recorded_citation("srvtoolu_1")),
        user("q3"),
    )[1:4] == [assistant(uncited), user("q2"), assistant(_call(), _result(), CITED)]
    # Other kinds of citation are left alone.
    document = {**CITED, "citations": [{"type": "char_location", "cited_text": "x"}]}
    assert settled(user("q"), assistant(document)) == [user("q"), assistant(document)]


def test_a_result_whose_call_was_trimmed_away_is_not_sent() -> None:
    message = _answered(_result(), CITED)
    content = _payload(QUESTION, message, QUESTION)["messages"][1]["content"]
    assert content == [{"type": "text", "text": CITED["text"]}]


def test_search_blocks_are_sent_only_while_they_match_the_message_and_the_tool() -> None:
    message = _answered(INTRO, _call(), _result(), CITED)
    assert _payload(QUESTION, message, QUESTION)["messages"][1]["content"][1] == _call()
    without_tool = _payload(QUESTION, message, QUESTION, searching=False)
    assert {block["type"] for block in without_tool["messages"][1]["content"]} == {"text"}
    redacted = Message(
        role=message.role,
        content=tuple(
            TextPart(text=part.text.replace("1916", "[redacted]"))
            if type(part) is TextPart
            else part
            for part in message.content
        ),
    )
    sent = _payload(QUESTION, redacted, QUESTION)["messages"][1]["content"]
    assert "1916" not in str(sent) and {block["type"] for block in sent} == {"text"}
    state = next(part for part in message.content if type(part) is ProviderStatePart)
    other = ProviderStatePart(
        provider="anthropic", state={**state.state, "protocol_version": "other"}
    )
    foreign = Message(
        role=message.role,
        content=tuple(other if part is state else part for part in message.content),
    )
    sent = _payload(QUESTION, foreign, QUESTION)["messages"][1]["content"]
    assert {block["type"] for block in sent} == {"text"}


def test_a_stream_lost_during_a_search_leaves_its_outcome_unknown() -> None:
    events = _stream(_response(INTRO, _call()))[:-3]

    async def collect() -> list[Any]:
        async def raw():
            for event in events:
                yield event

        seen = []
        with pytest.raises(AnthropicProtocolError):
            async for event in anthropic_stream_events(raw()):
                seen.append(event)
        return seen

    last = asyncio.run(collect())[-1]
    assert last.payload["status"] == "outcome_unknown"


def test_a_buffered_response_reads_like_a_streamed_one() -> None:
    response = _response(INTRO, _call(), _result(), _call("b"), _error("b"), CITED, searches=1)

    async def streamed() -> list[Any]:
        async def raw():
            for event in _stream(response):
                yield event

        return [event async for event in anthropic_stream_events(raw())]

    def shape(events: list[Any]) -> list[tuple[str, Any]]:
        return [(event.type, event.payload) for event in events if event.type != "text_delta"]

    def normalized(events: list[Any]) -> list[tuple[str, Any]]:
        *rest, (kind, completed) = shape(events)
        return [*rest, (kind, {**completed, "stop_sequence": None, "completion": None})]

    assert normalized(asyncio.run(streamed())) == normalized(anthropic_response_events(response))


@pytest.mark.parametrize(
    "content",
    [
        (_call(), _call()),
        (_result(), _result()),
        ({**_call(), "name": "web_fetch"},),
        ({**_result(), "content": "text"},),
        ({**_result(), "content": {"type": "other"}},),
        ({**_result(), "tool_use_id": ""},),
    ],
)
def test_malformed_search_blocks_are_protocol_errors(content: tuple[dict[str, Any], ...]) -> None:
    with pytest.raises(AnthropicProtocolError):
        anthropic_response_events(_response(*content))


def test_a_source_that_cannot_be_shown_does_not_fail_the_response() -> None:
    result = _result()
    result["content"] = [
        {"type": "web_search_result", "url": "not a url", "title": "x", "encrypted_content": "e"},
        {"type": "web_search_result", "url": URL, "title": "t" * 5000, "encrypted_content": "e"},
    ]
    cited = {**CITED, "citations": [{**CITED["citations"][0], "url": "not a url"}]}
    message = _answered(_call(query="q" * 5000), result, cited)
    [search] = [part for part in message.content if type(part) is HostedToolCallPart]
    assert search.action is not None and search.action.query is None
    assert [(source.url, source.title) for source in search.action.sources] == [(URL, None)]
    assert not [part for part in message.content if type(part) is CitationPart]
    sent = _payload(QUESTION, message, QUESTION)["messages"][1]["content"]
    assert sent == [_call(query="q" * 5000), result, cited]


def test_a_strict_budget_refuses_the_search_before_any_request() -> None:
    transport = FakeAnthropic()
    app = _app(
        transport,
        budget_policy=BudgetPolicy(
            limits=[
                BudgetLimit(
                    scope="app",
                    max_estimated_cost="5",
                    window="all_time",
                    pricing=default_price_book(),
                )
            ]
        ),
    )
    with pytest.raises(HostedToolCapabilityError, match="Strict cost budgets"):
        _run(app)
    assert transport.sent == []


def _priced(maximum: str, *, search: str | None = "10", held: int | None = 0) -> BudgetPolicy:
    """Tokens cost nothing, so every amount is searches: a cent each."""

    price = ModelPrice.fixed(
        provider_name="anthropic",
        model=MODEL,
        input_per_million=0,
        output_per_million=0,
        web_search_per_thousand=search,
    )
    reservation = (
        None
        if held is None
        else BudgetReservation(
            max_input_tokens=1000, max_output_tokens=100, max_web_search_calls=held
        )
    )
    limit = BudgetLimit.usd(
        maximum, scope="app", pricing=PriceBook(prices=(price,)), reservation=reservation
    )
    return BudgetPolicy(limits=[limit])


@pytest.mark.parametrize(("configured", "held"), [(0, "0.03"), (2, "0.03"), (5, "0.05")])
def test_a_budget_holds_the_searches_a_capped_tool_can_bill(configured: int, held: str) -> None:
    transport = FakeAnthropic(_response(_call(), _result(), CITED, searches=1))
    events = _run(_app(transport, max_uses=3, budget_policy=_priced("0.05", held=configured)))

    assert events[-1].type == EventType.SESSION_COMPLETED
    assert [tool["max_uses"] for tool in transport.sent[0]["tools"]] == [3]
    [reserved] = [event for event in events if event.type == EventType.BUDGET_RESERVED]
    assert Decimal(reserved.payload["requested"]) == Decimal(held)
    [settled] = [event for event in events if event.type == EventType.BUDGET_RECONCILED]
    assert Decimal(settled.payload["actual_amount"]) == Decimal("0.01")


def test_a_budget_without_room_for_the_capped_searches_sends_nothing() -> None:
    transport = FakeAnthropic()
    events = _run(_app(transport, max_uses=3, budget_policy=_priced("0.02")))
    assert transport.sent == []
    assert EventType.BUDGET_RESERVATION_FAILED in [event.type for event in events]


def test_a_budget_that_reserves_nothing_counts_a_capped_search() -> None:
    answer = _response(_call(), _result(), CITED, searches=1)
    app = _app(FakeAnthropic(answer, answer), max_uses=3, budget_policy=_priced("0.015", held=None))
    assert _run(app)[-1].type == EventType.SESSION_COMPLETED
    assert _run(app, "next")[-1].type != EventType.SESSION_COMPLETED


@pytest.mark.parametrize("held", [None, 0])
def test_a_capped_search_without_a_price_is_refused_before_any_request(held) -> None:
    transport = FakeAnthropic()
    events = _run(_app(transport, max_uses=3, budget_policy=_priced("5", search=None, held=held)))
    assert transport.sent == []
    assert events[-1].type == EventType.SESSION_FAILED
    assert "hosted web searches" in events[-1].payload["error"]


def test_a_call_its_adapter_does_not_name_counts_under_the_agents_tool() -> None:
    class ExampleSearch(HostedTool):
        type: Literal["example_search"] = "example_search"

    class ExampleProvider(ScriptedModelProvider):
        def preflight_hosted_tools(self, *, model, hosted_tools, options) -> None:
            assert all(type(tool) is ExampleSearch for tool in hosted_tools)

    unnamed = {"tool_type": "web_search", "call_id": "c", "status": "completed"}
    batch = [
        ModelStreamEvent.hosted_tool_call(unnamed),
        ModelStreamEvent.text_delta("ok"),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]
    app = CayuApp(enable_logging=False)
    app.register_provider(ExampleProvider([batch], name="example"), default=True)
    app.register_agent(AgentSpec(name="researcher", model="m"), hosted_tools=[ExampleSearch()])
    [call] = [event for event in _run(app) if event.type == EventType.MODEL_HOSTED_TOOL_CALL]
    assert call.payload["hosted_tool"] == "example_search"
    contribution = tool_usage_contribution(call)
    assert contribution is not None and contribution.name == "example_search"
