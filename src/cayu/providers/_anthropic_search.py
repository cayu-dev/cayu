"""Anthropic's hosted web search on the Messages protocol.

Anthropic runs the search inside its own turn and returns the call
(``server_tool_use``), its result (``web_search_tool_result``) and cited text as
content blocks. Later requests must send those blocks back unchanged, so the
response's layout is kept as provider state on the assistant message. Thinking and
tool calls are only referenced there: the transcript's own parts stay their one copy.

A call and its result can arrive in different responses. Anthropic holds a search
that was asked for beside one of the application's tools until those results are
sent, and may pause a long turn before a search has run. Such a call isn't finished,
so it is reported as in progress until a later response brings its result.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from cayu._validation import copy_json_value
from cayu.messages import (
    CitationPart,
    HostedToolCallPart,
    Message,
    ProviderStatePart,
    StructuredOutputPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    WebSearchAction,
    WebSearchSource,
)
from cayu.providers._reasoning_state import (
    ReasoningStateProvenance,
    reasoning_state,
    reasoning_state_matches,
)
from cayu.providers.base import ModelStreamEvent
from cayu.providers.hosted import AnthropicWebSearch, HostedTool, HostedToolCapabilityError

WEB_SEARCH_TOOL_NAME = "web_search"
_WEB_SEARCH_TOOL_VERSION = "web_search_20250305"
_HOSTED_TOOL_TYPE = AnthropicWebSearch.model_fields["type"].default
_STATE_TYPE = "assistant_content"
# Kept on each recorded web citation: every result its page could have come from, when
# the response was received. A citation goes back only with all of them; never sent.
_CITED_RESULTS = "cayu_cited_results"
# The turn goes on in the next request, which is when a waiting search runs.
_OPEN_STOP_REASONS = frozenset({"pause_turn", "tool_use"})
_MAX_SOURCES = next(
    item.max_length
    for item in WebSearchAction.model_fields["sources"].metadata
    if hasattr(item, "max_length")
)


def anthropic_hosted_tool(tool: HostedTool) -> dict[str, Any]:
    """The tool definition one registered search sends."""

    if type(tool) is not AnthropicWebSearch:
        raise HostedToolCapabilityError("Anthropic runs only the AnthropicWebSearch hosted tool.")
    projected: dict[str, Any] = {"type": _WEB_SEARCH_TOOL_VERSION, "name": WEB_SEARCH_TOOL_NAME}
    if tool.max_uses is not None:
        projected["max_uses"] = tool.max_uses
    if tool.allowed_domains:
        projected["allowed_domains"] = list(tool.allowed_domains)
    if tool.blocked_domains:
        projected["blocked_domains"] = list(tool.blocked_domains)
    if tool.user_location is not None:
        projected["user_location"] = {
            "type": "approximate",
            **tool.user_location.model_dump(mode="json", exclude_none=True),
        }
    return projected


class AnthropicContentRecorder:
    """Follow one response's content: its searches, its citations and its layout."""

    def __init__(
        self,
        *,
        label: str,
        protocol_error: type[Exception],
        provenance: ReasoningStateProvenance,
        waiting: Mapping[str, str | None] | None = None,
        results: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        """``waiting`` holds the queries of the searches the request left to run, and
        ``results`` the ids of the results the request sent, by page URL."""

        self._label = label
        self._protocol_error = protocol_error
        self._provenance = provenance
        self._layout: list[dict[str, Any]] = []
        # Whether the layout holds anything the message's own parts can't rebuild.
        self._needed = False
        self._text_length = 0
        self._waiting = dict(waiting or {})
        self._queries: dict[str, str | None] = {}
        self._open: list[str] = []
        self._answered: set[str] = set()
        self._billed = 0
        self._results = {url: list(ids) for url, ids in (results or {}).items()}

    def started(self) -> None:
        """The response has begun, and with it the searches the request left waiting."""

        self._queries.update(self._waiting)
        self._open.extend(self._waiting)
        self._waiting.clear()

    def text(self, text: str, citations: object) -> list[ModelStreamEvent]:
        """Record one whole text block and return its citations."""

        start = self._text_length
        self._text_length += len(text)
        cited = cast("list[dict[str, Any]]", citations) if isinstance(citations, list) else []
        if any(not isinstance(item, Mapping) for item in cited):
            raise self._protocol_error(f"{self._label} text citations must be objects.")
        if not text:
            return []
        block: dict[str, Any] = {"type": "text", "text": text}
        if cited:
            # It can cite a search from an earlier response of the same turn.
            self._needed = True
            block["citations"] = [self._cited(citation) for citation in cited]
        self._layout.append(block)
        events = []
        for citation in cited:
            source = _source(citation)
            if citation.get("type") == "web_search_result_location" and source is not None:
                events.append(
                    ModelStreamEvent.citation(
                        {
                            "citation_type": "url_citation",
                            "url": source.url,
                            "title": source.title,
                            "start_index": start,
                            "end_index": self._text_length,
                        }
                    )
                )
        return events

    def _cited(self, citation: dict[str, Any]) -> dict[str, Any]:
        recorded = copy_json_value(citation, "citation")
        if citation.get("type") == "web_search_result_location":
            url = citation.get("url")
            recorded[_CITED_RESULTS] = list(self._results.get(url, ())) if type(url) is str else []
        return recorded

    def thinking(self) -> None:
        self._layout.append({"type": "thinking_reference"})

    def tool_use(self, tool_call_id: str) -> None:
        self._layout.append({"type": "tool_use_reference", "id": tool_call_id})

    def search_started(self, block: Mapping[str, Any]) -> ModelStreamEvent:
        call_id = self._identity(block, "id")
        if block.get("name") != WEB_SEARCH_TOOL_NAME:
            raise self._protocol_error(
                f"{self._label} ran a server tool other than web search, which was not requested."
            )
        if call_id in self._queries:
            raise self._protocol_error(f"{self._label} repeated a server_tool_use id.")
        self._needed = True
        self._queries[call_id] = None
        self._open.append(call_id)
        return _search_event(call_id, "in_progress")

    def search_called(self, block: Mapping[str, Any], tool_input: dict[str, Any]) -> None:
        self._queries[cast("str", block["id"])] = _query(tool_input)
        self._layout.append(
            {**copy_json_value(dict(block), "server_tool_use"), "input": tool_input}
        )

    def search_finished(self, block: Mapping[str, Any]) -> ModelStreamEvent:
        call_id = self._identity(block, "tool_use_id")
        if call_id in self._answered:
            raise self._protocol_error(f"{self._label} repeated a web search result.")
        self._needed = True
        self._answered.add(call_id)
        if call_id in self._open:
            self._open.remove(call_id)
        self._layout.append(copy_json_value(dict(block), "web_search_tool_result"))
        content = block.get("content")
        for url in _result_pages(block):
            self._results.setdefault(url, []).append(call_id)
        # An error is an object and isn't billed; results are a list, possibly empty.
        if isinstance(content, Mapping):
            if content.get("type") != "web_search_tool_result_error":
                raise self._protocol_error(f"{self._label} web search result is malformed.")
            return _search_event(call_id, "failed", billed=0, query=self._queries.get(call_id))
        if not isinstance(content, list):
            raise self._protocol_error(f"{self._label} web search result is malformed.")
        self._billed += 1
        sources = [source for item in content if (source := _source(item)) is not None]
        return _search_event(
            call_id,
            "completed",
            billed=1,
            query=self._queries.get(call_id),
            sources=sources[:_MAX_SOURCES],
        )

    def lost(self) -> list[ModelStreamEvent]:
        """Searches whose outcome can't be known once the response is over."""

        events = [_search_event(call_id, "outcome_unknown") for call_id in self._open]
        self._open.clear()
        return events

    def finish(
        self, *, stop_reason: str | None, usage: Mapping[str, Any] | None
    ) -> tuple[list[ModelStreamEvent], dict[str, Any]]:
        """Return the closing events and what the completion says about the searches."""

        completion: dict[str, Any] = {}
        if stop_reason == "pause_turn":
            # The runtime takes another step, with this message as the last one.
            completion["end_turn"] = False
        # A search the request left waiting still needs an outcome when no block names it.
        if not self._needed and not self._open:
            return [], completion
        events = [] if stop_reason in _OPEN_STOP_REASONS else self.lost()
        server_tools = None if usage is None else usage.get("server_tool_use")
        requests = (
            server_tools.get("web_search_requests") if isinstance(server_tools, Mapping) else None
        )
        calls = requests if type(requests) is int and requests >= 0 else self._billed
        if calls or events:
            completion["hosted_tool_usage"] = {
                "web_search_calls": calls,
                "web_search_outcome_unknown": len(events),
            }
        if self._needed:
            completion["provider_state"] = [
                {
                    "provider": self._provenance.provider,
                    "state": {
                        **reasoning_state(_STATE_TYPE, provenance=self._provenance),
                        "content": self._layout,
                    },
                }
            ]
        return events, completion

    def _identity(self, block: Mapping[str, Any], key: str) -> str:
        value = block.get(key)
        if not isinstance(value, str) or not value.strip():
            raise self._protocol_error(f"{self._label} web search block requires nonblank {key}.")
        return value


def _search_event(
    call_id: str,
    status: str,
    *,
    billed: int | None = None,
    query: str | None = None,
    sources: list[WebSearchSource] | None = None,
) -> ModelStreamEvent:
    payload: dict[str, Any] = {
        "tool_type": "web_search",
        "hosted_tool": _HOSTED_TOOL_TYPE,
        "call_id": call_id,
        "status": status,
    }
    if billed is not None:
        found = [source.model_dump(mode="json") for source in sources or []]
        payload["billed_searches"] = billed
        payload["action"] = {"type": "search", "query": query, "sources": found}
        payload["source_count"] = len(found)
    return ModelStreamEvent.hosted_tool_call(payload)


def _query(tool_input: Mapping[str, Any]) -> str | None:
    """The query, if the neutral evidence can hold it; the layout keeps it either way."""

    query = tool_input.get("query")
    try:
        return WebSearchAction.model_validate({"type": "search", "query": query}).query
    except ValueError:
        return None


def _source(item: object) -> WebSearchSource | None:
    """A result or citation as a neutral source, or None for one that can't be shown."""

    if not isinstance(item, Mapping):
        return None
    item = cast("Mapping[str, Any]", item)
    for title in (item.get("title") or None, None):
        try:
            return WebSearchSource.model_validate({"url": item.get("url"), "title": title})
        except ValueError:
            continue
    return None


def replayed_search_content(
    message: Message,
    *,
    provenance: ReasoningStateProvenance,
    thinking_block: Callable[[ThinkingPart], dict[str, Any] | None],
    tool_use_block: Callable[[ToolCallPart], dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """The recorded blocks of an assistant message, or None to build it from its parts.

    The layout is used only while it still says what the message says. A message whose
    text, thinking or tool calls were changed since, by a redaction or a context
    policy, is built from its parts, and its searches are left out.
    """

    layout = None
    text: list[str] = []
    thinking: list[ThinkingPart] = []
    tool_calls: dict[str, ToolCallPart] = {}
    for part in message.content:
        if type(part) is ProviderStatePart:
            if (
                part.provider == provenance.provider
                and part.state.get("type") == _STATE_TYPE
                and reasoning_state_matches(part.state, provenance=provenance)
            ):
                layout = part.state.get("content")
        elif type(part) is TextPart:
            text.append(part.text)
        elif type(part) is ThinkingPart:
            thinking.append(part)
        elif type(part) is ToolCallPart:
            tool_calls[part.tool_call_id] = part
        elif type(part) not in {HostedToolCallPart, CitationPart, StructuredOutputPart}:
            return None
    if not isinstance(layout, list):
        return None
    blocks = cast("list[dict[str, Any]]", layout)
    kinds = [block.get("type") for block in blocks]
    if (
        not _same_text([block["text"] for block in blocks if block.get("type") == "text"], text)
        or kinds.count("thinking_reference") != len(thinking)
        or [block["id"] for block in blocks if block.get("type") == "tool_use_reference"]
        != list(tool_calls)
    ):
        return None
    remaining_thinking = iter(thinking)
    content: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] == "thinking_reference":
            rendered = thinking_block(next(remaining_thinking))
            if rendered is not None:
                content.append(rendered)
        elif block["type"] == "tool_use_reference":
            content.append(tool_use_block(tool_calls[block["id"]]))
        else:
            content.append(copy_json_value(block, "assistant content"))
    return content


def _sendable(citation: object, answered: set[str]) -> object | None:
    """A recorded citation as it is sent, or None when a result it may cite isn't sent.

    A web citation names a page but not the result, so it goes back only with every
    result its page could have come from when it was received.
    """

    if not isinstance(citation, Mapping) or _CITED_RESULTS not in citation:
        return citation
    citation = cast("Mapping[str, Any]", citation)
    results = citation[_CITED_RESULTS]
    if not isinstance(results, list) or not results or not set(results) <= answered:
        return None
    return {key: value for key, value in citation.items() if key != _CITED_RESULTS}


def _same_text(recorded: list[str], stored: list[str]) -> bool:
    """Whether the stored text is the recorded blocks, unchanged.

    The transcript joins neighbouring blocks, and leaves out a part that is only
    whitespace. So such a block may be missing, and nothing else may differ.
    """

    text = "".join(stored)
    ends = {0}
    for block in recorded:
        reached = {end + len(block) for end in ends if text.startswith(block, end)}
        ends = reached | ends if block.isspace() else reached
    return len(text) in ends


def waiting_searches(payload: Mapping[str, Any]) -> dict[str, str | None]:
    """The queries of the searches a request sends without a result, by call id.

    Anthropic runs them at the start of the response (see ``settle_search_blocks``).
    """

    blocks = [
        block
        for message in payload["messages"]
        for block in message["content"]
        if isinstance(block, Mapping)
    ]
    answered = {
        block["tool_use_id"] for block in blocks if block.get("type") == "web_search_tool_result"
    }
    return {
        block["id"]: _query(block["input"])
        for block in blocks
        if block.get("type") == "server_tool_use" and block["id"] not in answered
    }


def _result_pages(block: Mapping[str, Any]) -> list[str]:
    content = block.get("content")
    if not isinstance(content, list):
        return []
    return [
        item["url"]
        for item in content
        if isinstance(item, Mapping) and isinstance(item.get("url"), str)
    ]


def search_results_by_page(payload: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """The ids of the search results a request sends, by the page URLs each one holds.

    A response can cite any of them, so its citations are recorded against them.
    """

    pages: dict[str, list[str]] = {}
    for message in payload["messages"]:
        for block in message["content"]:
            if isinstance(block, Mapping) and block.get("type") == "web_search_tool_result":
                for url in _result_pages(block):
                    pages.setdefault(url, []).append(block["tool_use_id"])
    return {url: tuple(ids) for url, ids in pages.items()}


def settle_search_blocks(
    messages: list[dict[str, Any]], *, late_note_indexes: set[int]
) -> tuple[list[dict[str, Any]], set[int]]:
    """Drop the search blocks this request can't send.

    Anthropic refuses a result without its call, which history trimming can leave, and
    a call without its result unless the request continues that very turn: it ends with
    the call's own message, or after it has only tool results. A web citation goes
    only with every result it may cite (see ``_sendable``).
    """

    calls: dict[str, int] = {}
    answered: set[str] = set()
    for index, message in enumerate(messages):
        for block in message["content"]:
            if block["type"] == "server_tool_use":
                calls[block["id"]] = index
            elif block["type"] == "web_search_tool_result" and block["tool_use_id"] in calls:
                answered.add(block["tool_use_id"])
    open_from = len(messages)
    while open_from and all(
        block["type"] == "tool_result" for block in messages[open_from - 1]["content"]
    ):
        open_from -= 1
    while open_from and messages[open_from - 1]["role"] == "assistant":
        open_from -= 1
    dropped = {
        call_id for call_id, index in calls.items() if call_id not in answered and index < open_from
    }
    settled: list[dict[str, Any]] = []
    notes: set[int] = set()
    changed = False
    for index, message in enumerate(messages):
        content = []
        for block in message["content"]:
            if block["type"] == "server_tool_use" and block["id"] in dropped:
                changed = True
                continue
            if block["type"] == "web_search_tool_result" and block["tool_use_id"] not in answered:
                changed = True
                continue
            citations = block.get("citations")
            if isinstance(citations, list) and any(
                isinstance(citation, Mapping) and _CITED_RESULTS in citation
                for citation in citations
            ):
                changed = True
                block = {key: value for key, value in block.items() if key != "citations"}
                kept = [_sendable(citation, answered) for citation in citations]
                if any(citation is not None for citation in kept):
                    block["citations"] = [citation for citation in kept if citation is not None]
            content.append(block)
        if not content:
            continue
        if index in late_note_indexes:
            notes.add(len(settled))
        settled.append({**message, "content": content})
    if not changed:
        return messages, late_note_indexes
    return settled, notes
