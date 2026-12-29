"""``web_page_text``: application-facing HTML/text extraction matching ``WebFetchTool``."""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError

import pytest

from cayu import ToolContext, ToolResult
from cayu.tools import (
    WebFetchHttpResponse,
    WebFetchTool,
    WebPageText,
    web_page_text,
)
from cayu.tools.web import DEFAULT_WEB_FETCH_MAX_CONTENT_BYTES, MAX_WEB_FETCH_TITLE_BYTES

PAGE_URL = "https://example.com/docs/page"
SAMPLE_HTML = (
    "<!doctype html><html><head><title>Release Notes</title>"
    "<script>ignored()</script><style>body{display:none}</style></head>"
    '<body><h1>Release Notes</h1><p>Read the <a href="/guide">guide</a> or '
    '<a href="more?a=1&amp;b=2">learn more</a>.</p>'
    '<p>The <a href="/guide#part">same guide</a> and '
    '<a href="mailto:info@example.com">mail</a>.</p></body></html>'
)


class _ScriptedWeb:
    """Serves one fixed response and resolves any host to a public address."""

    def __init__(self, body: bytes, content_type: str) -> None:
        self.response = WebFetchHttpResponse(
            status_code=200,
            headers={"content-type": content_type},
            body=body,
        )

    async def resolve(self, hostname: str, port: int) -> tuple[str, ...]:
        del hostname, port
        return ("93.184.216.34",)

    async def fetch(self, request) -> WebFetchHttpResponse:
        del request
        return self.response


@pytest.mark.parametrize("links", [False, True])
def test_web_page_text_matches_web_fetch_tool_for_html(links: bool) -> None:
    body = SAMPLE_HTML.encode("utf-8")
    content_type = "text/html; charset=utf-8"
    web = _ScriptedWeb(body, content_type)
    tool = WebFetchTool(resolver=web, transport=web, links=links)

    tool_result = asyncio.run(tool.run(ToolContext(session_id="s"), {"url": PAGE_URL}))
    page = asyncio.run(
        web_page_text(
            body,
            content_type=content_type,
            url=PAGE_URL,
            links=links,
        )
    )

    assert not tool_result.is_error
    assert tool_result.structured is not None
    assert isinstance(page, WebPageText)
    assert page.title == tool_result.structured["title"] == "Release Notes"
    assert page.text in tool_result.content
    assert "<untrusted_web_content>" not in page.text
    assert "</untrusted_web_content>" not in page.text
    assert page.truncation_reasons == tuple(tool_result.structured["truncation_reasons"]) == ()

    if links:
        assert "[link 1]" in page.text
        assert "\n\nLinks:\n[link 1] https://example.com/guide\n" in page.text
        assert list(page.links) == tool_result.structured["links"]
        assert page.links == (
            {"number": 1, "text": "guide", "url": "https://example.com/guide"},
            {"number": 2, "text": "learn more", "url": "https://example.com/docs/more?a=1&b=2"},
        )
    else:
        assert page.text == tool_result.structured["content"]
        assert "[link 1]" not in page.text
        assert page.links == ()


def test_web_page_text_handles_plain_text_and_json_pages() -> None:
    plain = asyncio.run(
        web_page_text(
            b"  First line  \r\n\r\nSecond\t\tline  ",
            content_type="text/plain; charset=utf-8",
        )
    )
    assert plain == WebPageText(
        title=None,
        text="First line\nSecond line",
        links=(),
        truncation_reasons=(),
    )

    plain_with_links = asyncio.run(
        web_page_text(
            b"Line one\nLine two",
            content_type="text/plain",
            url=PAGE_URL,
            links=True,
        )
    )
    assert plain_with_links == WebPageText(
        title=None,
        text="Line one\nLine two",
        links=(),
        truncation_reasons=(),
    )

    json_page = asyncio.run(
        web_page_text(
            b'{"status": "ok"}',
            content_type="application/json",
        )
    )
    assert json_page.title is None
    assert json_page.text == '{"status": "ok"}'


def test_web_page_text_decodes_non_utf8_charsets() -> None:
    latin1_html = (
        "<head><title>Caf\xe9</title></head><body><p>Na\xefve r\xe9sum\xe9</p></body>".encode(
            "iso-8859-1"
        )
    )
    page = asyncio.run(
        web_page_text(
            latin1_html,
            content_type="text/html; charset=ISO-8859-1",
        )
    )
    assert page.title == "Caf\xe9"
    assert page.text == "Na\xefve r\xe9sum\xe9"

    cp1252_text = b"Price: \x8010"
    euro_page = asyncio.run(
        web_page_text(
            cp1252_text,
            content_type="text/plain; charset=windows-1252",
        )
    )
    assert euro_page.text == "Price: \u20ac10"


@pytest.mark.parametrize(
    ("content_type", "expected_fragment"),
    [
        ("application/pdf", "application/pdf"),
        ("image/png; version=1", "image/png"),
        ("application/octet-stream", "application/octet-stream"),
        ("", "missing"),
        (None, "missing"),
    ],
)
def test_web_page_text_rejects_unsupported_content_types(
    content_type: str | None,
    expected_fragment: str,
) -> None:
    with pytest.raises(ValueError, match=expected_fragment):
        asyncio.run(web_page_text(b"%PDF-1.7", content_type=content_type))


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        "/relative/path",
        "mailto:info@example.com",
        "https://[bad",
        "https://example.com:abc/",
        "https://example.com:99999/",
    ],
)
def test_web_page_text_requires_absolute_url_when_links_enabled(bad_url: str | None) -> None:
    with pytest.raises(ValueError, match="url"):
        asyncio.run(
            web_page_text(
                b'<a href="/guide">Guide</a>',
                content_type="text/html",
                url=bad_url,
                links=True,
            )
        )


def test_web_page_text_returns_large_page_whole_without_bound() -> None:
    long_title = "T" * (MAX_WEB_FETCH_TITLE_BYTES + 120)
    line = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    repeats = (DEFAULT_WEB_FETCH_MAX_CONTENT_BYTES // len(line)) + 200
    body_html = (
        f"<html><head><title>{long_title}</title></head><body>"
        + "".join(f'<p>{line} {i} <a href="/p/{i}">item {i}</a></p>' for i in range(repeats))
        + "</body></html>"
    ).encode("utf-8")

    plain = asyncio.run(web_page_text(body_html, content_type="text/html"))
    assert len(plain.text.encode("utf-8")) > DEFAULT_WEB_FETCH_MAX_CONTENT_BYTES
    assert plain.title == long_title
    assert f"item {repeats - 1}" in plain.text
    assert plain.truncation_reasons == ()

    linked = asyncio.run(
        web_page_text(body_html, content_type="text/html", url=PAGE_URL, links=True)
    )
    assert len(linked.text.encode("utf-8")) > DEFAULT_WEB_FETCH_MAX_CONTENT_BYTES
    assert len(linked.links) == repeats
    assert linked.links[-1] == {
        "number": repeats,
        "text": f"item {repeats - 1}",
        "url": f"https://example.com/p/{repeats - 1}",
    }
    assert linked.truncation_reasons == ()


def test_web_page_text_bounds_output_and_reports_truncation_reasons() -> None:
    long_title = "X" * (MAX_WEB_FETCH_TITLE_BYTES + 64)
    body_html = (
        f"<html><head><title>{long_title}</title></head><body>"
        + "".join(f'<p>Paragraph {i} <a href="/item/{i}">Item {i}</a></p>' for i in range(80))
        + "</body></html>"
    ).encode("utf-8")

    bounded = asyncio.run(
        web_page_text(
            body_html,
            content_type="text/html",
            max_content_bytes=128,
        )
    )
    assert len(bounded.text.encode("utf-8")) <= 128
    assert bounded.title is not None
    assert len(bounded.title.encode("utf-8")) <= MAX_WEB_FETCH_TITLE_BYTES
    assert bounded.truncation_reasons == ("title", "content")

    bounded_links = asyncio.run(
        web_page_text(
            body_html,
            content_type="text/html",
            url=PAGE_URL,
            links=True,
            max_content_bytes=256,
        )
    )
    assert len(bounded_links.text.encode("utf-8")) <= 256
    assert bounded_links.truncation_reasons == ("title", "content", "links")
    assert 0 < len(bounded_links.links) < 80

    # Matches WebFetchTool with the same bound.
    web = _ScriptedWeb(body_html, "text/html")
    tool = WebFetchTool(resolver=web, transport=web, links=True, max_content_bytes=256)
    tool_result = asyncio.run(tool.run(ToolContext(session_id="s"), {"url": PAGE_URL}))
    assert not tool_result.is_error
    assert tool_result.structured is not None
    assert bounded_links.text in tool_result.content
    assert list(bounded_links.links) == tool_result.structured["links"]
    assert bounded_links.truncation_reasons == tuple(tool_result.structured["truncation_reasons"])


def test_web_page_text_result_is_frozen_and_durable_json_compatible() -> None:
    page = asyncio.run(
        web_page_text(
            SAMPLE_HTML.encode("utf-8"),
            content_type="text/html",
            url=PAGE_URL,
            links=True,
        )
    )
    with pytest.raises(FrozenInstanceError):
        page.text = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        page.links[0]["url"] = "https://other.example/"  # type: ignore[index]

    # Links entries can be stored directly inside a ToolResult's structured payload.
    result = ToolResult(content=page.text, structured={"links": list(page.links)})
    assert result.structured is not None
    assert result.structured["links"] == list(page.links)


def test_web_page_text_validates_argument_types_and_bounds() -> None:
    with pytest.raises(TypeError, match="content"):
        asyncio.run(web_page_text("<p>hi</p>", content_type="text/html"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="content_type"):
        asyncio.run(web_page_text(b"<p>hi</p>", content_type=123))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="url"):
        asyncio.run(web_page_text(b"<p>hi</p>", content_type="text/html", url=123))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="links"):
        asyncio.run(web_page_text(b"<p>hi</p>", content_type="text/html", links="yes"))  # type: ignore[arg-type]
    for bad_limit in (0, -10, True, "64"):
        with pytest.raises(ValueError, match="max_content_bytes"):
            asyncio.run(
                web_page_text(
                    b"<p>hi</p>",
                    content_type="text/html",
                    max_content_bytes=bad_limit,  # type: ignore[arg-type]
                )
            )
    with pytest.raises(ValueError, match="NUL"):
        asyncio.run(web_page_text(b"hello\x00world", content_type="text/plain"))


def test_web_page_text_exports_and_untrusted_docstrings() -> None:
    from cayu import tools

    assert "WebPageText" in tools.__all__
    assert "web_page_text" in tools.__all__
    for symbol in (WebPageText, web_page_text):
        doc = symbol.__doc__ or ""
        assert "untrusted" in doc.lower()
        assert "untrusted_content_source = True" in doc
        assert "cayu guide outside-text" in doc
