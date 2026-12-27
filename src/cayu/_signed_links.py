"""Requests to signed links: a log or archive GitHub redirects to, a staged object in storage.

Such a link's query is a credential for that one request, and httpx logs each request's URL.
"""

from __future__ import annotations

from collections.abc import Mapping

import httpx


class SignedURL(httpx.URL):
    """A URL that prints as its host alone: httpx logs each request's URL, and a tracer or an
    error may print it, while this one's query is a credential."""

    def __str__(self) -> str:
        return f"{self.scheme}://{self.host}/[signed]"

    def __repr__(self) -> str:
        return f"URL({str(self)!r})"

    # httpx compares and hashes a URL by what it prints as; this one compares as the whole link.
    def __eq__(self, other: object) -> bool:
        return httpx.URL(self) == other

    def __hash__(self) -> int:
        return hash(httpx.URL(self))


def signed(request: httpx.Request) -> httpx.Request:
    """``request``, to a signed link, printing its host alone; what is sent stays the same."""

    # Set after the request is built, which makes a plain URL of the one it is given.
    request.url = SignedURL(request.url)
    return request


async def open_signed(
    client: httpx.AsyncClient,
    link: httpx.URL | str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float | None = None,
) -> httpx.Response:
    """The answer to a GET of ``link``, its body unread and a redirect not followed; the caller
    closes it. ``timeout`` is in seconds, the client's own without one."""

    request = client.build_request(
        "GET",
        link,
        headers=headers,
        timeout=httpx.USE_CLIENT_DEFAULT if timeout is None else timeout,
    )
    return await client.send(signed(request), stream=True, follow_redirects=False)
