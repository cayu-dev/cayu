"""Downloads from the signed links GitHub redirects a log or archive read to.

Such a link's query is a credential for that one download, and httpx logs each request's URL.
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


async def open_signed(
    client: httpx.AsyncClient, link: SignedURL, *, headers: Mapping[str, str] | None = None
) -> httpx.Response:
    """The answer to a GET of ``link``, its body unread and a redirect not followed; the caller
    closes it."""

    # The request makes a plain URL of the one it is built with, so the link is put in after.
    request = client.build_request("GET", link.copy_with(raw_path=b"/"), headers=headers)
    request.url = link
    return await client.send(request, stream=True, follow_redirects=False)
