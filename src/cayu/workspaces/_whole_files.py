"""Read a workspace file whole, over as many pages as the workspace makes of it."""

from __future__ import annotations

from hashlib import sha256
from typing import Protocol

from cayu.workspaces.base import WorkspaceReadOffsetError, WorkspaceReadResult


class _Readable(Protocol):
    async def read_bytes(
        self, path: str, *, offset: int = 0, max_bytes: int | None = None
    ) -> WorkspaceReadResult: ...


class _FileNotReadWholeError(OSError):
    """The pages don't make up one whole file. The text says why, without the path.

    Its callers raise an error of their own for it, so it is no public name.
    """


async def read_whole_file(
    workspace: _Readable, path: str, *, max_bytes: int | None
) -> tuple[bytes, int] | None:
    """The file at ``path`` and the number of pages it came in; ``None`` over ``max_bytes``.

    A file over the limit is known by its size, before the rest is read. A missing file
    raises ``FileNotFoundError``. Of each page, every field has a rule:

    - ``offset`` is where the last page said to go on, and ``total_bytes`` stays the same.
    - ``source_bytes_read`` equals the content's length and ``redaction_truncated`` is off,
      or the workspace withheld or replaced text.
    - ``sha256``, which only a file in one page can carry, is the content's.
      Text replaced by as many bytes shows here only; over several pages it can't be told.
    - ``truncated`` and ``next_offset`` say whether and where to go on, never a length.

    ``WorkspaceReadResult`` can't be made truncated without progress, or past its own total.
    With the first rule, each page therefore moves on by at least one byte of a fixed size,
    so there are at most as many pages as bytes, and they add up to no more than the limit.

    Pages of two versions of one size can still be mixed, since a page carries no revision.
    A caller for whom that matters reads a file of several pages again and compares.
    """

    content = bytearray()
    size: int | None = None
    offset: int | None = 0
    pages = 0
    while offset is not None:
        try:
            page = await workspace.read_bytes(path, offset=offset, max_bytes=max_bytes)
        except (FileNotFoundError, WorkspaceReadOffsetError) as exc:
            if size is None:
                raise
            raise _FileNotReadWholeError("changed while it was read") from exc
        if not isinstance(page, WorkspaceReadResult):
            raise TypeError("Workspace.read_bytes must return a WorkspaceReadResult.")
        if page.offset != offset:
            raise _FileNotReadWholeError("was not read from where it was asked")
        if size is None:
            size = page.total_bytes
            if max_bytes is not None and size > max_bytes:
                return None
        if page.total_bytes != size:
            raise _FileNotReadWholeError("changed while it was read")
        if page.redaction_truncated or page.source_bytes_read != len(page.content):
            raise _FileNotReadWholeError("was given with text withheld from it")
        if page.sha256 is not None and page.sha256 != sha256(page.content).hexdigest():
            raise _FileNotReadWholeError("was given with other content than its digest says")
        content += page.content
        offset = page.next_offset
        pages += 1
    return bytes(content), pages


__all__ = ["read_whole_file"]
