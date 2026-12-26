"""A file read whole through a workspace's pages, or not at all."""

from __future__ import annotations

import asyncio
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from guard_harness import make_local_guard_exec

from cayu.environments import WorkspaceInstructionsConfig, read_workspace_instructions
from cayu.runners import E2BRunner, LocalRunner
from cayu.runtime._invocation_secrets import InvocationSecretTracker
from cayu.tools._resources import InvocationWorkspaceHandle
from cayu.vaults.redaction import SecretRedactor
from cayu.workspaces import E2BWorkspace, LocalWorkspace, RunnerWorkspace, WorkspaceReadResult
from cayu.workspaces._whole_files import _FileNotReadWholeError, read_whole_file


class _Answers:
    """A stand-in that gives the listed pages, one for each read, whatever is asked."""

    def __init__(self, *pages: WorkspaceReadResult | Exception) -> None:
        self.pages = pages
        self.asked: list[tuple[int, int | None]] = []

    async def read_bytes(self, path, *, offset=0, max_bytes=None):
        self.asked.append((offset, max_bytes))
        page = self.pages[len(self.asked) - 1]
        if isinstance(page, Exception):
            raise page
        return page


def _page(content: bytes, total: int, offset: int = 0, **fields: Any) -> WorkspaceReadResult:
    end = offset + (fields.get("source_bytes_read") or len(content))
    return WorkspaceReadResult(content, total, truncated=end < total, offset=offset, **fields)


def _read(workspace, max_bytes: int | None = 8):
    return asyncio.run(read_whole_file(workspace, "A.md", max_bytes=max_bytes))


CHANGED = "changed while it was read"
WITHHELD = "was given with text withheld from it"


@pytest.mark.parametrize(
    ("pages", "message"),
    [
        # The cursor: the same page again, one further on, and one that goes back.
        ([_page(b"abcd", 8), _page(b"abcd", 8)], "was not read from where it was asked"),
        ([_page(b"cd", 8, 2)], "was not read from where it was asked"),
        ([_page(b"abcd", 8), _page(b"fgh", 8, 5)], "was not read from where it was asked"),
        ([_page(b"abcd", 8), _page(b"cdef", 8, 2)], "was not read from where it was asked"),
        # The size: larger, also past the limit, and smaller.
        ([_page(b"abcd", 8), _page(b"efgh and more", 17, 4)], CHANGED),
        ([_page(b"abcd", 8), _page(b"e", 5, 4)], CHANGED),
        ([_page(b"abcd", 8), FileNotFoundError("gone")], CHANGED),
        # Text withheld: all of the last page, part of one, and at a cut the page admits.
        ([_page(b"abcd", 8), _page(b"", 8, 4, source_bytes_read=4)], WITHHELD),
        ([_page(b"ab", 8, source_bytes_read=4)], WITHHELD),
        ([_page(b"abcdefgh", 8, redaction_truncated=True)], WITHHELD),
        # Text replaced by as many bytes, which only the digest shows.
        ([_page(b"abcdefgh", 8, sha256="0" * 64)], "with other content than its digest says"),
    ],
)
def test_a_page_that_breaks_a_rule_is_refused(pages, message: str) -> None:
    workspace = _Answers(*pages)
    with pytest.raises(_FileNotReadWholeError, match=message):
        _read(workspace)
    assert len(workspace.asked) == len(pages)
    config = WorkspaceInstructionsConfig(paths=("A.md",), max_bytes=8)
    with pytest.raises(RuntimeError, match=rf"^Workspace instructions file .*{message}: A\.md$"):
        asyncio.run(read_workspace_instructions(config, workspace=cast("Any", _Answers(*pages))))


def test_a_page_without_progress_or_past_its_total_can_not_be_made() -> None:
    """What the loop's end rests on."""

    with pytest.raises(ValueError, match="forward progress"):
        WorkspaceReadResult(b"", 8, truncated=True)
    with pytest.raises(ValueError, match="total_bytes cannot be smaller"):
        WorkspaceReadResult(b"longer than eight", 8)
    with pytest.raises(TypeError, match="must return a WorkspaceReadResult"):
        _read(_Answers(cast("Any", SimpleNamespace(content=b"", next_offset=0))))


def test_a_file_over_the_limit_is_known_by_its_first_page() -> None:
    for page in (_page(b"longer than eight", 17), _page(b"abcd", 9)):
        workspace = _Answers(page)
        assert _read(workspace) is None
        assert workspace.asked == [(0, 8)]
    missing = FileNotFoundError("A.md")
    with pytest.raises(FileNotFoundError):
        _read(_Answers(missing))


def test_pages_make_a_file_exactly_when_they_cover_it_once_and_in_order() -> None:
    """Every sequence of up to three pages of a file of up to three bytes."""

    text = b"abc"
    pages = []
    for total, offset, source, kept, cut in product(range(4), range(4), range(4), range(4), (0, 1)):
        if offset + source <= total and kept <= source and (source or offset == total):
            pages.append(
                _page(
                    text[offset : offset + kept],
                    total,
                    offset,
                    source_bytes_read=source,
                    redaction_truncated=bool(cut),
                )
                if source
                else WorkspaceReadResult(b"", total, offset=offset, redaction_truncated=bool(cut))
            )

    def expected(sequence) -> tuple[bytes, int] | None:
        read = b""
        for number, page in enumerate(sequence, 1):
            whole = len(page.content) == page.source_bytes_read and not page.redaction_truncated
            if not (
                whole and page.offset == len(read) and page.total_bytes == sequence[0].total_bytes
            ):
                return None
            read += page.content
            if len(read) == page.total_bytes:
                return read, number
        return None

    async def check() -> int:
        whole = 0
        for sequence in product(pages, repeat=3):
            workspace = _Answers(*sequence)
            try:
                read = await read_whole_file(workspace, "A.md", max_bytes=None)
            except _FileNotReadWholeError:
                read = None
            assert read == expected(sequence), sequence
            whole += read is not None
        return whole

    assert asyncio.run(check()) > 0


class _CappedRunner(LocalRunner):
    max_exec_output_bytes = 16 * 1024

    async def exec(self, command, *, output_limit_bytes=None, **options):
        cap = self.max_exec_output_bytes
        limit = cap if output_limit_bytes is None else min(cap, output_limit_bytes)
        return await super().exec(command, output_limit_bytes=limit, **options)


class _ShortPages(LocalWorkspace):
    def bounded_read_limit(self, max_bytes: int) -> int:
        return min(max_bytes, 1000)

    async def read_bytes(self, path, *, offset=0, max_bytes=None):
        limit = self.bounded_read_limit(max_bytes or 1000)
        return await super().read_bytes(path, offset=offset, max_bytes=limit)


def _handle(root: Path, *secrets: str) -> InvocationWorkspaceHandle:
    tracker = InvocationSecretTracker(SecretRedactor(*secrets))
    return InvocationWorkspaceHandle(
        _ShortPages(root, workspace_id="handle"),
        redactor_snapshot_provider=tracker.snapshot,
        capture_observer=tracker.record_ambiguous_output_capture,
    )


def _runner(root: Path) -> RunnerWorkspace:
    runner = _CappedRunner(root, inherit_env=False)
    return RunnerWorkspace(runner, workspace_id="runner", python_executable=sys.executable)


def _e2b(root: Path) -> E2BWorkspace:
    runner = E2BRunner(SimpleNamespace(sandbox_id="s"), e2b_module=SimpleNamespace())
    cast("Any", runner).exec = make_local_guard_exec()
    return E2BWorkspace(runner, root=str(root), workspace_id="e2b", default_read_limit_bytes=9000)


@pytest.mark.parametrize("make", [_runner, _e2b, _handle])
def test_the_workspaces_that_page_give_the_whole_file(tmp_path: Path, make) -> None:
    text = "".join(f"żółta linia {number}\n" for number in range(2000))
    (tmp_path / "A.md").write_text(text, encoding="utf-8")
    workspace = make(tmp_path)

    read = _read(workspace, None)

    assert read is not None and read[0].decode() == text and read[1] > 1
    config = WorkspaceInstructionsConfig(paths=("A.md",), max_bytes=None)
    result = asyncio.run(read_workspace_instructions(config, workspace=workspace))
    assert result is not None and result.content == text
    # The size alone refuses a file over the limit.
    assert _read(workspace, len(text.encode()) - 1) is None


@pytest.mark.parametrize("before", [0, 10, 995, 1500, 2480])
@pytest.mark.parametrize("secret", ["hunter2-hunter2-hunter2-hunter2", "short"])
def test_a_tools_handle_that_withholds_a_secret_is_refused(tmp_path: Path, secret, before) -> None:
    data = b"." * before + secret.encode() + b"." * (2500 - before)
    (tmp_path / "A.md").write_bytes(data)
    with pytest.raises((OSError, ValueError)) as caught:
        _read(_handle(tmp_path, secret), None)
    assert secret not in str(caught.value)
    # Without that secret in the file, the same handle gives it whole.
    (tmp_path / "A.md").write_bytes(b"." * 2500)
    read = _read(_handle(tmp_path, secret), None)
    assert read is not None and read[0] == b"." * 2500
