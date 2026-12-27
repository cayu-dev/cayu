"""A finished copy whose download fails is downloaded again, not made again."""

from __future__ import annotations

import asyncio
import io
import tarfile
from pathlib import Path

import pytest

from cayu.runners import ExecCommand
from cayu.sandbox_broker import (
    BrokeredSandboxRunner,
    SandboxBrokerError,
    SandboxBrokerUnavailableError,
)
from cayu.sandbox_broker import client as client_module
from cayu.testing import FakeSandboxBroker


class _Pipe(io.RawIOBase):
    """A sink that can't go back."""

    def __init__(self) -> None:
        self.data = b""

    def writable(self) -> bool:
        return True

    def write(self, chunk) -> int:
        self.data += bytes(chunk)
        return len(chunk)


@pytest.fixture(autouse=True)
def _short_pauses(monkeypatch) -> None:
    monkeypatch.setattr(client_module, "_RETRY_DELAYS_SECONDS", (0.01, 0.01))
    monkeypatch.setattr(client_module, "_OUTAGE_RETRY_SECONDS", 0.01)


async def _with_result(broker: FakeSandboxBroker) -> BrokeredSandboxRunner:
    runner = await broker.runner()
    await runner.exec(ExecCommand.process("sh", "-c", "echo built > result.txt"), timeout_s=30)
    return runner


def _result(data: bytes) -> bytes:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        member = tar.extractfile("result.txt")
        assert member is not None
        return member.read()


@pytest.mark.parametrize("sink", [io.BytesIO, _Pipe])
def test_a_refused_download_is_asked_for_again_on_a_fresh_url(tmp_path: Path, sink) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await _with_result(broker)
        # More refusals than any count of tries: the object's time is what bounds them.
        broker.refuse_downloads = 6
        out = sink()
        copy = await runner.copy_out(out, paths=["result.txt"], copy_id="result")
        assert copy.copy_id == "result" and broker.copy_outs == 1
        assert _result(out.data if isinstance(out, _Pipe) else out.getvalue()) == b"built\n"
        assert len({request.url.raw_path for request in broker.storage_requests}) == 7

    asyncio.run(scenario())


def test_a_download_that_breaks_off_starts_again_where_the_sink_stood(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await _with_result(broker)
        broker.break_downloads = 4
        out = io.BytesIO(b"before")
        out.seek(6)
        await runner.copy_out(out, paths=["result.txt"])
        assert out.getvalue()[:6] == b"before" and _result(out.getvalue()[6:]) == b"built\n"
        assert broker.copy_outs == 1
        assert len({request.url.raw_path for request in broker.storage_requests}) == 5
        broker.break_downloads = 1
        with pytest.raises(SandboxBrokerError, match="Staged download failed"):
            await runner.copy_out(_Pipe(), paths=["result.txt"])

    asyncio.run(scenario())


def test_a_broker_down_with_the_storage_is_waited_out(tmp_path: Path, monkeypatch) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await _with_result(broker)
        client = broker.client()
        read, down = client.get_copy, 0

        async def get_copy(*args, **kwargs):
            nonlocal down
            if broker.storage_requests and down < outage:
                down += 1
                raise SandboxBrokerUnavailableError("The broker didn't answer.")
            return await read(*args, **kwargs)

        monkeypatch.setattr(client, "get_copy", get_copy)
        broker.break_downloads, outage = 1, 6
        out = io.BytesIO()
        await client.copy_out(runner.sandbox_id, out, paths=["result.txt"])
        assert _result(out.getvalue()) == b"built\n"
        assert (down, broker.copy_outs, len(broker.storage_requests)) == (6, 1, 2)

        # One that outlasts the copy's time raises what broke the download.
        broker.storage_requests.clear()
        broker.break_downloads, outage = 1, 1_000_000
        with pytest.raises(SandboxBrokerError, match="Staged download failed"):
            await client.copy_out(
                runner.sandbox_id, io.BytesIO(), paths=["result.txt"], timeout_s=1.0
            )
        assert len(broker.storage_requests) == 1

    asyncio.run(scenario())


def test_a_copy_whose_object_is_gone_raises_what_the_storage_said(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await _with_result(broker)
        client = broker.client()
        broker.refuse_downloads = 1_000
        copying = asyncio.create_task(
            client.copy_out(runner.sandbox_id, io.BytesIO(), paths=["result.txt"], copy_id="gone")
        )
        while len(broker.storage_requests) < 3:
            await asyncio.sleep(0.01)
        broker.expire_copy(runner.sandbox_id, "gone")
        with pytest.raises(SandboxBrokerError, match="HTTP 403"):
            await copying
        # And no longer than the caller gave the copy.
        with pytest.raises(SandboxBrokerError, match="HTTP 403"):
            await client.copy_out(runner.sandbox_id, io.BytesIO(), timeout_s=0.1)
        assert broker.copy_outs == 2

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "fails,said", [("refuse_downloads", "HTTP 403"), ("break_downloads", "Staged download failed")]
)
def test_no_download_starts_after_the_copys_deadline(
    tmp_path: Path, monkeypatch, fails: str, said: str
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        runner = await _with_result(broker)
        # The pause after the failure takes all the time that is left.
        monkeypatch.setattr(client_module, "_RETRY_DELAYS_SECONDS", (60.0,))
        setattr(broker, fails, 1)
        with pytest.raises(SandboxBrokerError, match=said):
            await broker.client().copy_out(runner.sandbox_id, io.BytesIO(), timeout_s=0.5)
        assert len(broker.storage_requests) == 1

    asyncio.run(scenario())
