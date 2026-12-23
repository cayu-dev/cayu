"""Files move between an Agent and its brokered sandbox one way: a staged copy."""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import os
import random
import re
import tarfile
import time
from pathlib import Path

import httpx
import pytest
from tests.sandbox_broker.test_brokered_sandbox import (
    _bind,
    _factory,
    _project,
    _ready_runner,
    _request,
    _tar,
    _Unseekable,
)

import cayu
from cayu.environments.bindings import (
    SyncBinding,
    SyncBindingStagingCapacity,
    SyncBindingStagingCapacityError,
)
from cayu.runners import ExecCommand
from cayu.sandbox_broker import (
    BrokeredSandboxRunner,
    BrokeredSandboxWorkspace,
    SandboxBrokerClient,
    SandboxBrokerUnavailableError,
    SandboxBusyError,
    SandboxCopyFailedError,
)
from cayu.sandbox_broker import client as client_module
from cayu.sandbox_broker import runner as runner_module
from cayu.testing.sandbox_broker import FakeSandboxBroker as FakeBroker
from cayu.testing.sandbox_broker import _error
from cayu.workspaces import LocalWorkspace
from cayu.workspaces._tar import tar_archive_size_bound

DATA = _tar({"result": b"new"})
DIGEST = hashlib.sha256(DATA).hexdigest()


@pytest.fixture(autouse=True)
def _quick_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "_RETRY_DELAYS_SECONDS", (0.001, 0.001, 0.001))
    monkeypatch.setattr(client_module, "_OUTAGE_RETRY_SECONDS", 0.001)
    monkeypatch.setattr(client_module, "_BUSY_RETRY_PAUSES", (0.001, 0.002))


def _root(broker: FakeBroker, runner: BrokeredSandboxRunner) -> Path:
    return broker.sandboxes[runner.sandbox_id].root


def _copy_ids(broker: FakeBroker) -> list[str]:
    return [copy_id for sandbox in broker.sandboxes.values() for copy_id in sandbox.copies]


async def _still_runs(runner: BrokeredSandboxRunner) -> bool:
    return (await runner.exec(ExecCommand.process("echo", "safe"))).stdout == "safe\n"


def _uploads(broker: FakeBroker) -> list[httpx.Request]:
    return [request for request in broker.storage_requests if request.method == "PUT"]


# One route ------------------------------------------------------------------------


def test_no_method_reads_or_writes_an_archive_through_the_broker(tmp_path: Path) -> None:
    for owner in (SandboxBrokerClient, BrokeredSandboxRunner, BrokeredSandboxWorkspace):
        assert not [name for name in dir(owner) if re.search("(put|get)_archive", name)]
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        workspace = BrokeredSandboxWorkspace(runner)
        await workspace.write_tar_stream(io.BytesIO(DATA), archive_bytes=len(DATA))
        await workspace.read_tar_stream(["result"], io.BytesIO())
        await runner.close()

    asyncio.run(scenario())
    assert not [path for _method, path in broker.calls if path.endswith("/archive")]


@pytest.mark.parametrize("form", ["bytes", "stream", "partly read", "measured"])
def test_a_copy_in_measures_what_it_is_given(tmp_path: Path, form: str) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        if form == "bytes":
            copy = await runner.copy_in(DATA, path="repo")
        elif form == "stream":
            copy = await runner.copy_in(io.BytesIO(DATA), path="repo")
        elif form == "partly read":
            source = io.BytesIO(b"skipped" + DATA)
            source.seek(len(b"skipped"))
            copy = await runner.copy_in(source, path="repo")
        else:
            source = io.BufferedReader(_Unseekable(DATA))
            with pytest.raises(ValueError, match="needs its size and sha256"):
                await runner.copy_in(source, size=len(DATA))
            copy = await runner.copy_in(source, size=len(DATA), sha256=DIGEST, path="repo")
        assert (copy.status, copy.size, copy.sha256) == ("done", len(DATA), DIGEST)
        assert (_root(broker, runner) / "repo/result").read_bytes() == b"new"
        for wrong in ("text", bytearray(DATA), 3):
            with pytest.raises(TypeError, match="bytes or a binary stream"):
                await runner.copy_in(wrong)
        with pytest.raises(ValueError, match="positive integer"):
            await runner.copy_in(b"")
        assert await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


def test_a_copy_out_without_max_bytes_takes_the_sandboxs_own_limit(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.staged_copies = {"max_bytes": 64 * 1024, "sandbox_max_bytes": 1024 * 1024}
    reads: list[str] = []

    async def scenario():
        runner = await _ready_runner(broker)
        client = runner.broker
        (_root(broker, runner) / "small").write_bytes(b"x" * 1000)
        (_root(broker, runner) / "large").write_bytes(b"x" * 100_000)

        def from_client(sink, **options):
            return client.copy_out(runner.sandbox_id, sink, **options)

        for copy_out in (runner.copy_out, from_client):
            sink = io.BytesIO()
            assert (await copy_out(sink, paths=["small"])).size == len(sink.getvalue())
            with pytest.raises(client_module.SandboxArchiveTooLargeError) as caught:
                await copy_out(io.BytesIO(), paths=["large"])
            assert caught.value.code == "copy_too_large" and caught.value.bytes > 100_000
        # A client that isn't told the limit reads it, to derive the copy's deadline, only
        # while the copy is still running.
        write_out = broker._copy_out
        broker._copy_out = lambda sandbox, copy: copy.update(status="pending")
        get_copy, get = client.get_copy, client.get

        async def finishing(sandbox_id, copy_id, **options):
            copy = broker.sandboxes[sandbox_id].copies[copy_id]
            if copy["status"] == "pending":
                write_out(broker.sandboxes[sandbox_id], copy)
            return await get_copy(sandbox_id, copy_id, **options)

        async def counted(sandbox_id):
            reads.append(sandbox_id)
            return await get(sandbox_id)

        client.get_copy, client.get = finishing, counted
        await runner.copy_out(io.BytesIO(), paths=["small"])
        assert reads == []
        await from_client(io.BytesIO(), paths=["small"])
        assert reads == [runner.sandbox_id]
        await runner.close()

    asyncio.run(scenario())


def test_broker_requests_name_the_runtime_version_and_storage_ones_do_not(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        await runner.copy_in(DATA)
        await runner.copy_out(io.BytesIO(), paths=["result"])
        await runner.close()

    asyncio.run(scenario())
    expected = f"cayu/{cayu.__version__} python-httpx/{httpx.__version__}"
    assert {request.headers["user-agent"] for request in broker.requests} == {expected}
    assert len(broker.storage_requests) == 2
    assert {request.headers["user-agent"] for request in broker.storage_requests} == {
        f"python-httpx/{httpx.__version__}"
    }


# Starting again -------------------------------------------------------------------


@pytest.mark.parametrize("failures", [1, 5])
def test_a_transient_copy_is_started_again_under_a_new_id(tmp_path: Path, failures: int) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        client = runner.broker
        broker.transient_copies = failures
        copy = await client.copy_in(runner.sandbox_id, DATA, copy_id="first")
        retries = [f"first.retry-{number}" for number in range(1, failures + 1)]
        assert _copy_ids(broker) == ["first", *retries] and copy.copy_id == retries[-1]
        assert [request.content for request in _uploads(broker)] == [DATA] * (failures + 1)
        broker.transient_copies = failures
        sink = io.BytesIO()
        await client.copy_out(runner.sandbox_id, sink, paths=["result"], copy_id="r" * 128)
        ids = _copy_ids(broker)[failures + 1 :]
        assert len(set(ids)) == failures + 1
        digest = hashlib.sha256(b"r" * 128).hexdigest()[:16]
        for number, copy_id in enumerate(ids[1:], start=1):
            assert len(copy_id) == 128 and copy_id.endswith(f"r.{digest}.retry-{number}")
        # The archive was written once, whole, after the copy was done.
        with tarfile.open(fileobj=io.BytesIO(sink.getvalue()), mode="r:") as archive:
            assert archive.getnames() == ["result"]
        # Through the runner a settled failure never closes the sandbox to later work.
        broker.transient_copies = failures
        assert (await runner.copy_in(DATA)).status == "done"
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


def test_a_copy_that_cannot_start_again_reports_the_transient_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        # A stream that can't seek can't be sent twice.
        broker.transient_copies = 1
        with pytest.raises(SandboxCopyFailedError) as caught:
            await runner.copy_in(
                io.BufferedReader(_Unseekable(DATA)), size=len(DATA), sha256=DIGEST
            )
        assert caught.value.code == "copy_transient" and len(_copy_ids(broker)) == 1
        # Any other failure is final.
        broker.fail_copy_ins = 1
        with pytest.raises(SandboxCopyFailedError, match="copy_disk_full"):
            await runner.copy_in(DATA)
        assert len(_copy_ids(broker)) == 2
        # Starting again ends with the copy's own deadline.
        broker.transient_copies = 1_000_000
        monkeypatch.setattr(client_module, "_COPY_TIMEOUT_FLOOR_SECONDS", 0.1)
        for copying in (
            lambda: runner.copy_in(DATA),
            lambda: runner.copy_out(io.BytesIO(), max_bytes=1024),
        ):
            before = len(_copy_ids(broker))
            with pytest.raises(SandboxCopyFailedError, match="copy_transient"):
                await copying()
            assert len(_copy_ids(broker)) > before + 1
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


def test_an_upload_that_outlasts_the_deadline_is_not_handed_in_again(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        upload = runner.broker.upload_staged

        async def slow_retry(transfer, source, *, size):
            if "retry" in transfer.url:
                await asyncio.sleep(0.6)
            await upload(transfer, source, size=size)

        runner.broker.upload_staged = slow_retry
        broker.transient_copies = 1
        with pytest.raises(SandboxCopyFailedError, match="copy_transient"):
            await runner.broker.copy_in(runner.sandbox_id, DATA, timeout_s=0.5)
        commits = [path for _method, path in broker.calls if path.endswith("/commit")]
        assert len(commits) == 1 and not (_root(broker, runner) / "result").exists()
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["cancelled in the pause", "cancelled in a poll", "lost"])
def test_only_an_attempt_that_may_still_extract_closes_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    in_pause = stop == "cancelled in the pause"

    async def scenario():
        runner = await _ready_runner(broker)
        reached = asyncio.Event()
        broker.transient_copies = 1
        if in_pause:

            async def pausing(*_arguments):
                reached.set()
                await asyncio.Event().wait()

            monkeypatch.setattr(client_module, "_start_again", pausing)
        else:
            # The second attempt runs, and its end is never learned.
            broker._copy_in = lambda sandbox, copy: copy.update(status="running")

            async def get_copy(*_arguments, **_options):
                reached.set()
                if stop == "lost":
                    raise SandboxBrokerUnavailableError("poll unavailable")
                await asyncio.Event().wait()

            runner.broker.get_copy = get_copy
            monkeypatch.setattr(client_module, "_COPY_TIMEOUT_FLOOR_SECONDS", 0.5)
        copying = asyncio.create_task(runner.copy_in(DATA))
        await reached.wait()
        if stop != "lost":
            copying.cancel()
        with pytest.raises((asyncio.CancelledError, SandboxBrokerUnavailableError)):
            await copying
        if in_pause:
            assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        else:
            assert runner.lifecycle_state == "poisoned" and len(_copy_ids(broker)) == 2
        await runner.close()

    asyncio.run(scenario())


def test_a_closed_exec_path_starts_no_copy_again(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        ends = broker._ends_transient

        def poisoned_meanwhile(copy):
            runner._poison_exec("another command never stopped")
            return ends(copy)

        broker._ends_transient = poisoned_meanwhile
        broker.transient_copies = 1
        with pytest.raises(RuntimeError, match="another command never stopped"):
            await runner.copy_in(DATA)
        assert len(_copy_ids(broker)) == 1
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("answer", ["lost once", "lost", "lost, then unreachable", "unreachable"])
def test_a_start_whose_answer_never_came_may_be_extracting(tmp_path: Path, answer: str) -> None:
    # A copy in whose archive the broker kept runs from its start, without a commit.
    broker = FakeBroker(tmp_path / "cloud")
    transport = broker.transport
    starts = 0

    async def lossy(request: httpx.Request) -> httpx.Response:
        nonlocal starts
        if request.method == "POST" and request.url.path.endswith("/copies"):
            starts += 1
            if answer == "unreachable" or (starts > 1 and answer == "lost, then unreachable"):
                raise httpx.ConnectError("refused", request=request)
            if answer != "lost once" or starts == 1:
                await transport(request)
                raise httpx.ReadError("reset", request=request)
        return await transport(request)

    broker.transport = lossy

    async def scenario():
        runner = await _ready_runner(broker)
        if answer == "lost once":
            assert (await runner.copy_in(DATA)).status == "done"
            assert len(_copy_ids(broker)) == 1
        else:
            with pytest.raises(SandboxBrokerUnavailableError) as caught:
                await runner.copy_in(DATA)
            assert caught.value.outcome_unknown is (answer != "unreachable")
        possible = answer in {"lost", "lost, then unreachable"}
        assert runner.lifecycle_state == ("poisoned" if possible else "reusable")
        await runner.close()

    asyncio.run(scenario())


def test_a_refused_start_leaves_the_runner_usable(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker._copy = lambda *_arguments: _error(503, "copies_unavailable")

    async def scenario():
        runner = await _ready_runner(broker)
        with pytest.raises(client_module.SandboxBrokerRefusedError, match="copies_unavailable"):
            await runner.copy_in(DATA)
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


def _answering_starts(broker: FakeBroker, answers: list) -> asyncio.Event:
    """Answer each copy's start in turn, then as the broker does; set when one hangs."""

    transport = broker.transport
    hanging = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if not (answers and request.method == "POST" and request.url.path.endswith("/copies")):
            return await transport(request)
        answer = answers.pop(0)
        if answer == "hang":
            hanging.set()
            await asyncio.Event().wait()
        if type(answer) is int:
            return httpx.Response(answer)  # Something in front of the broker, without a code.
        if isinstance(answer, tuple):
            return _error(*answer)
        raise answer("no answer", request=request)

    broker.transport = handle
    return hanging


UNANSWERED = httpx.ReadError
BUSY = (409, "sandbox_busy")


@pytest.mark.parametrize(
    ("answers", "poisoned"),
    [
        # Refused first: nothing was started.
        ([401], False),
        ([BUSY], False),
        # Unanswered, then a refusal given before anything looked for the copy.
        ([UNANSWERED, 401], True),
        ([UNANSWERED, 403], True),
        ([UNANSWERED, 404], True),
        ([UNANSWERED, (403, "scope_required")], True),
        ([UNANSWERED, (422, "sandbox_invalid")], True),
        ([UNANSWERED, (503, "copies_unavailable")], True),
        ([502, 401], True),
        # Unanswered, then a refusal the broker gives once it found no such copy.
        ([UNANSWERED, BUSY], False),
        ([UNANSWERED, (409, "sandbox_not_ready")], False),
        ([UNANSWERED, (413, "copy_too_large")], False),
        ([UNANSWERED, (409, "copy_id_conflict")], False),
        # Never sent.
        ([httpx.ConnectTimeout] * 4, False),
        ([httpx.PoolTimeout] * 4, False),
        ([httpx.ConnectTimeout, 401], False),
        ([UNANSWERED, *[httpx.ConnectTimeout] * 3], True),
        ([httpx.PoolTimeout, UNANSWERED, *[httpx.PoolTimeout] * 2], True),
    ],
)
def test_a_start_that_failed_closes_the_runner_only_if_it_may_have_begun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: list, poisoned: bool
) -> None:
    monkeypatch.setattr(client_module, "_BUSY_RETRY_SECONDS", 0.0)
    broker = FakeBroker(tmp_path / "cloud")
    remaining = list(answers)

    async def scenario():
        _answering_starts(broker, remaining)
        runner = await _ready_runner(broker)
        dispatch = client_module._CopyInDispatch()
        with pytest.raises(client_module.SandboxBrokerError) as caught:
            await runner.broker.copy_in(runner.sandbox_id, DATA, _dispatch=dispatch)
        assert remaining == [] and not dispatch.settled
        assert dispatch.mutation_possible is poisoned
        # The runner is closed for good by a sandbox that is gone, whatever the copy did.
        gone = client_module.SandboxNotReadyError, client_module.SandboxNotFoundError
        if not isinstance(caught.value, gone):
            remaining.extend(answers)
            with pytest.raises(client_module.SandboxBrokerError):
                await runner.copy_in(DATA)
            assert runner.lifecycle_state == ("poisoned" if poisoned else "reusable")
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("answers", "refused"),
    [
        ([UNANSWERED], False),
        ([UNANSWERED, BUSY], False),
        # The slot's refusal settled the lost attempt, so a later one starts clean.
        ([UNANSWERED, BUSY, 401], True),
    ],
)
def test_a_lost_start_that_is_settled_leaves_the_runner_usable(
    tmp_path: Path, answers: list, refused: bool
) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        _answering_starts(broker, list(answers))
        runner = await _ready_runner(broker)
        if refused:
            with pytest.raises(client_module.SandboxBrokerRefusedError):
                await runner.copy_in(DATA)
        else:
            assert (await runner.copy_in(DATA)).status == "done"
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("answers", "poisoned"),
    [
        (["hang"], True),
        ([UNANSWERED, "hang"], True),
        ([BUSY, "hang"], True),
        # Waiting for a slot, with nothing sent that is still open.
        ([BUSY], False),
        ([UNANSWERED, BUSY], False),
    ],
)
def test_a_cancelled_start_closes_the_runner_only_while_a_request_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: list, poisoned: bool
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    remaining = list(answers)
    if not poisoned:
        monkeypatch.setattr(client_module, "_BUSY_RETRY_PAUSES", (60.0, 60.0))

    async def scenario():
        hanging = _answering_starts(broker, remaining)
        runner = await _ready_runner(broker)
        copying = asyncio.create_task(runner.copy_in(DATA))
        if poisoned:
            await hanging.wait()
        else:
            while remaining:
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.1)
        copying.cancel()
        with pytest.raises(asyncio.CancelledError):
            await copying
        assert runner.lifecycle_state == ("poisoned" if poisoned else "reusable")
        await runner.close()

    asyncio.run(scenario())


class _SlowSource(io.BytesIO):
    """A stream whose reads take a while, and that knows when a thread is in one."""

    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.loop = asyncio.get_running_loop()
        self.started = asyncio.Event()
        self.reading = False

    def read(self, size: int | None = -1) -> bytes:
        self.reading = True
        self.loop.call_soon_threadsafe(self.started.set)
        time.sleep(0.1)
        data = super().read(size)
        self.reading = False
        return data


@pytest.mark.parametrize("step", ["measuring", "uploading", "checking the tree"])
def test_a_cancelled_copy_in_leaves_no_thread_reading_the_source(tmp_path: Path, step: str) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        source = _SlowSource(b"skipped" + DATA)
        source.seek(len(b"skipped"))
        if step == "measuring":
            work = runner.copy_in(source)
        elif step == "uploading":
            work = runner.copy_in(source, size=len(DATA), sha256=DIGEST)
        else:
            work = BrokeredSandboxWorkspace(runner).write_tar_stream(
                source, archive_bytes=len(DATA)
            )
        copying = asyncio.create_task(work)
        await source.started.wait()
        copying.cancel()
        with pytest.raises(asyncio.CancelledError):
            await copying
        assert not source.reading
        if step != "uploading":
            assert source.tell() == len(b"skipped")
        source.seek(len(b"skipped"))
        assert (await runner.copy_in(source)).sha256 == DIGEST
        await runner.close()

    asyncio.run(scenario())


class _Dropped(httpx.AsyncByteStream):
    """A download whose connection resets part-way."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    async def __aiter__(self):
        yield self.data[:600]
        raise httpx.ReadError("reset")


class _WriteOnly:
    def __init__(self) -> None:
        self.data = b""

    def write(self, data: bytes) -> int:
        self.data += data
        return len(data)


def test_a_dropped_download_is_read_again(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    storage = broker._storage
    drops = [0]

    def flaky(request: httpx.Request) -> httpx.Response:
        response = storage(request)
        if request.method == "GET" and drops[0]:
            drops[0] -= 1
            return httpx.Response(200, stream=_Dropped(response.content))
        return response

    broker._storage = flaky

    async def scenario():
        runner = await _ready_runner(broker)
        await runner.copy_in(DATA)
        sink = io.BytesIO(b"kept")
        sink.seek(4)
        drops[0] = 2
        copy = await runner.copy_out(sink, paths=["result"])
        assert sink.getvalue()[:4] == b"kept"
        assert hashlib.sha256(sink.getvalue()[4:]).hexdigest() == copy.sha256
        # A sink that can't be rewound gets one try.
        once = _WriteOnly()
        copy = await runner.copy_out(once, paths=["result"])
        assert len(once.data) == copy.size
        drops[0] = 1
        with pytest.raises(SandboxBrokerUnavailableError, match="download failed"):
            await runner.copy_out(_WriteOnly(), paths=["result"])
        await runner.close()

    asyncio.run(scenario())


# Slots and handovers --------------------------------------------------------------


def test_many_small_copies_wait_for_a_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        upload = runner.broker.upload_staged

        async def slow(transfer, source, *, size):
            await asyncio.sleep(0.01)
            await upload(transfer, source, size=size)

        runner.broker.upload_staged = slow
        await asyncio.gather(
            *(runner.copy_in(_tar({f"file-{index}": b"x"})) for index in range(12))
        )
        assert len(list(_root(broker, runner).glob("file-*"))) == 12
        starts = [path for _method, path in broker.calls if path.endswith("/copies")]
        assert len(starts) > 12  # Some were refused while four were unfinished.
        # A slot that never frees ends the wait, and nothing was started.
        monkeypatch.setattr(client_module, "_BUSY_RETRY_SECONDS", 0.05)
        for index in range(4):
            await runner.broker.start_copy_in(
                runner.sandbox_id, f"open-{index}", size=len(DATA), sha256=DIGEST
            )
        with pytest.raises(SandboxBusyError):
            await runner.copy_in(DATA)
        with pytest.raises(SandboxBusyError):
            await runner.copy_out(io.BytesIO(), paths=["file-0"])
        # A copy started again waits for a slot no longer than its own deadline.
        monkeypatch.setattr(client_module, "_BUSY_RETRY_SECONDS", 60.0)
        open_copies = broker.sandboxes[runner.sandbox_id].copies
        del open_copies["open-3"]
        ends = broker._ends_transient

        def refilled(copy):
            open_copies["open-3"] = dict(open_copies["open-2"])
            return ends(copy)

        broker._ends_transient, broker.transient_copies = refilled, 1
        async with asyncio.timeout(10):
            with pytest.raises(SandboxBusyError):
                await runner.broker.copy_out(runner.sandbox_id, io.BytesIO(), timeout_s=0.2)
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


def test_copies_started_during_a_handover_wait_for_the_new_owner(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        await broker.hand_over(runner.sandbox_id, answers=2)
        assert (await runner.copy_in(DATA)).status == "done"
        await broker.hand_over(runner.sandbox_id, answers=2)
        assert (await runner.copy_out(io.BytesIO(), paths=["result"])).status == "done"
        starts = [path for _method, path in broker.calls if path.endswith("/copies")]
        assert len(starts) == 6 and len(_copy_ids(broker)) == 2
        assert runner.lifecycle_state == "reusable"
        await runner.close()

    asyncio.run(scenario())


# The workspace --------------------------------------------------------------------


def test_a_tree_over_the_sandboxs_limit_names_it_and_sends_nothing(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.staged_copies = {"max_bytes": 64 * 1024, "sandbox_max_bytes": 1024 * 1024}
    tree = _tar({"big.bin": os.urandom(100_000)})

    async def scenario():
        runner = await _ready_runner(broker)
        with pytest.raises(RuntimeError, match=r"staged_copies\.max_bytes\) of 65536 bytes"):
            await BrokeredSandboxWorkspace(runner).write_tar_stream(
                io.BytesIO(tree), archive_bytes=len(tree)
            )
        assert _copy_ids(broker) == []
        await runner.close()
        broker.staged_copies = None
        plain = await _ready_runner(broker)
        workspace = BrokeredSandboxWorkspace(plain)
        with pytest.raises(RuntimeError, match="offers no staged copies"):
            await workspace.write_tar_stream(io.BytesIO(DATA), archive_bytes=len(DATA))
        with pytest.raises(RuntimeError, match="offers no staged copies"):
            await workspace.read_tar_stream(["result"], io.BytesIO())
        await plain.close()

    asyncio.run(scenario())


def test_copy_back_halves_only_what_the_sandboxs_limit_refuses(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.staged_copies = {"max_bytes": 128 * 1024, "sandbox_max_bytes": 8 * 1024 * 1024}
    names = [f"part-{index}.bin" for index in range(10)]
    files = {name: bytes([index]) * 50_000 for index, name in enumerate(names)}

    async def scenario():
        runner = await _ready_runner(broker)
        data = _root(broker, runner) / "data"
        data.mkdir()
        for name, content in files.items():
            (data / name).write_bytes(content)
        workspace = BrokeredSandboxWorkspace(runner, cwd="data")
        sink = io.BytesIO()
        result = await workspace.read_tar_stream(names, sink)
        assert result.archive_bytes == len(sink.getvalue())
        with tarfile.open(fileobj=io.BytesIO(sink.getvalue()), mode="r:") as archive:
            members = {member.name: archive.extractfile(member).read() for member in archive}
        assert members == files
        copies = broker.sandboxes[runner.sandbox_id].copies.values()
        assert [len(copy["paths"]) for copy in copies] == [10, 5, 2, 3, 1, 2, 5, 2, 3, 1, 2]
        (data / "huge.bin").write_bytes(b"x" * 200_000)
        with pytest.raises(RuntimeError, match=r"staged copies allow .*: huge\.bin$"):
            await workspace.read_tar_stream([names[0], "huge.bin"], io.BytesIO())
        with pytest.raises(FileNotFoundError, match="gone"):
            await workspace.read_tar_stream(["gone"], io.BytesIO())
        await runner.close()

    asyncio.run(scenario())


def test_copy_back_reserves_staging_for_its_spool(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    names = tuple(f"part-{index}.bin" for index in range(20))
    archive = tar_archive_size_bound(20 * 50_000, names)

    async def scenario():
        runner = await _ready_runner(broker)
        for name in names:
            (_root(broker, runner) / name).write_bytes(b"x" * 50_000)

        async def bind(name: str, capacity: SyncBindingStagingCapacity) -> Path:
            target = tmp_path / name
            target.mkdir()
            binding = SyncBinding(
                target_workspace=LocalWorkspace(target, workspace_id=name),
                clean_target="never",
                staging_capacity=capacity,
            )
            bound = await binding.bind(BrokeredSandboxWorkspace(runner), None, session_id=name)
            await binding.finalize(bound, outcome="interrupted")
            return target

        # Room for the archive, but not for the batch's spool beside it.
        short = SyncBindingStagingCapacity(max_concurrency=1, max_staged_bytes=2 * archive - 1)
        with pytest.raises(SyncBindingStagingCapacityError, match=f"required={2 * archive}"):
            await bind("short", short)
        assert _copy_ids(broker) == [] and short.snapshot().staged_bytes == 0
        enough = SyncBindingStagingCapacity(max_concurrency=1, max_staged_bytes=2 * archive)
        target = await bind("enough", enough)
        assert sorted(path.name for path in target.iterdir()) == sorted(names)
        snapshot = enough.snapshot()
        assert (snapshot.peak_staged_bytes, snapshot.staged_bytes) == (2 * archive, 0)
        await runner.close()

    asyncio.run(scenario())


def test_a_copy_back_spool_stays_within_the_whole_archives_bound(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    names = tuple(f"{index}.bin" for index in range(40))

    async def scenario():
        runner = await _ready_runner(broker)
        # In the sandbox a long cwd leads every name, so its tar is larger than the one made.
        cwd = "/".join(["d" * 200] * 17)
        folder = _root(broker, runner) / cwd
        folder.mkdir(parents=True)
        for name in names:
            (folder / name).write_bytes(b"x" * 512)
        workspace = BrokeredSandboxWorkspace(runner, cwd=cwd)
        bound = tar_archive_size_bound(40 * 512, names)
        held: list[int] = []
        copy_out = runner.copy_out

        async def watched(sink, *, max_bytes, paths):
            try:
                return await copy_out(sink, max_bytes=max_bytes, paths=paths)
            finally:
                held.append(sink.tell())

        runner.copy_out = watched
        sink = io.BytesIO()
        await workspace.read_tar_stream(names, sink, max_total_bytes=40 * 512)
        with tarfile.open(fileobj=io.BytesIO(sink.getvalue()), mode="r:") as archive:
            assert sorted(archive.getnames()) == sorted(names)
        assert len(held) > 1 and 0 < max(held) <= bound
        # An explicit archive limit bounds the spool too, and says so for one file.
        (folder / "large.bin").write_bytes(b"x" * 100_000)
        held.clear()
        with pytest.raises(RuntimeError, match="archive limit of 50000 bytes: large.bin"):
            await workspace.read_tar_stream(
                [names[0], "large.bin"], io.BytesIO(), max_archive_bytes=50_000
            )
        assert max(held) <= 50_000
        await runner.close()

    asyncio.run(scenario())


def test_copy_back_batches_fit_one_process_argument() -> None:
    many = tuple(f"f{index}" for index in range(2_500))
    batches = runner_module._copy_back_batches(many, prefix="")
    assert [len(batch) for batch in batches] == [1_000, 1_000, 500]
    # A character outside ASCII is escaped, so it costs several times its length.
    wide = tuple(f"{index:04}-" + "\N{SNOWMAN}" * 200 for index in range(300))
    batches = runner_module._copy_back_batches(wide, prefix="pkg/")
    assert tuple(path for batch in batches for path in batch) == wide
    sizes = [len(json.dumps(["pkg/" + path for path in batch])) for batch in batches]
    limit = runner_module.MAX_COMMAND_ARGUMENT_BYTES
    assert max(sizes) <= limit
    # Each batch but the last is full: another path would not fit.
    assert min(sizes[:-1]) > limit - 2 * len(json.dumps("pkg/" + wide[0]))


@pytest.mark.parametrize("cancel", [False, True])
def test_copy_back_leaves_no_thread_writing_when_it_returns(tmp_path: Path, cancel: bool) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        # Larger than tarfile's buffer, so the thread writes while it copies.
        (_root(broker, runner) / "result").write_bytes(b"x" * 1024 * 1024)
        loop = asyncio.get_running_loop()
        writing = asyncio.Event()
        finished: list[bool] = []

        class _Slow(io.BytesIO):
            def write(self, data) -> int:
                if not finished:
                    loop.call_soon_threadsafe(writing.set)
                    time.sleep(0.1)
                    finished.append(True)
                return super().write(data)

        reading = asyncio.create_task(
            BrokeredSandboxWorkspace(runner).read_tar_stream(["result"], _Slow())
        )
        await writing.wait()
        if cancel:
            reading.cancel()
            with pytest.raises(asyncio.CancelledError):
                await reading
        else:
            await reading
        assert finished == [True]
        await runner.close()

    asyncio.run(scenario())


def test_an_unchanged_tree_is_sent_as_the_same_bytes(tmp_path: Path) -> None:
    # The broker keeps an archive it extracted and starts a later copy of the same size
    # and SHA-256 from it, so what surrounds the content must not change the archive.
    broker = FakeBroker(tmp_path / "cloud")
    source = _project(tmp_path)
    for index in range(20):
        (source / f"module_{index}.py").write_text(f"x = {index}\n")
    other = tmp_path / "checkout-again"
    other.mkdir()
    for path in sorted(source.iterdir(), reverse=True):
        again = other / path.name
        again.write_bytes(path.read_bytes())
        again.chmod(path.stat().st_mode)
        os.utime(again, (1_000_000, 1_000_000))

    async def session(root: Path) -> None:
        workspace = LocalWorkspace(root, workspace_id="project")
        result = await _factory(broker, root, source_workspace=workspace).create(_request())
        bound = await _bind(result)
        await result.environment.binding.finalize(bound, outcome="interrupted")

    asyncio.run(session(source))
    asyncio.run(session(other))
    first, second = _uploads(broker)
    assert first.content == second.content


# The tree compressed --------------------------------------------------------------


def _tree(files: dict[str, tuple[bytes, int]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        for name, (content, mode) in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(content), mode
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _noise(size: int) -> bytes:
    """Bytes that don't compress, the same ones each time."""

    return random.Random(size).randbytes(size)


# Several of the compressor's blocks, part of it hard to compress.
FILES = {
    "run.sh": (b"#!/bin/sh\n", 0o755),
    "text.txt": (b"".join(b"line %d\n" % index for index in range(300_000)), 0o644),
    "data.bin": (_noise(700_000), 0o644),
}
TREE = _tree(FILES)


@pytest.mark.parametrize("seekable", [True, False])
def test_a_tree_goes_in_as_a_gzip_tar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seekable: bool
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    spools: list[bool] = []
    temporary_file = runner_module.tempfile.TemporaryFile

    def counted(*args, **kwargs):
        spools.append(True)
        return temporary_file(*args, **kwargs)

    monkeypatch.setattr(runner_module.tempfile, "TemporaryFile", counted)

    async def scenario():
        runner = await _ready_runner(broker)
        source = io.BytesIO(b"skipped" + TREE)
        source.seek(len(b"skipped"))
        if not seekable:
            source = io.BufferedReader(_Unseekable(TREE))
        await BrokeredSandboxWorkspace(runner).write_tar_stream(source, archive_bytes=len(TREE))
        # Nothing is kept on the host beside a source that can be read again.
        assert len(spools) == (0 if seekable else 1)
        if seekable:
            assert source.tell() == len(b"skipped")
        root = _root(broker, runner)
        for name, (content, mode) in FILES.items():
            assert (root / name).read_bytes() == content
            assert (root / name).stat().st_mode & 0o777 == mode
        await runner.close()

    asyncio.run(scenario())
    (upload,) = _uploads(broker)
    assert len(upload.content) < len(TREE) and gzip.decompress(upload.content) == TREE
    # The header has no name and no time.
    assert upload.content[:8] == b"\x1f\x8b\x08\x00\x00\x00\x00\x00"


class _Uneven(io.BytesIO):
    """Returns less than it was asked for, as a pipe may."""

    def read(self, size: int | None = -1) -> bytes:
        return super().read(7_001 if size is None or size < 0 else min(size, 7_001))


def test_a_tree_is_sent_as_the_same_bytes_each_time(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        workspace = BrokeredSandboxWorkspace(runner)
        for source in (io.BytesIO(TREE), _Uneven(TREE)):
            await workspace.write_tar_stream(source, archive_bytes=len(TREE))
        # A copy started again is compressed from its start again.
        broker.transient_copies = 2
        await workspace.write_tar_stream(io.BytesIO(TREE), archive_bytes=len(TREE))
        await runner.close()

    asyncio.run(scenario())
    (sandbox,) = broker.sandboxes.values()
    copies = sandbox.copies.values()
    assert [copy["status"] for copy in copies] == ["done", "done", "failed", "failed", "done"]
    assert len({(copy["bytes"], copy["sha256"]) for copy in copies}) == 1
    uploads = [request.content for request in _uploads(broker)]
    assert len(uploads) == 5 and len(set(uploads)) == 1
    assert len(uploads[0]) < len(TREE) and gzip.decompress(uploads[0]) == TREE


def test_a_tree_that_gzip_makes_no_smaller_goes_plain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    # Large enough that gzip's framing of the noise outweighs what the tar's padding saves.
    data = _tree({"data.bin": (_noise(64 * 1024 * 1024), 0o644)})
    compressed: list[int] = []
    finish = runner_module._GzipMeasure.finish

    def finishing(measure):
        finish(measure)
        compressed.append(measure.size)

    monkeypatch.setattr(runner_module._GzipMeasure, "finish", finishing)

    async def scenario():
        runner = await _ready_runner(broker)
        source = io.BytesIO(data)
        await BrokeredSandboxWorkspace(runner).write_tar_stream(source, archive_bytes=len(data))
        assert source.tell() == 0
        await runner.close()

    asyncio.run(scenario())
    assert compressed[0] >= len(data)
    (upload,) = _uploads(broker)
    assert upload.content == data


def test_a_sandboxs_limit_applies_to_what_is_sent(tmp_path: Path) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    broker.staged_copies = {"max_bytes": 64 * 1024, "sandbox_max_bytes": 1024 * 1024}
    fits = _tree({"zeros": (bytes(1024 * 1024), 0o644)})

    async def scenario():
        runner = await _ready_runner(broker)
        workspace = BrokeredSandboxWorkspace(runner)
        await workspace.write_tar_stream(io.BytesIO(fits), archive_bytes=len(fits))
        assert (_root(broker, runner) / "zeros").stat().st_size == 1024 * 1024
        with pytest.raises(RuntimeError, match=rf"gzip, {len(TREE)} uncompressed.* of 65536 "):
            await workspace.write_tar_stream(io.BytesIO(TREE), archive_bytes=len(TREE))
        assert len(_copy_ids(broker)) == 1
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("same size", "copy_digest_mismatch"),
        ("compresses less", "changed while it was being copied in"),
        ("compresses more", "changed while it was being copied in"),
        ("shorter", "did not match its declared size"),
    ],
)
def test_a_tree_that_changes_between_the_passes_is_not_extracted(
    tmp_path: Path, change: str, message: str
) -> None:
    broker = FakeBroker(tmp_path / "cloud")
    size = len(FILES["text.txt"][0])
    if change == "same size":
        # One bit of the noise, which gzip stores as it is.
        at = TREE.index(FILES["data.bin"][0]) + 350_000
        changed = TREE[:at] + bytes([TREE[at] ^ 1]) + TREE[at + 1 :]
    elif change == "compresses less":
        changed = _tree({**FILES, "text.txt": (_noise(size), 0o644)})
    elif change == "compresses more":
        changed = _tree({**FILES, "text.txt": (bytes(size), 0o644)})
    else:
        changed = TREE[: len(TREE) // 2]
    assert change == "shorter" or len(changed) == len(TREE)

    async def scenario():
        runner = await _ready_runner(broker)
        source = io.BytesIO(TREE)
        start = runner.broker.start_copy_in

        async def changing(*args, **kwargs):
            source.seek(0)
            source.truncate()
            source.write(changed)
            source.seek(0)
            return await start(*args, **kwargs)

        runner.broker.start_copy_in = changing
        with pytest.raises(RuntimeError, match=message):
            await BrokeredSandboxWorkspace(runner).write_tar_stream(source, archive_bytes=len(TREE))
        assert source.tell() == 0
        assert list(_root(broker, runner).iterdir()) == []
        assert runner.lifecycle_state == "reusable" and await _still_runs(runner)
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("step", ["checking", "uploading"])
def test_a_cancelled_tree_leaves_no_thread_reading_it(tmp_path: Path, step: str) -> None:
    broker = FakeBroker(tmp_path / "cloud")

    async def scenario():
        runner = await _ready_runner(broker)
        source = _SlowSource(DATA)
        started = asyncio.Event()
        start = runner.broker.start_copy_in

        async def starting(*args, **kwargs):
            copy = await start(*args, **kwargs)
            source.started.clear()
            started.set()
            return copy

        runner.broker.start_copy_in = starting
        copying = asyncio.create_task(
            BrokeredSandboxWorkspace(runner).write_tar_stream(source, archive_bytes=len(DATA))
        )
        if step == "uploading":
            await started.wait()
        await source.started.wait()
        assert source.reading
        copying.cancel()
        with pytest.raises(asyncio.CancelledError):
            await copying
        assert len(_copy_ids(broker)) == (1 if step == "uploading" else 0)
        assert not source.reading and source.tell() == 0
        assert runner.lifecycle_state == "reusable"
        await runner.close()

    asyncio.run(scenario())


def test_a_compressed_source_is_only_read_from_its_start() -> None:
    measure = runner_module._GzipMeasure()
    measure.write(TREE)
    measure.finish()
    reader = runner_module._GzipReader(io.BytesIO(TREE), len(TREE), gzip_bytes=measure.size)
    whole = reader.read()
    assert (len(whole), reader.tell(), reader.read(1)) == (measure.size, measure.size, b"")
    assert hashlib.sha256(whole).hexdigest() == measure.hexdigest()
    with pytest.raises(io.UnsupportedOperation):
        reader.seek(5)
    assert reader.seek(0) == 0 and reader.read(100) == whole[:100]
    assert reader.seek(0) == 0 and b"".join(iter(lambda: reader.read(9_999), b"")) == whole
