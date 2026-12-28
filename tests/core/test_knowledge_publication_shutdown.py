from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cayu.knowledge._publication import RetainedKnowledgePublicationOwner

_SHUTDOWN_PROGRAM = r"""
import faulthandler
import os
import sys
import threading
import time

MODE = sys.argv[1]
SETTLES_WITHIN_GRACE = sys.argv[2] == "settles"
# A close that settles ends with the publication, so its grace only has to be out of a
# busy machine's reach, and so has the wait for the publication's start.
GRACE_SECONDS = 30 if SETTLES_WITHIN_GRACE else 0.01
STARTED_WAIT_SECONDS = 30
TOOL_CLOSE_SECONDS = 1
STOPPED_WAIT_SECONDS = 1
# The longest a correct run can leave the process off the CPU: every wait it
# declares, run to its timeout back to back. The server modes add theirs once
# the server's lifecycle config exists. Load slows CPU work but does not stop
# it, so only a hang (a wait nothing ends, a thread join) goes this long with
# no thread but the watchdog running at all.
IDLE_ALLOWANCE_SECONDS = STARTED_WAIT_SECONDS + GRACE_SECONDS + STOPPED_WAIT_SECONDS
PHASE = "interpreter start and imports"
# Each reading below is off by at most its clock's resolution.
CLOCK_ERROR_SECONDS = 2 * (
    time.get_clock_info("process_time").resolution
    + time.get_clock_info("thread_time").resolution
)


def cpu_used_by_other_threads():
    # The process clock minus the watchdog's own, read on either side of it,
    # bounds the CPU every other thread has used; both clocks are portable.
    before = time.thread_time()
    process = time.process_time()
    after = time.thread_time()
    return process - after, process - before


def watch_progress():
    _, last_high = cpu_used_by_other_threads()
    while True:
        time.sleep(IDLE_ALLOWANCE_SECONDS)
        low, high = cpu_used_by_other_threads()
        if low - last_high <= CLOCK_ERROR_SECONDS:
            print(
                f"no thread ran for over {IDLE_ALLOWANCE_SECONDS}s during: {PHASE}",
                file=sys.stderr,
                flush=True,
            )
            faulthandler.dump_traceback(all_threads=True)
            os._exit(3)
        last_high = high


threading.Thread(target=watch_progress, daemon=True).start()

import asyncio
from contextlib import suppress
from datetime import UTC, datetime

from cayu import AgentSpec, CayuApp, ToolContext
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.knowledge.curator import KnowledgeCurator, KnowledgeCuratorConfig, LearningBatch, LearningCandidate, LearningDecision, LearningSignal, LearningSourceReference, LearningVerdict
from cayu.tools import RememberKnowledgeTool
from cayu.server import DashboardConfig, ServerConfig, ServerLifecycleConfig, create_server


PHASE = "setup"
STALLS_RECONCILIATION = MODE.endswith("-reconciliation")
SCOPE = KnowledgeAccessScope.privileged()


def arm_shutdown_bound(seconds):
    # Time from the shutdown request to the event loop's close, on this
    # process's own clock: interpreter start, imports and setup before it, and
    # interpreter teardown after it, are not what the bound is about. The
    # allowance is the sum of the timeouts of every wait after the request; a
    # correct close has stopped the publication before the stopped wait, so
    # that wait's second is left for scheduling. On an overrun, faulthandler
    # prints every thread's stack and exits non-zero.
    global PHASE
    PHASE = "shutdown"
    faulthandler.dump_traceback_later(seconds, exit=True)


class StalledStore(InMemoryKnowledgeStore):
    def __init__(self):
        super().__init__(access_scope=SCOPE)
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.stopped = asyncio.Event()
        self.publication_returned = False

    async def load_entry_publication_receipt(self, operation_id, *, access_scope=None):
        if STALLS_RECONCILIATION and self.publication_returned and not self.release.is_set():
            self.started.set()
            try:
                await self.release.wait()
            finally:
                self.stopped.set()
        return await super().load_entry_publication_receipt(
            operation_id,
            access_scope=access_scope,
        )

    async def publish_entry_revision(
        self,
        entry,
        chunks,
        *,
        evidence=None,
        access_scope=None,
        operation_id,
        expected_revision=None,
        activation_authority=None,
    ):
        if STALLS_RECONCILIATION:
            receipt = await super().publish_entry_revision(
                entry,
                chunks,
                evidence=evidence,
                access_scope=access_scope,
                operation_id=operation_id,
                expected_revision=expected_revision,
                activation_authority=activation_authority,
            )
            self.publication_returned = True
            return receipt
        self.started.set()
        try:
            await self.release.wait()
            return await super().publish_entry_revision(
                entry,
                chunks,
                evidence=evidence,
                access_scope=access_scope,
                operation_id=operation_id,
                expected_revision=expected_revision,
                activation_authority=activation_authority,
            )
        finally:
            self.stopped.set()


class Generator:
    async def generate_candidates(self, batch):
        return [
            LearningCandidate(
                proposal_key="shutdown-proposal",
                text="Run migrations before service startup.",
                kind="procedure",
                signal_ids=("shutdown-signal",),
            )
        ]


class Evaluator:
    async def evaluate_candidate(self, candidate, signals):
        return LearningDecision(
            verdict=LearningVerdict.ACCEPTED,
            code="supported",
            notes="The evidence supports this procedure.",
            confidence=0.95,
        )


def batch():
    source = LearningSourceReference(
        source_type="session",
        source_id="shutdown-session",
        source_hash="sha256:shutdown-source",
        locator={"event_id": "shutdown-event"},
    )
    signal = LearningSignal(
        id="shutdown-signal",
        deduplication_key="shutdown-deduplication",
        kind="deployment_failure",
        scope="project:cayu",
        summary="The service started before its migration completed.",
        source_references=(source,),
        occurred_at=datetime(2026, 8, 24, tzinfo=UTC),
    )
    return LearningBatch(id="shutdown-batch", signals=(signal,))


async def cancel_after_dispatch(invocation, store):
    await asyncio.wait_for(store.started.wait(), timeout=STARTED_WAIT_SECONDS)
    invocation.cancel("caller left after durable dispatch")
    with suppress(asyncio.CancelledError):
        await invocation
    if SETTLES_WITHIN_GRACE:
        asyncio.get_running_loop().call_later(0.01, store.release.set)


async def run_remember(*, server_lifecycle):
    global IDLE_ALLOWANCE_SECONDS
    store = StalledStore()
    tool = RememberKnowledgeTool()
    context = ToolContext(
        session_id="shutdown-session",
        idempotency_key="shutdown-operation",
        knowledge_store=store,
    )
    if server_lifecycle:
        lifecycle = ServerLifecycleConfig(
            knowledge_publication_shutdown_grace_seconds=GRACE_SECONDS
        )
        IDLE_ALLOWANCE_SECONDS += (
            lifecycle.event_side_effect_startup_timeout_seconds
            + lifecycle.interruption_shutdown_grace_seconds
            + TOOL_CLOSE_SECONDS
        )
        app = CayuApp(enable_logging=False)
        app.register_agent(AgentSpec(name="assistant", model="fake"), tools=[tool])
        server = create_server(
            app,
            config=ServerConfig.local_development(
                dashboard=DashboardConfig(enabled=False),
                lifecycle=lifecycle,
            ),
        )
        async with server.router.lifespan_context(server):
            invocation = asyncio.create_task(
                tool.run(context, {"text": "shutdown-secret-material"})
            )
            await cancel_after_dispatch(invocation, store)
            # The server documents its shutdown deadline as the interruption
            # grace plus the knowledge publication grace; then the explicit
            # tool close and the stopped wait below.
            arm_shutdown_bound(
                lifecycle.interruption_shutdown_grace_seconds
                + lifecycle.knowledge_publication_shutdown_grace_seconds
                + TOOL_CLOSE_SECONDS
                + STOPPED_WAIT_SECONDS
            )
        drained = await tool.aclose(timeout_s=TOOL_CLOSE_SECONDS)
    else:
        invocation = asyncio.create_task(
            tool.run(context, {"text": "shutdown-secret-material"})
        )
        await cancel_after_dispatch(invocation, store)
        arm_shutdown_bound(GRACE_SECONDS + STOPPED_WAIT_SECONDS)
        drained = await tool.aclose(timeout_s=GRACE_SECONDS)
    await asyncio.wait_for(store.stopped.wait(), timeout=STOPPED_WAIT_SECONDS)
    while tool._publication_owner or tool._read_operations:
        await asyncio.sleep(0)
    assert drained is SETTLES_WITHIN_GRACE


async def run_curator():
    store = StalledStore()
    curator = KnowledgeCurator(
        store,
        candidate_generator=Generator(),
        evaluator=Evaluator(),
        config=KnowledgeCuratorConfig(
            candidate_generator_identity="shutdown.generator.v1",
            evaluator_identity="shutdown.evaluator.v1",
            namespace="project:cayu",
            labels={"project": "cayu"},
        ),
    )
    invocation = asyncio.create_task(curator.curate(batch()))
    await cancel_after_dispatch(invocation, store)
    arm_shutdown_bound(GRACE_SECONDS + STOPPED_WAIT_SECONDS)
    drained = await curator.aclose(timeout_s=GRACE_SECONDS)
    await asyncio.wait_for(store.stopped.wait(), timeout=STOPPED_WAIT_SECONDS)
    while curator._publication_owner:
        await asyncio.sleep(0)
    assert drained is SETTLES_WITHIN_GRACE


if MODE in {"sdk-remember", "sdk-remember-reconciliation"}:
    asyncio.run(run_remember(server_lifecycle=False))
elif MODE == "sdk-curator":
    asyncio.run(run_curator())
elif MODE in {"server-remember", "server-remember-reconciliation"}:
    asyncio.run(run_remember(server_lifecycle=True))
else:
    raise AssertionError(f"unknown mode: {MODE}")
faulthandler.cancel_dump_traceback_later()
PHASE = "interpreter exit"
"""


@pytest.mark.parametrize(
    ("mode", "settlement"),
    [
        ("sdk-remember", "stalled"),
        ("sdk-remember", "settles"),
        ("sdk-curator", "stalled"),
        ("sdk-curator", "settles"),
        ("server-remember", "stalled"),
        ("server-remember", "settles"),
        ("sdk-remember-reconciliation", "stalled"),
        ("sdk-remember-reconciliation", "settles"),
        ("server-remember-reconciliation", "stalled"),
        ("server-remember-reconciliation", "settles"),
    ],
)
@pytest.mark.process
def test_retained_publication_shutdown_has_a_real_process_bound(
    mode: str,
    settlement: str,
) -> None:
    repository = Path(__file__).resolve().parents[2]
    environment = {
        **os.environ,
        "PYTHONPATH": str(repository / "src"),
        "PYTHONASYNCIODEBUG": "1",
    }

    completed = subprocess.run(
        [sys.executable, "-c", _SHUTDOWN_PROGRAM, mode, settlement],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        # No wall-clock limit here: the child bounds its own shutdown, from
        # the request to the event loop's close (see arm_shutdown_bound), and
        # fails with every stack when it stops making progress
        # (see watch_progress).
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Task was destroyed but it is pending" not in completed.stderr
    assert "exception was never retrieved" not in completed.stderr
    assert "shutdown-secret-material" not in completed.stderr


def test_close_caller_cancellation_does_not_cancel_the_shared_drain() -> None:
    async def run() -> tuple[bool, str]:
        owner = RetainedKnowledgePublicationOwner[str](max_publications=1)
        started = asyncio.Event()
        release = asyncio.Event()

        async def publication() -> str:
            started.set()
            await release.wait()
            return "published"

        invocation = asyncio.create_task(owner.run("operation", "fingerprint", publication))
        await asyncio.wait_for(started.wait(), timeout=10)

        close_caller = asyncio.create_task(owner.aclose(timeout_s=1))
        await asyncio.sleep(0)
        close_caller.cancel("shutdown caller left")
        with pytest.raises(asyncio.CancelledError, match="shutdown caller left"):
            await close_caller

        release.set()
        publication_result = await invocation
        return await owner.aclose(timeout_s=0.01), publication_result.value

    drained, value = asyncio.run(run())

    assert drained is True
    assert value == "published"
