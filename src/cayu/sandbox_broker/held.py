"""A brokered sandbox its caller holds, outside any session."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

from cayu._task_wait import join_tasks, retained_task_failure
from cayu.sandbox_broker.client import (
    SandboxBrokerClient,
    SandboxEgressMode,
    SandboxNotFoundError,
    SandboxProvenance,
)
from cayu.sandbox_broker.coding import (
    DEFAULT_IMAGE,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_READY_TIMEOUT_SECONDS,
)
from cayu.sandbox_broker.lease import SandboxLeaseKeeper
from cayu.sandbox_broker.runner import BrokeredSandboxRunner

_LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def open_brokered_sandbox(
    client: SandboxBrokerClient,
    *,
    egress_mode: SandboxEgressMode,
    egress_hosts: Sequence[str] | None = None,
    git_repositories: Sequence[str] | None = None,
    npm_packages: Sequence[str] | None = None,
    image: str = DEFAULT_IMAGE,
    labels: Mapping[str, str] | None = None,
    provenance: SandboxProvenance | None = None,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    renew_every_s: float | None = None,
    queue_seconds: int = 0,
    keep_free: int = 0,
    memory_mib: int | None = None,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_SECONDS,
) -> AsyncIterator[BrokeredSandboxRunner]:
    """Create a sandbox, wait for it, and yield its runner with the lease kept.

    The sandbox is destroyed when the block ends, however it ends, and when it never got
    ready. A ``detach()`` in the block leaves it to whoever takes it over. The client's
    refusals (``SandboxQuotaExceededError``, ``SandboxPlacesKeptFreeError`` and the rest)
    pass through unchanged. The arguments are ``SandboxBrokerClient.create``'s;
    ``ready_timeout_s`` counts from the end of ``queue_seconds``. ``client`` stays open.

    A sandbox that can't be destroyed is logged, not raised, so it doesn't replace what
    the block did: its lease is no longer renewed, and the broker destroys it at its end.
    """

    creating = asyncio.ensure_future(
        client.create(
            # Fresh for each sandbox: the key only makes this create's retries idempotent.
            idempotency_key=f"cayu-held-{secrets.token_hex(16)}",
            image=image,
            egress_mode=egress_mode,
            egress_hosts=egress_hosts,
            git_repositories=git_repositories,
            npm_packages=npm_packages,
            lease_seconds=lease_seconds,
            labels=labels,
            provenance=provenance,
            queue_seconds=queue_seconds,
            keep_free=keep_free,
            memory_mib=memory_mib,
        )
    )
    try:
        # A cancelled caller waits for the answer: the broker may already have the sandbox,
        # and only the answer names it.
        await join_tasks((creating,))
    except asyncio.CancelledError as cancellation:
        if not creating.cancelled() and creating.exception() is None:
            sandbox_id = creating.result().id
            await _end(sandbox_id, client.destroy(sandbox_id), leaving=cancellation)
        raise
    created = creating.result()
    runner: BrokeredSandboxRunner | None = None
    leaving: BaseException | None = None
    try:
        sandbox = await client.wait_until_ready(
            created.id, timeout_s=queue_seconds + ready_timeout_s
        )
        keeper = SandboxLeaseKeeper(
            client, sandbox, lease_seconds=lease_seconds, renew_every_s=renew_every_s
        )
        runner = BrokeredSandboxRunner(client, sandbox, lease_keeper=keeper.start())
        yield runner
    except BaseException as error:
        leaving = error
        raise
    finally:
        await _end(
            created.id,
            client.destroy(created.id) if runner is None else runner.close(),
            leaving=leaving,
        )


async def _end(
    sandbox_id: str, teardown: Coroutine[Any, Any, object], *, leaving: BaseException | None
) -> None:
    """Finish ``teardown`` even when the caller is cancelled meanwhile; log its failure."""

    task = asyncio.ensure_future(teardown)
    try:
        await join_tasks((task,), leaving=leaving)
    finally:
        failure = retained_task_failure(task)
        if failure is not None and not isinstance(failure, SandboxNotFoundError):
            _LOGGER.warning(
                "Destroying brokered sandbox %s failed (%s); its lease will lapse.",
                sandbox_id,
                type(failure).__name__,
            )
