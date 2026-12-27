"""PostgreSQL collaboration identity store with scope-ordered transactions."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from cayu.collaboration._ownership import _MutationOwners
from cayu.collaboration.base import CollaborationStore
from cayu.collaboration.participants import (
    CollaborationBootstrap,
    CollaborationInitialization,
    CollaborationUnavailable,
)
from cayu.storage._collaboration_repository import _SQLRepository
from cayu.storage._external_content_schema import EXTERNAL_CONTENT_REVISION
from cayu.storage._postgres_base import _PostgresStoreBase
from cayu.vaults.redaction import SecretRedactor


class PostgresCollaborationStore(_PostgresStoreBase, CollaborationStore):
    request_contract_version = 2
    planning_contract_version = 1

    _min_required_revision = EXTERNAL_CONTENT_REVISION

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._owners = _MutationOwners()

    async def initialize(
        self, binding: CollaborationBootstrap, *, redactor: SecretRedactor
    ) -> CollaborationInitialization:
        if not self._schema_ready:
            # Opening the store, which may create its schema, isn't an operation with an
            # outcome to read back, so the time a caller waits for one doesn't start yet.
            # It is owned like one: a cancelled caller leaves it running, and close waits.
            await self._owners.run(
                self._ensure_ready,
                key=("open",),
                expectation=b"open",
                redactor=redactor,
                wait_for_settlement=True,
            )
        return await super().initialize(binding, redactor=redactor)

    @asynccontextmanager
    async def _transaction(self, scope: str, *, write: bool):
        if self._owners.closed and asyncio.current_task() not in self._owners.pending:
            raise CollaborationUnavailable("Collaboration store is closing.")
        await self._ensure_ready()
        async with self._connection() as connection:
            # Reads use the same scope lock: a receipt and its linkage must be
            # reconstructed from one authoritative view, not mixed commits.
            await connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 1761))", (scope,)
            )
            yield _SQLRepository(connection, scope, postgres=True)

    async def close(self) -> None:
        await self._owners.drain()
        await super().close()
