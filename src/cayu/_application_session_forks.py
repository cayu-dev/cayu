"""``CayuApp`` entrance that compares the forks of one source session."""

from __future__ import annotations

from typing import TYPE_CHECKING

from cayu._validation import require_clean_nonblank
from cayu.runtime.application_lifecycle import _tracked_entrance
from cayu.sessions.fork_comparison import SessionForkComparison, compare_session_forks

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.budgets.pricing import PriceBook


class SessionForkEntrances:
    @_tracked_entrance
    async def compare_session_forks(
        self: CayuApp,
        source_session_id: str,
        *,
        pricing: PriceBook | None = None,
        limit: int = 50,
    ) -> SessionForkComparison:
        """Compare the direct forks of one source session from its durable records.

        Each row holds a fork's status, fork point, workspace lineage, its own usage and
        cost (priced with ``pricing`` when given), the workspace paths its tool calls
        were recorded changing, and the verifier decisions of its verified tasks from the
        application's task store; see `cayu.sessions.compare_session_forks`. Session ids
        are taken and returned as public aliases, and reads go through the application's
        session store, so its access rules apply.
        """

        source_session_id = await self._resolve_public_session_id(
            require_clean_nonblank(source_session_id, "source_session_id")
        )
        comparison = await compare_session_forks(
            self.session_store,
            source_session_id,
            pricing=pricing,
            limit=limit,
            task_store=self.task_store,
        )
        return comparison.with_session_ids(self.project_session_id_for_exposure)
