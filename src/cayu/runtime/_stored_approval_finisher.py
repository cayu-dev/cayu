"""Finish the decisions that lost processes left, once each and the oldest first.

Each runs in a task of its own and waits for no other one, so an access rule, an
environment, a tool or a model that takes long or hangs holds up nothing else.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

from cayu.approvals.tools import ToolApprovalFinishRefused
from cayu.environments._workspace_claiming import WorkspaceInUse
from cayu.runtime._session_drives import drive_session
from cayu.runtime._stored_approval import LeftToOthers
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed, ReleaseDraining
from cayu.sessions._completion_finalization import owed_marker
from cayu.sessions._decided_approvals import DecidedApproval
from cayu.sessions.records import SessionStatus, SessionStatusConflict
from cayu.sessions.recovery import SessionExecutionInProgress, SessionOwesFiles

if TYPE_CHECKING:
    from cayu.applications import CayuApp

logger = logging.getLogger(__name__)


class StoredApprovalFinisher:
    def __init__(self, app: CayuApp) -> None:
        self._app = app
        # One try for each run of a session: what refuses it here refuses it again.
        self._tried: set[tuple[str, int, str]] = set()
        # Those whose files could not be saved. Each attempt to save them is a new run, here
        # or in another process, so the run alone doesn't say that something has changed.
        self._owed: set[tuple[str, str]] = set()
        self._mine: set[asyncio.Task[None]] = set()
        self._listed = True

    async def list_for_startup(self) -> list[DecidedApproval]:
        """Read the store once at startup; mark unsupported stores as unlisted."""

        try:
            return await self._app._runtime_session_store.list_decided_approvals()
        except NotImplementedError:
            # Not half of them either: a pass meets only those whose sessions it reads.
            self._listed = False
            logger.info("The session store can't list decided approvals; none is finished here.")
            return []

    async def read_store(self, *, only_interrupted: bool = False) -> None:
        found = await self.list_for_startup()
        if not self._listed:
            return
        if only_interrupted:
            found = [
                decided
                for decided in found
                if decided.session_status in (None, SessionStatus.INTERRUPTED)
                and not decided.has_pending_interrupt
            ]
        self.offer(found)

    def offer(self, found: Iterable[DecidedApproval]) -> None:
        """Take on the decisions this process hasn't tried and can run."""

        if not self._listed:
            return
        agents = self._app._agent_registry.registrations
        for decided in sorted(found):
            key = (decided.session_id, decided.run_epoch, decided.approval_id)
            if key in self._tried or decided.agent_name not in agents:
                continue
            self._tried.add(key)
            # Closing the application waits for it, and then cuts it off.
            run = drive_session(
                self._app,
                self._finish(decided),
                whole=True,
                name="cayu-stored-approval-finish",
            )
            self._mine.add(run)
            run.add_done_callback(self._mine.discard)

    async def settle(self) -> None:
        """Wait until everything taken on has ended."""

        if self._mine:
            await asyncio.wait(self._mine)

    async def _finish(self, decided: DecidedApproval) -> None:
        session_id = decided.session_id
        owed = (session_id, decided.approval_id)
        if owed in self._owed:
            # Asked again at the next pass, unless the answer is that they are settled: the run
            # that is saving them now ends without a new one.
            self._tried.discard((session_id, decided.run_epoch, decided.approval_id))
            try:
                if await owed_marker(self._app._runtime_session_store, session_id) is not None:
                    return
            except Exception as error:
                logger.warning(
                    "Could not read whether session %s still owes files: error_type=%s",
                    session_id,
                    type(error).__name__,
                )
                return
            self._tried.add((session_id, decided.run_epoch, decided.approval_id))
            self._owed.discard(owed)
        stream = self._app._finish_stored_approval(session_id, decided.approval_id)
        began = False
        # A run that hangs shows as this line without a second one.
        logger.info("Finishing the stored decision of session %s.", session_id)
        try:
            async with contextlib.aclosing(stream) as events:
                async for _ in events:
                    began = True
        except ReleaseDraining:
            # Selection changed between discovery and starting the run.
            self._tried.discard((session_id, decided.run_epoch, decided.approval_id))
            return
        except ApplicationAdmissionsSealed:
            return
        except SessionExecutionInProgress as refused:
            # Its owner may live. When it doesn't, the next pass stops this same run.
            self._tried.discard((session_id, decided.run_epoch, decided.approval_id))
            logger.info("Left the stored decision of session %s for now: %s", session_id, refused)
            return
        except SessionOwesFiles as refused:
            # Once: a person has to settle it, and then the next pass finishes the decision.
            self._owed.add(owed)
            logger.warning("Left the stored decision of session %s: %s", session_id, refused)
            return
        except WorkspaceInUse as refused:
            # The other session may let go of it at any time. Each pass asks once.
            self._tried.discard((session_id, decided.run_epoch, decided.approval_id))
            logger.info("Left the stored decision of session %s for now: %s", session_id, refused)
            return
        except SessionStatusConflict:
            return  # Another process was first, or a person ended the session.
        except (ToolApprovalFinishRefused, LeftToOthers) as refused:
            logger.info("Left the stored decision of session %s: %s", session_id, refused)
            return
        except Exception as error:
            logger.warning(
                "Finishing the stored decision of session %s failed: error_type=%s",
                session_id,
                type(error).__name__,
            )
            return
        if began:
            logger.info("Finished the stored decision of session %s.", session_id)
