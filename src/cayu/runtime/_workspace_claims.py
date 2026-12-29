"""Hold a session's workspaces against every other session of the same store.

``SyncBinding`` clears its target and copies the source back over whatever is there, so two
sessions must not have one of them at once. Inside a process the binding sees to that. The
stored claim does it across processes, and also while no process is alive: a session has its
workspaces from its bind until its copy-back is finished or its files are given up.

Nothing frees a claim because time has passed. Each bind and each release is one write, and
an idle claim costs nothing. If a worker is lost between any of its writes, the claim stays,
and whoever wants the workspace next asks the holder's own records whether it is over
(``_is_over``).

That question reads several records, one after the other: the claim first, then its holder's
process, session and allocation. The claim is then removed only if it is still the taking that
was read. Every bind and recovery takes it anew before it writes a file, so if it is unchanged,
nobody began to write after the first of these reads, and what they said of the holder stays so:
a process that is dead, a run that ended, an allocation that was set aside. If it has changed,
the question is asked again.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

from cayu._task_wait import await_shielded_task_outcome, redeliver_task_cancellation
from cayu._validation import canonical_durable_json_bytes
from cayu._work_areas import BranchOverlay, HostFolder, NamedResource, UnknownArea, WorkArea
from cayu.environments._workspace_claiming import (
    WorkspaceChangedSinceLoss,
    WorkspaceInUse,
    workspace_claimer,
)
from cayu.environments.bindings import SyncBinding, sync_generation_is_held
from cayu.events import EventType
from cayu.runtime._fork_workspaces import isolated_lineage
from cayu.runtime._native_workspace_writes import (
    WorkspaceWritesRefused,
    active_hold,
    forget_notes,
    holds_of,
    keep,
    native_claim_is_over,
    noting_commands,
    open_hold,
    wants_exclusive_writes,
)
from cayu.runtime._shared_allocation_records import (
    SharedAllocationRecords,
    SharedAllocationSnapshot,
)
from cayu.runtime._stopped_turn_copy_back import latest_binding_event
from cayu.runtime.local_execution_attempts import (
    _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY,
    local_execution_boot_id,
    local_execution_host_identity,
)
from cayu.sessions._process_liveness import current_process_identity, process_liveness
from cayu.sessions._workspace_claims import WorkspaceClaim, session_owes_files
from cayu.sessions.records import Session, SessionStatus, SessionStatusConflict
from cayu.sessions.store import SessionStore

if TYPE_CHECKING:
    from cayu.runtime._environment_lifecycle import EnvironmentBindingResult
    from cayu.runtime._runtime_records import RegisteredEnvironment
    from cayu.workspaces import Workspace

logger = logging.getLogger(__name__)

_ENDED = frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.INTERRUPTED})
_HINT = (
    " If the worker of that session is lost, recover it (recover_incomplete_session). If its "
    "files can't be copied back, give them up (discard_session_sandbox). The log of this "
    "application names the session."
)
_SHARED_HINT = (
    " A sandbox that a workflow run or a session shares has it. If that run is lost, resume it "
    "or call release_shared_allocation. The log of this application names the session."
)
_NATIVE_HINT = (
    " Its turn may still go on, or its worker was lost and Cayu can't tell that its commands have "
    "stopped, which is usual after a restart of the container or the machine. Then a person makes "
    "sure that nothing of it runs any more, and frees the workspace with `cayu session "
    "free-workspace SESSION_ID --reason ...` or app.free_session_workspace(session_id, "
    "reason=...). The log of this application names the session."
)
_OWN_NATIVE_HINT = (
    " It is this session itself: something of an earlier turn may still write there. If a command "
    "of it is only ending, try again. After its worker was lost Cayu may never be able to tell. "
    "Then a person makes sure that nothing of the session runs any more, and frees the workspace "
    "with `cayu session free-workspace SESSION_ID --reason ...` or "
    "app.free_session_workspace(session_id, reason=...)."
)


@dataclass(frozen=True)
class Place:
    """One workspace as digests: where it is, and which folders it is inside of."""

    at: frozenset[str] = frozenset()
    inside: frozenset[str] = frozenset()
    unavailable: str | None = None


def _digest(*parts: object) -> str:
    return hashlib.sha256(canonical_durable_json_bytes(list(parts), "workspace place")).hexdigest()


def _plain(value: object) -> object:
    return [_plain(item) for item in value] if isinstance(value, tuple) else value


def _host_folder(path: Path) -> Place:
    host = local_execution_host_identity()
    if host == _UNAVAILABLE_LOCAL_EXECUTION_HOST_IDENTITY:
        return Place(
            unavailable="this host has no identity; set CAYU_LOCAL_EXECUTION_NODE_ID to give it one"
        )
    path = path.resolve()
    at, inside = {_digest("folder", host, str(path))}, set[str]()
    boot = local_execution_boot_id()
    for folder in (path, *path.parents):
        names = at if folder is path else inside
        names.add(_digest("folder", host, str(folder)))
        try:
            status = folder.stat()
        except OSError:
            continue
        if status.st_ino:
            # Letter case or a bind mount gives one folder two paths. A device's number holds
            # for one boot.
            names.add(_digest("file", host, boot, str(status.st_dev), str(status.st_ino)))
    return Place(frozenset(at), frozenset(inside - at))


def _resource(area: NamedResource, folder: str | None) -> Place:
    if area.unclear is not None:
        return Place(unavailable=area.unclear)
    name = _plain(area.key)
    if folder is None:
        return Place(frozenset({_digest("resource", name)}))
    path = PurePosixPath(folder)
    return Place(
        frozenset({_digest("resource", name, str(path))}),
        frozenset(
            {_digest("resource", name), *(_digest("resource", name, str(p)) for p in path.parents)}
        ),
    )


def _area_place(area: WorkArea, folder: str | None) -> Place:
    if isinstance(area, UnknownArea):
        return Place(unavailable=area.reason)
    if isinstance(area, HostFolder):
        if area.path is None:
            return Place(unavailable="a container can have any folder of this host mounted")
        # One that can only be read is never cleared or copied back to.
        return _host_folder(Path(area.path)) if area.writable else Place()
    if isinstance(area, BranchOverlay):
        # Its changes are its own until someone publishes them.
        around = [_area_place(inner, None) for inner in area.inside]
        if reason := next((p.unavailable for p in around if p.unavailable), None):
            return Place(unavailable=reason)
        whole = sorted(place for p in around for place in p.at)
        return Place(frozenset({_digest("branch", whole, _plain(area.key))}))
    return _resource(area, folder)


def workspace_place(workspace: Workspace) -> Place:
    """Where ``workspace`` keeps its files. It asks the file system, so call it off the loop."""

    key = workspace.resource_key
    if type(key) is tuple and len(key) == 2 and key[0] == "local" and type(key[1]) is str:
        # Its runner would only name a folder that exists, and a target may be made later.
        return _host_folder(Path(key[1]))
    # Files are kept in one folder of a sandbox, and sessions can have others of it.
    in_sandbox = type(key) is tuple and len(key) == 3 and key[0] == "runner"
    folder = key[2] if in_sandbox and type(key[2]) is str else None
    found = [_area_place(area, folder) for area in workspace._work_areas()]
    at = frozenset(place for p in found for place in p.at)
    if not at:
        reasons = [p.unavailable for p in found if p.unavailable]
        return Place(unavailable=reasons[0] if reasons else "it says no place that it writes to")
    return Place(at, frozenset(place for p in found for place in p.inside) - at)


@dataclass
class _Claimer:
    """Answers one session's bind, or that of the allocation that a scope shares."""

    claims: WorkspaceClaims
    session: Session
    environment_name: str | None
    allocation_session_id: str | None = None
    allocation_recorded: bool = False
    bind_id: str | None = None
    # A person asked to copy its files back, whatever became of the source.
    deliberate: bool = False
    _taking: str = field(default_factory=lambda: uuid4().hex)
    _taken: WorkspaceClaim | None = None

    async def claim(
        self,
        generation: str,
        workspaces: Sequence[tuple[str, Workspace]],
        *,
        overwrites_source: bool = False,
    ) -> str | None:
        places = [
            (role, workspace, await asyncio.to_thread(workspace_place, workspace))
            for role, workspace in workspaces
        ]
        reason = next(
            (
                f"The {role} workspace can't be told apart from others: {place.unavailable}."
                for role, _workspace, place in places
                if place.unavailable
            ),
            None,
        )
        known = [(role, workspace, place) for role, workspace, place in places if place.at]
        if known:
            claim = self._claim_of(generation, known, overwrites_source=overwrites_source)
            # A bind asks again once its target is made, which may have named the folder anew.
            if claim != self._taken:
                await self.claims._take(claim, known)
                self._taken = claim
        return reason

    def _claim_of(
        self,
        generation: str,
        known: Sequence[tuple[str, Workspace, Place]],
        *,
        overwrites_source: bool = False,
    ) -> WorkspaceClaim:
        return WorkspaceClaim(
            claim_id=generation,
            taking=self._taking,
            session_id=self.session.id,
            session_instance_id=self.session.instance_id,
            run_epoch=self.session.run_epoch,
            bind_id=self.bind_id,
            allocation_session_id=self.allocation_session_id,
            allocation_recorded=self.allocation_recorded,
            environment_name=self.environment_name,
            process=current_process_identity(),
            places=tuple(
                (cast('Literal["source", "target"]', role), digest)
                for role, _workspace, place in known
                for digest in sorted(place.at)
            ),
            inside=tuple(
                (cast('Literal["source", "target"]', role), digest)
                for role, _workspace, place in known
                for digest in sorted(place.inside)
            ),
            overwrites_source=overwrites_source and not self.deliberate,
        )


def _workspaces_of_the_next_bind(
    registered_environment: RegisteredEnvironment,
) -> tuple[tuple[str, Workspace], ...]:
    """The workspaces that its next bind is sure to claim, as far as they are known before it."""

    factory = registered_environment.factory
    if factory is not None:
        # A deferred one binds only when a tool needs it, which may never happen.
        source = None if factory.deferred_materialization else factory.source_workspace
        return () if source is None else (("source", source),)
    environment = registered_environment.environment
    if not isinstance(environment.binding, SyncBinding) or environment.workspace is None:
        return ()
    target = environment.binding.target_workspace
    source = ("source", environment.workspace)
    return (source,) if target is None else (source, ("target", target))


def allocation_is_over(
    snapshot: SharedAllocationSnapshot | None,
    allocation_session_id: str,
    *,
    writer: Literal["alive", "dead", "unknown"],
    now: datetime,
) -> bool:
    """Whether nobody copies a recorded allocation back any more, by its owner's records.

    ``writer`` is the process that claimed the allocation's workspaces last. A release by hand
    claims them again before it copies anything, so there is no other one.

    - Its scope's current one: no. Its work is still to be copied back, whoever died.
    - Replaced by a newer attempt (an orphan): nobody starts a copy-back of it now, but one
      that had asked before can still be writing. A dead writer writes nothing. A release says
      that it works by its disposal lease, which ends with it or, if it is lost, lapses. For a
      run that was replaced there is only its process: one known to be alive notices, and lets
      go of the claim itself. One that can't be seen from here was given up by whoever took
      the run over.
    - Gone from the records: yes. It is removed only after its disposal.
    """

    if snapshot is None:
        return True
    if any(r.allocation_session_id == allocation_session_id for r in snapshot.records.values()):
        return False
    orphan = snapshot.orphans.get(allocation_session_id)
    if orphan is None or writer == "dead":
        return True
    return not orphan.release_leased(now) if orphan.state == "reaping" else writer == "unknown"


def name_bind(bind_id: str) -> str:
    """Let a claim that is about to be taken name its bind as the session's records do."""

    claimer = workspace_claimer.get()
    if isinstance(claimer, _Claimer):
        claimer.bind_id = bind_id
    return bind_id


class WorkspaceClaims:
    """The claims of one application's sessions."""

    def __init__(self, store: SessionStore) -> None:
        self._store = store
        # What this application took, by session and claim, until its release is stored.
        self._taken: dict[str, dict[str, WorkspaceClaim]] = {}
        # Best-effort target cleanups (such as removing bind seals) deferred until durable settlement.
        self._post_settlement_cleanups: dict[str, list[Callable[[], Awaitable[None]]]] = {}

    def defer_after_settlement(
        self, session_id: str, cleanup: Callable[[], Awaitable[None]]
    ) -> None:
        """Queue a best-effort cleanup to run only after ``session_id`` durably settles."""

        self._post_settlement_cleanups.setdefault(session_id, []).append(cleanup)

    async def require_free(
        self, session: Session, registered_environment: RegisteredEnvironment | None
    ) -> None:
        """Raise ``WorkspaceInUse`` if the next turn of ``session`` would be refused its bind.

        Asked before the turn begins, so that a pending approval, question or wake stays open.
        It takes nothing: a session that comes first after this is met by the bind itself. A
        workspace that is only known at the bind is met there too.
        """

        if (
            registered_environment is None
            or not self._store.supports_workspace_claims
            or (
                (lineage := isolated_lineage(session)) is not None
                # It works in a branch of its own there, and only there.
                and lineage[2] == registered_environment.spec.name
            )
        ):
            return
        known = [
            (role, workspace, place)
            for role, workspace in _workspaces_of_the_next_bind(registered_environment)
            if (place := await asyncio.to_thread(workspace_place, workspace)).at
        ]
        if not known:
            return
        wanted = _Claimer(self, session, registered_environment.spec.name)._claim_of("", known)
        for holder in await self._store._workspace_claims_at(wanted):
            if (
                holder.session_id == session.id
                # The session may be one of those that share it.
                or holder.allocation_session_id is not None
                or await self._is_over(holder)
            ):
                continue
            raise self._in_use(wanted, holder, known)

    async def during(
        self,
        bind: Callable[..., Awaitable[EnvironmentBindingResult]],
        *,
        session: Session,
        registered_environment: RegisteredEnvironment | None,
        **arguments: Any,
    ) -> EnvironmentBindingResult:
        """Run ``bind``, which claims what it binds for ``session``."""

        arguments.update(session=session, registered_environment=registered_environment)
        if registered_environment is None or not self._store.supports_workspace_claims:
            return await bind(**arguments)
        token = workspace_claimer.set(_Claimer(self, session, registered_environment.spec.name))
        try:
            result = await bind(**arguments)
        finally:
            workspace_claimer.reset(token)
        if result.error is not None:
            await self.let_go(session.id)
        return result

    async def for_allocation(
        self,
        bind: Callable[[], Awaitable[Any]],
        *,
        owner_session_id: str,
        allocation_session_id: str,
        environment_name: str,
        recorded: bool,
        deliberate: bool = False,
    ) -> Any:
        """Run ``bind`` for an allocation that belongs to a scope, not to who asked first."""

        owner = (
            await self._store.load(owner_session_id)
            if self._store.supports_workspace_claims
            else None
        )
        token = workspace_claimer.set(
            None
            if owner is None
            else _Claimer(
                self,
                owner,
                environment_name,
                allocation_session_id,
                recorded,
                deliberate=deliberate,
            )
        )
        try:
            return await bind()
        finally:
            workspace_claimer.reset(token)

    async def _take(
        self, claim: WorkspaceClaim, known: Sequence[tuple[str, Workspace, Place]]
    ) -> None:
        taken = self._taken.setdefault(claim.session_id, {})
        # Its bind may ask again for another target name. What it took before stays its own.
        had = taken.get(claim.claim_id)
        taken[claim.claim_id] = claim
        # A cancelled write may still be stored, so its end is waited for.
        writing = await await_shielded_task_outcome(
            asyncio.ensure_future(self._take_or_find_holder(claim))
        )
        if writing.cancellation is not None:
            await redeliver_task_cancellation(
                writing.cancellation_requests_consumed, cancellation=writing.cancellation
            )
            raise writing.cancellation
        if writing.error is not None:
            raise writing.error
        holder = writing.result
        if holder is None:
            return
        if had is not None:
            taken[claim.claim_id] = had
        else:
            # The claim that is stored under this name is an earlier worker's.
            self._forget(claim.session_id, {claim.claim_id})
        if claim.would_overwrite(holder):
            raise WorkspaceChangedSinceLoss(claim.session_id)
        raise self._in_use(claim, holder, known)

    def _in_use(
        self,
        claim: WorkspaceClaim,
        holder: WorkspaceClaim,
        known: Sequence[tuple[str, Workspace, Place]],
    ) -> WorkspaceInUse:
        at, inside = set(holder.at), set(holder.around)
        role, workspace_id = next(
            (role, workspace.id)
            for role, workspace, place in known
            if place.at & (at | inside) or place.inside & at
        )
        logger.warning(
            "Session %s may not bind its %s workspace %r: session %s has it.",
            claim.session_id,
            role,
            workspace_id,
            holder.session_id,
        )
        if holder.notes is not None:
            own = holder.session_id == claim.session_id
            hint = _OWN_NATIVE_HINT if own else _NATIVE_HINT
        else:
            hint = _HINT if holder.allocation_session_id is None else _SHARED_HINT
        return WorkspaceInUse(
            role,
            workspace_id,
            holder.session_id,
            hint=hint,
            binding="SyncBinding" if claim.notes is None else "NativeBinding",
        )

    async def claim_writes(
        self, session: Session, registered_environment: RegisteredEnvironment | None
    ) -> None:
        """Claim a native workspace for a call that may write to it, if its binding asks for that.

        Later calls of the turn have it already. Raises ``WorkspaceInUse``, or
        ``WorkspaceWritesRefused`` if it can't be claimed here.
        """

        if not wants_exclusive_writes(registered_environment):
            return
        assert registered_environment is not None
        name = registered_environment.spec.name
        lineage = isolated_lineage(session)
        if lineage is not None and lineage[2] == name:
            return  # It works in a branch of its own.
        if active_hold(self._store, session.id, name) is not None:
            return
        if not self._store.supports_workspace_claims:
            raise WorkspaceWritesRefused(
                "NativeBinding(exclusive_writes=True) needs a session store that keeps claims."
            )
        hold, workspace, runs_in = await open_hold(self._store, session, registered_environment)
        try:
            place = await asyncio.to_thread(workspace_place, workspace)
            if runs_in is not None:
                also = await asyncio.to_thread(_host_folder, runs_in)
                at = place.at | also.at
                place = Place(
                    at,
                    (place.inside | also.inside) - at,
                    place.unavailable or also.unavailable,
                )
            if place.unavailable is not None:
                raise WorkspaceWritesRefused(
                    f"The workspace can't be told apart from others: {place.unavailable}."
                )
        except BaseException:
            os.close(hold.descriptor)
            forget_notes(hold.claim)
            raise
        keep(
            hold,
            hold.claim.model_copy(
                update={
                    "places": tuple(("source", digest) for digest in sorted(place.at)),
                    "inside": tuple(("source", digest) for digest in sorted(place.inside)),
                }
            ),
        )
        try:
            holder = await self._take_or_find_holder(hold.claim)
        except BaseException:
            # It may be stored all the same. The end of the turn releases it.
            hold.active = False
            raise
        if holder is not None:
            forget_notes(hold.claim)
            raise self._in_use(hold.claim, holder, [("source", workspace, place)])

    def noting_commands(
        self, session: Session, registered_environment: RegisteredEnvironment | None
    ) -> AbstractContextManager[None]:
        return noting_commands(self._store, session, registered_environment)

    async def _end_writes(self, session_id: str) -> None:
        """Release a native workspace at the end of the turn that wrote to it.

        If a command or a cancelled write may still go on, the claim stays, and whoever wants
        the workspace next asks again.
        """

        holds = holds_of(self._store, session_id)
        for hold in holds:
            hold.active = False
        if holds:
            await self.after_writes(session_id)

    async def after_writes(self, session_id: str) -> None:
        """Release each native workspace of ``session_id`` whose commands have all stopped."""

        if not self._store.supports_workspace_claims:
            return
        try:
            await self._remove(
                [
                    claim
                    for claim in await self._store._load_workspace_claims(session_id)
                    if claim.notes is not None and await native_claim_is_over(claim)
                ]
            )
        except Exception as error:
            _warn(session_id, error)

    async def _remove(self, claims: Sequence[WorkspaceClaim]) -> None:
        if claims:
            await self._store._release_workspace_claims(claims, unless_files_are_owed=False)
        for claim in claims:
            forget_notes(claim)

    async def free_writes(self, session_id: str, *, reason: str) -> int:
        """Release the native workspaces of a session because a person says that nothing runs."""

        # In this order: a turn that begins in between has a claim that isn't among these, and
        # one that is among these shows in the session.
        claims = [
            claim
            for claim in await self._store._load_workspace_claims(session_id)
            if claim.notes is not None
        ]
        session = await self._store.load(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")
        if not claims:
            raise SessionStatusConflict(f"Session {session.id} has no native workspace claimed.")
        if session.status not in _ENDED and any(
            process_liveness(claim.process) == "alive" for claim in claims
        ):
            raise SessionStatusConflict(
                f"Session {session.id} still runs in a live process. Interrupt it first."
            )
        await self._remove(claims)
        logger.warning(
            "The workspace that session %s had was freed by hand (%s claims): %s",
            session.id,
            len(claims),
            reason,
        )
        return len(claims)

    async def _take_or_find_holder(self, claim: WorkspaceClaim) -> WorkspaceClaim | None:
        lost: list[WorkspaceClaim] = []
        while in_the_way := await self._store._take_workspace_claim(claim, passing_on=lost):
            over, lost = [], []
            # Another session's comes first: its answer may change by itself.
            for holder in sorted(in_the_way, key=claim.would_overwrite):
                if claim.would_overwrite(holder):
                    return holder
                if await self._is_over(holder):
                    over.append(holder)
                elif self._leaves_its_source(holder) and not claim.overlaps(
                    holder.pass_source_on()
                ):
                    lost.append(holder)
                else:
                    return holder
            await self._remove(over)
        return None

    @staticmethod
    def _leaves_its_source(claim: WorkspaceClaim) -> bool:
        """Whether ``claim`` is of a shared sandbox whose process is lost.

        Nothing recovers one by itself while its run can be resumed, so its source would stay
        taken until a person acts. Its work is in the target, which stays claimed. A resume
        claims the source again.
        """

        if not claim.allocation_recorded:
            return False
        if claim.process is not None and claim.process == current_process_identity():
            return not sync_generation_is_held(claim.claim_id)
        return process_liveness(claim.process) == "dead"

    async def _is_over(self, claim: WorkspaceClaim) -> bool:
        """Whether nothing of ``claim``'s bind can still be copied back, by its own records."""

        if claim.notes is not None:
            return await native_claim_is_over(claim)
        here = claim.process is not None and claim.process == current_process_identity()
        if here and sync_generation_is_held(claim.claim_id):
            return False
        session = await self._store.load(claim.session_id)
        if session is None or session.instance_id != claim.session_instance_id:
            return True
        stopped = here or process_liveness(claim.process) == "dead"
        if claim.allocation_session_id is not None:
            if not claim.allocation_recorded:
                return stopped
            return allocation_is_over(
                await SharedAllocationRecords(self._store).load(claim.session_id),
                claim.allocation_session_id,
                writer="dead" if here else process_liveness(claim.process),
                now=datetime.now(UTC),
            )
        if session_owes_files(session.status, await self._store.load_checkpoint(claim.session_id)):
            return False
        if here:
            return True
        if session.status not in _ENDED:
            return False
        if stopped:
            return True
        if claim.environment_name is None:
            return False
        ends = (
            EventType.ENVIRONMENT_BINDING_FAILED,
            EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
        )
        latest = await latest_binding_event(
            self._store, claim.session_id, claim.environment_name, *ends
        )
        return latest is not None and latest.type in ends

    async def let_go(
        self,
        session_id: str,
        *,
        owner: Any = None,
        allocation_session_id: str | None = None,
        settled: bool = False,
        from_abort: bool = False,
    ) -> None:
        """Release what this application took for ``session_id``, once its binding let go of it.

        That is its own bind, or only the shared allocation that is named: a session can have
        several, and each has files of its own to keep.

        Files that are still owed keep the claim: clearing their marker asks again. An error
        only leaves the question to whoever wants the workspace next.
        """

        if allocation_session_id is None:
            await self._end_writes(session_id)
        if owner is not None and owner.copy_back_claim.settled:
            # Another worker already settled this bind; drop any stale cleanup without touching
            # the target, which another turn may now own.
            self._post_settlement_cleanups.pop(session_id, None)
        if owner is not None and owner.copy_back_claim.recorded:
            return
        can_flush_cleanups = allocation_session_id is None and (
            settled
            or (
                owner is not None
                and (not from_abort or owner.copy_back_claim.abort_recorded)
                and owner.copy_back_claim.unsaved_bind is None
                and owner.pending_completion_marker_clear is None
                and not owner.cleanup_requires_finalize_retry
            )
        )
        if can_flush_cleanups:
            cleanups = self._post_settlement_cleanups.pop(session_id, ())
            for cleanup in cleanups:
                with suppress(Exception):
                    await cleanup()
        elif (
            from_abort
            and allocation_session_id is None
            and owner is not None
            and not owner.copy_back_claim.abort_recorded
            and owner.pending_completion_marker_clear is None
            and not owner.cleanup_requires_finalize_retry
        ):
            # An aborted setup retiring without recording durable settlement must keep the
            # target's bind seal intact for recovery while not leaking the callback in memory.
            self._post_settlement_cleanups.pop(session_id, None)
        ended = [
            claim
            for claim in self._taken.get(session_id, {}).values()
            if claim.allocation_session_id == allocation_session_id
            and not sync_generation_is_held(claim.claim_id)
        ]
        if ended:
            await self._release(session_id, ended)

    async def after_recovery(self, session_id: str) -> None:
        """Release what a lost worker of ``session_id`` left, now that a recovery is through.

        A recovery takes the session over from a worker that may be on another host, where
        nobody can say here whether it is dead. What it could save is saved then.
        """

        if not self._store.supports_workspace_claims:
            return
        try:
            stored = await self._store._load_workspace_claims(session_id)
            if any(claim.notes is not None for claim in stored):
                await self.after_writes(session_id)
            claims = [
                claim
                for claim in stored
                if claim.notes is None
                and claim.allocation_session_id is None
                and not sync_generation_is_held(claim.claim_id)
            ]
            if not claims:
                return
            session = await self._store.load(session_id)
            if session is None or session.status not in _ENDED:
                return
            if self._store.supports_session_execution:
                owner = await self._store._inspect_session_execution_owner(session_id)
                if owner.state == "executing":
                    return
        except Exception as error:
            _warn(session_id, error)
            return
        await self._release(session_id, claims)

    async def allocation_is_gone(self, owner_session_id: str, allocation_session_id: str) -> None:
        """Release the claim of a recorded allocation that nobody copies back any more.

        Its record is disposed of, or was set aside as an orphan after its last writer ended.
        Either is a compare-and-set on the attempt that has the record, which a release by hand
        changes before it takes the claim again. So nobody takes it again after that.
        """

        if not self._store.supports_workspace_claims:
            return
        try:
            claims = await self._store._load_workspace_claims(owner_session_id)
        except Exception as error:
            _warn(owner_session_id, error)
            return
        ended = [c for c in claims if c.allocation_session_id == allocation_session_id]
        if ended:
            await self._release(owner_session_id, ended)

    async def _release(self, session_id: str, claims: Sequence[WorkspaceClaim]) -> None:
        try:
            released = await self._store._release_workspace_claims(
                claims, unless_files_are_owed=True
            )
        except Exception as error:
            _warn(session_id, error)
            return
        self._forget(session_id, released)

    def _forget(self, session_id: str, claim_ids: Iterable[str]) -> None:
        if (taken := self._taken.get(session_id)) is not None:
            for claim_id in claim_ids:
                taken.pop(claim_id, None)
            if not taken:
                del self._taken[session_id]


def _warn(session_id: str, error: Exception) -> None:
    logger.warning(
        "Session %s: the claim on its workspace could not be released (%s). Whoever wants the "
        "workspace next checks again whether it is still needed.",
        session_id,
        type(error).__name__,
    )
