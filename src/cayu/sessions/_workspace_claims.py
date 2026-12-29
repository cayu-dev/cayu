"""The stored record that a session has a workspace, which every process on a store sees."""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from cayu.sessions._completion_finalization import (
    COPY_BACK_ENDED_KEY,
    lost_run_owes_files,
    pending_completion_finalization_from_checkpoint,
    unsaved_bind_from_checkpoint,
)
from cayu.sessions._process_liveness import ProcessIdentity
from cayu.sessions.records import SessionStatus


def session_owes_files(status: SessionStatus, checkpoint: dict[str, Any] | None) -> bool:
    """Whether the files of a session's own bind may still have to be copied back.

    The stores ask the same in the write that releases a claim (``storage/_workspace_claims``).
    A marker says so, unless it is only kept to fail a task. Without one, so does the record of
    a bind that nobody has saved: while its run may go on, and after a run that didn't complete
    if somebody can still save its files. A completed run has saved them.
    """

    marker = pending_completion_finalization_from_checkpoint(checkpoint)
    if marker is not None and COPY_BACK_ENDED_KEY not in marker:
        return True
    if status in (SessionStatus.FAILED, SessionStatus.INTERRUPTED):
        return lost_run_owes_files(status, checkpoint)
    return (
        status is not SessionStatus.COMPLETED
        and unsaved_bind_from_checkpoint(checkpoint) is not None
    )


class WorkspaceClaim(BaseModel):
    """What one bind of one session has until its copy-back is finished or given up.

    ``at`` are digests of the claimed places, and ``inside`` of every folder around them, so
    that a folder and one below it are found to overlap without comparing paths.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    # The generation of the bind, which its recovery restores.
    claim_id: str
    # New each time that a bind or a recovery takes it. Whoever judges a claim of somebody else
    # can only end the taking that it judged, not one that a writer has made since.
    taking: str = Field(default_factory=lambda: uuid4().hex)
    # Whose session it is. For a shared allocation that is the scope's owner.
    session_id: str
    session_instance_id: str
    run_epoch: int
    # The names of the bind in the session's records, unless a scope shares it.
    bind_id: str | None = None
    allocation_session_id: str | None = None
    allocation_recorded: bool = False
    environment_name: str | None = None
    process: ProcessIdentity | None = None
    # Role and digest of each place, to say which one is taken.
    places: tuple[tuple[Literal["source", "target"], str], ...]
    inside: tuple[tuple[Literal["source", "target"], str], ...] = ()
    # Its process was lost, and another session has bound its source since.
    source_passed_on: bool = False
    # Its copy-back would write over a source that changed meanwhile without noticing.
    overwrites_source: bool = False

    @property
    def at(self) -> tuple[str, ...]:
        return tuple(sorted({digest for _role, digest in self.places}))

    @property
    def around(self) -> tuple[str, ...]:
        """The folders that a place of it is inside of, other than its own places."""

        return tuple(sorted({digest for _role, digest in self.inside} - set(self.at)))

    def overlaps(self, other: WorkspaceClaim) -> bool:
        ours, theirs = set(self.at), set(other.at)
        return bool(ours & theirs or ours & set(other.around) or theirs & set(self.around))

    def pass_source_on(self) -> WorkspaceClaim:
        """What is left of it for a lost holder: its target, where its unsaved work is."""

        return self.model_copy(
            update={
                "places": tuple(place for place in self.places if place[0] == "target"),
                "inside": tuple(place for place in self.inside if place[0] == "target"),
                "source_passed_on": True,
            }
        )

    def would_overwrite(self, other: WorkspaceClaim) -> bool:
        """Whether it goes on from ``other``, whose source somebody else has had since."""

        return (
            other.source_passed_on
            and self.overwrites_source
            and other.session_id == self.session_id
            and other.allocation_session_id == self.allocation_session_id
        )

    def replaces(self, other: WorkspaceClaim) -> bool:
        """Whether this is a later claim of the same holder."""

        if self.would_overwrite(other):
            return False
        return other.claim_id == self.claim_id or (
            other.session_id == self.session_id
            and other.allocation_session_id == self.allocation_session_id
            and (
                other.session_instance_id != self.session_instance_id
                or other.run_epoch <= self.run_epoch
            )
        )

    def after(self, other: WorkspaceClaim) -> WorkspaceClaim:
        """This claim in place of ``other``, which keeps what happened to that one's source.

        Copying back by hand may fail as well, and the next resume must still be refused.
        """

        if not other.source_passed_on or other.allocation_session_id is None:
            return self
        return self.model_copy(update={"source_passed_on": True})
