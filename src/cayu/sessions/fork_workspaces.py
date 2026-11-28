"""What the commands that inspect, publish and discard a fork's workspace branch return."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from cayu.workspaces.branches import WorkspaceBranchLifecycleStatus


class ForkWorkspaceBranchView(BaseModel):
    """One isolated fork's live workspace branch, as this process holds it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: str
    source_session_id: str
    environment_name: str
    branch_id: str
    baseline_revision: str
    lifecycle_status: WorkspaceBranchLifecycleStatus
    active: bool


class ForkWorkspacePathChange(BaseModel):
    """One path the fork changed against its baseline, without file content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    operation: Literal["created", "modified", "deleted"]
    before_sha256: str | None = None
    after_sha256: str | None = None


class ForkWorkspaceChanges(BaseModel):
    """A fork's net change set; publish it by repeating ``change_set_digest``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    branch: ForkWorkspaceBranchView
    change_set_digest: str
    changes: tuple[ForkWorkspacePathChange, ...]


class ForkWorkspacePublicationStatus(StrEnum):
    """How one publication of a fork's branch to its source workspace ended."""

    COMMITTED = "committed"
    STALE_CHANGE_SET = "stale_change_set"
    CONFLICTED = "conflicted"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    FAILED = "failed"
    AMBIGUOUS = "ambiguous"


class ForkWorkspacePublication(BaseModel):
    """The outcome of publishing a fork's branch; only ``committed`` changed the source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    branch: ForkWorkspaceBranchView
    status: ForkWorkspacePublicationStatus
    change_set_digest: str
    conflict_paths: tuple[str, ...] = ()
    detail_code: str | None = None
