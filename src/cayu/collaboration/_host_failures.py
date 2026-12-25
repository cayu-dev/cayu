"""Bounded reasons for failures a host retains, never their exception text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cayu.collaboration._contracts import CollaborationConflict, CollaborationContractError
from cayu.collaboration._diagnostics import is_store_contention
from cayu.collaboration.exports import (
    SessionExportCapacityExceeded,
    SessionExportContended,
    SessionExportUnavailable,
)
from cayu.collaboration.participants import CollaborationCapacityExceeded, CollaborationUnavailable

HostFailureStage = Literal["execution", "maintenance", "discovery", "shutdown"]
HostFailureReason = Literal[
    "store_busy",
    "contended",
    "access_denied",
    "capacity_exceeded",
    "conflict",
    "invalid_contract",
    "unavailable",
    "cancelled",
    "multiple",
    "failed",
]


@dataclass(frozen=True, slots=True)
class HostFailure:
    """Where a retained failure happened and a code for why."""

    stage: HostFailureStage
    reason: HostFailureReason

    @property
    def temporary(self) -> bool:
        """The cause was another writer, so it can clear without any change."""
        return self.reason in ("store_busy", "contended")


def failure_reason(error: BaseException) -> HostFailureReason:
    if isinstance(error, BaseExceptionGroup):
        reasons = {failure_reason(child) for child in error.exceptions}
        return reasons.pop() if len(reasons) == 1 else "multiple"
    if not isinstance(error, Exception):
        return "cancelled"
    if is_store_contention(error):
        return "store_busy"
    # Subclasses before the types they extend.
    if isinstance(error, SessionExportContended):
        return "contended"
    if isinstance(error, PermissionError):
        return "access_denied"
    if isinstance(error, (SessionExportCapacityExceeded, CollaborationCapacityExceeded)):
        return "capacity_exceeded"
    if isinstance(error, CollaborationConflict):
        return "conflict"
    if isinstance(error, CollaborationContractError):
        return "invalid_contract"
    if isinstance(error, (CollaborationUnavailable, SessionExportUnavailable)):
        return "unavailable"
    return "failed"
