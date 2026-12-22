"""What manual recovery and tool-effect reconciliation hand between their steps."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from cayu.events import Event
from cayu.runtime._invocation_lifecycle import InvocationContext
from cayu.runtime._recovery_claims import _IncompleteRecoveryClaimAuthority
from cayu.runtime._tool_effect_state import ToolEffectConflict, ToolEffectRecord
from cayu.sessions._runtime_publication import RuntimePublicationReceipt
from cayu.sessions.records import Session


class _ManualRecoveryInterrupted(RuntimeError):
    """A durable interruption won before manual recovery could claim the session."""


class _ManualRecoveryCascadePending(RuntimeError):
    """Descendant interruption must finish before manual recovery can continue."""


@dataclass(frozen=True)
class _ManualRecoveryInterruptionFence:
    session: Session
    claim_id: str
    error: BaseException | None
    invocation_context: InvocationContext
    authority: _IncompleteRecoveryClaimAuthority

    def __post_init__(self) -> None:
        if (
            self.authority.session_id != self.session.id
            or self.authority.claim_id != self.claim_id
            or self.authority.run_epoch != self.session.run_epoch
        ):
            raise ValueError("Interrupted recovery authority does not match its session.")


@dataclass(frozen=True)
class _ManualRecoveryInterruptionReplay:
    event: Event


@dataclass(frozen=True)
class _ManualRecoveryEventDelivery:
    event: Event
    consumed: asyncio.Event


@dataclass(frozen=True)
class _ManualRecoveryStreamOutcome:
    error: BaseException | None
    interrupted_event: Event | None = None


@dataclass(frozen=True)
class _ManualRecoverySupervisorResult:
    error: BaseException | None
    cleanup_failure: BaseException | None


@dataclass(frozen=True)
class _ReconciledToolEffectReplay:
    record: ToolEffectRecord
    terminal_event: Event
    consumption_receipt: RuntimePublicationReceipt | None


@dataclass(frozen=True)
class _ToolEffectObservationReplay:
    record: ToolEffectRecord
    event: Event


class _FinalizedToolEffectRejection(ToolEffectConflict):
    """The receipt owner published interruption before rejecting its observation."""
