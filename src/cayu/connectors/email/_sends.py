"""Settling an ``email_send`` whose answer was lost, always under the call's own key.

The service records a send under its key before handing the message over, and answers the same send
made again with the message it recorded. So within the call, a lost answer is settled by sending
again with the same key and the same message, which never sends twice. After a restart, the
reconciler only looks the key up, since a reconciler never carries a call out: it settles the call
as completed when the service says the message was sent, and leaves it unknown otherwise. Finding
nothing proves nothing, as a send still on its way can be recorded afterwards, so that is a
person's to settle.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from cayu.connections import ConnectionClient
from cayu.connectors import _common
from cayu.connectors.email.client import EmailClient, EmailError
from cayu.connectors.email.toolkit import SEND, send_key, sent_answer, sent_result
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)
from cayu.tools.base import ToolResult

RECEIPT_SCHEMA = "cayu.email.send"
#: The longest the service works on one call: a message still ``sending`` by then won't change.
_CALL_SECONDS = 25.0
_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "thread_id": {"type": ["string", "null"]},
        "state": {"const": "sent"},
        "at": {"type": ["string", "null"]},
        "recipients": {"type": ["array", "null"], "items": {"type": "object"}},
    },
    "required": ["id", "thread_id", "state", "at", "recipients"],
    "additionalProperties": False,
}


async def settled_send(
    send: Callable[[], Awaitable[dict[str, Any]]], lost: EmailError
) -> ToolResult:
    """The answer of a send whose own was ``lost``, from ``send``, which makes it again with the
    same key and the same message: at once, and when that settles nothing, once more when the
    service can no longer be working on the first."""

    message, error = None, lost
    for wait in (0.0, _CALL_SECONDS):
        if wait:
            await asyncio.sleep(wait)
        try:
            message = (await send())["message"]
        except EmailError as again:
            # A refusal is of this repeat: the first may still have sent.
            error = again
            continue
        if message.get("state") != "sending":
            break
    if message is not None:
        return sent_result(message)
    return _common.error_result(
        "send_unknown",
        f"The send's answer was lost ({lost}) and repeating it didn't settle it ({error}).",
        "It may have been sent, or may still be. Don't send it again, as a new call uses a new "
        "key and could send it twice; tell the person who asked. "
        "email_list_mail, with direction sent, shows it if it was, but never proves it wasn't.",
        ambiguous=True,
    )


def send_reconciler(
    client: ConnectionClient | None, slot: str
) -> ToolEffectReconciliationRegistration:
    """The reconciler of ``email_send`` on ``slot``, calling through ``client``."""

    return ToolEffectReconciliationRegistration(
        reconciler=SendReconciler(client, slot),
        spec=ToolEffectReconcilerSpec(
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"cayu.connectors.email.{SEND}",
                behavior_version="1",
                implementation_version="1",
            ),
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            supports_lookup=True,
            result_schema=_RESULT_SCHEMA,
        ),
    )


class SendReconciler:
    """Whether the service sent the message of an ``email_send`` call. Never sends. A receipt is
    checked by the same look up: it must name, as ``id``, the message under the call's key."""

    def __init__(self, client: ConnectionClient | None, slot: str) -> None:
        self._email = None if client is None else EmailClient(client, slot)

    async def reconcile(
        self,
        *,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
    ) -> ToolEffectReconciliationResult:
        if self._email is None:
            return _unknown("unsupported")
        message = await self._email.find_send(send_key(context.idempotency_key))
        if receipt is not None and (
            message is None or (receipt.structured or {}).get("id") != message["id"]
        ):
            return _unknown("conflict")
        if message is None or message.get("state") != "sent":
            # Each can still change: a send on its way is recorded, one being handed over is
            # sent, one in the state unknown turns out to have been.
            return _unknown("not_found", retryable=True)
        return _completed(context, sent_answer(message))


def _completed(
    context: ToolEffectReconciliationContext, answer: dict[str, Any]
) -> ToolEffectReconciliationResult:
    return ToolEffectReconciliationResult(
        outcome="completed",
        observation="sent",
        receipt=ToolEffectReceipt(
            receipt_id=answer["id"],
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            tool_call_id=context.tool_call_id,
            idempotency_key=context.idempotency_key,
            tool_name=context.tool_name,
            external_system="email",
            outcome="completed",
            # What the call itself answers: the same object, and its JSON for the model.
            message=_common.answer_result(answer).content,
            structured=answer,
            observed_at=datetime.now(UTC),
            source="reconciler",
        ),
    )


def _unknown(
    outcome: Literal["not_found", "conflict", "unsupported"], *, retryable: bool = False
) -> ToolEffectReconciliationResult:
    """An outcome that leaves the call unknown; ``retryable`` says another look up may settle it."""

    return ToolEffectReconciliationResult(
        outcome=outcome, observation="outcome_unknown", retryable=retryable
    )
