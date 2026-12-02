"""Settling a ``snowflake_execute`` call a restart left unknown, by asking Snowflake.

Each statement's query tag ends with a marker naming its call (``toolkit.call_tag``). A lookup
reads Snowflake's query history (``INFORMATION_SCHEMA.QUERY_HISTORY``, the connection's user's
statements over the last 7 days) for the earliest-started statement whose tag ends with that
marker, since a procedure's own statements carry its tag and start after it: first among those
that ended at or after the call's dispatch time, then those before it, since Snowflake states no
bound on how far its clock may be from ours. A statement that succeeded settles the call as
completed and one that failed as failed; one still running leaves it unknown for a later lookup.
A receipt naming a statement handle is checked the same way. A lookup that read the history and
found nothing leaves the call unknown (``not_found``), or ``unsupported`` when the marker
couldn't have fit beside the user's own query tag. One that couldn't read it all raises
``StatementLookupIncomplete`` saying why.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from cayu.connectors import _common
from cayu.connectors.snowflake.toolkit import (
    _CANCEL_SECONDS,
    _HANDLE,
    EXECUTE,
    _Settings,
    _Statement,
    call_tag,
    tagged,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    MAX_RECONCILER_TIMEOUT_SECONDS,
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
)

RECEIPT_SCHEMA = "cayu.snowflake.statement"

#: How long a lookup or receipt check reads: as long as the runtime waits for any reconciler,
#: which stops waiting then but leaves the reconciler running, so it stops itself.
LOOKUP_TIMEOUT_SECONDS = MAX_RECONCILER_TIMEOUT_SECONDS
#: The most statements one read of the query history covers: the largest RESULT_LIMIT
#: Snowflake's QUERY_HISTORY takes. It is applied before the tag filter, so a read that
#: reaches it may have left the statement out.
QUERY_HISTORY_RESULT_LIMIT = 10_000

#: Snowflake's ``execution_status`` of a statement that ran to the end, and of one that failed.
_SUCCEEDED = "SUCCESS"
_FAILED = frozenset({"FAILED_WITH_ERROR", "FAILED_WITH_INCIDENT"})

_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "statement_handle": {"type": "string"},
        "execution_status": {"type": "string"},
        "error_code": {"type": ["string", "null"]},
    },
    "required": ["statement_handle", "execution_status", "error_code"],
    "additionalProperties": False,
}


class StatementLookupIncomplete(RuntimeError):
    """A lookup that couldn't read all the query history it must, so it can't say the
    statement isn't there. The call stays unknown; ask again later, or submit a receipt
    naming the statement."""


def statement_reconciler(settings: _Settings) -> ToolEffectReconciliationRegistration:
    """The reconciler of ``snowflake_execute`` with ``settings``, reading through its slot."""

    return ToolEffectReconciliationRegistration(
        reconciler=StatementReconciler(settings),
        spec=ToolEffectReconcilerSpec(
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name=f"cayu.connectors.snowflake.{EXECUTE}",
                behavior_version="1",
                implementation_version="1",
            ),
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            supports_lookup=True,
            timeout_seconds=LOOKUP_TIMEOUT_SECONDS,
            result_schema=_RESULT_SCHEMA,
        ),
    )


class StatementReconciler:
    """Whether Snowflake ran the statement a ``snowflake_execute`` call submitted. It runs
    only reads of the query history and the session's parameters."""

    def __init__(self, settings: _Settings) -> None:
        self._settings = settings

    async def reconcile(
        self,
        *,
        context: ToolEffectReconciliationContext,
        receipt: ToolEffectReceipt | None,
    ) -> ToolEffectReconciliationResult:
        if self._settings.client is None:
            return _unknown("unsupported")
        named = None
        if receipt is not None:
            named = (receipt.structured or {}).get("statement_handle")
            if not (isinstance(named, str) and _HANDLE.fullmatch(named)):
                return _unknown("conflict")
        lookup = _Lookup(self._settings, _context(self._settings, context.arguments))
        marker = call_tag(context.idempotency_key)
        found = await lookup.search(marker, context.dispatched_at)
        if found is None:
            if named is not None:
                return _unknown("conflict")
            if tagged(await lookup.current_tag(), marker) is None:
                # The marker doesn't fit beside the user's tag, so the tool ran the statement
                # without it.
                return _unknown("unsupported")
            return _unknown("not_found")
        if named is not None and found["statement_handle"] != named:
            return _unknown("conflict")
        status = found["execution_status"]
        if status == _SUCCEEDED:
            return _settled(context, found, "completed")
        if status in _FAILED:
            return _settled(context, found, "failed")
        # Queued, running or blocked: it may still change something.
        return ToolEffectReconciliationResult(
            outcome="not_found", observation="outcome_unknown", retryable=True
        )


def _context(settings: _Settings, arguments: Mapping[str, Any] | None) -> dict[str, str]:
    """The statement context the call ran in: its own database and schema over the
    toolkit's. ``INFORMATION_SCHEMA`` needs a database."""

    context = dict(settings.context)
    for name in ("database", "schema"):
        value = None if arguments is None else arguments.get(name)
        if isinstance(value, str) and value.strip():
            context[name] = value
    return context


class _Lookup:
    """One lookup's reads, within one deadline."""

    def __init__(self, settings: _Settings, context: dict[str, str]) -> None:
        self._settings = settings
        self._context = context
        loop = asyncio.get_running_loop()
        self._loop = loop
        # Time kept back for the toolkit to cancel a read still running at the end.
        self._deadline = loop.time() + LOOKUP_TIMEOUT_SECONDS - _CANCEL_SECONDS

    def _statement(self, what: str) -> _Statement:
        budget = self._deadline - self._loop.time()
        if budget <= 0:
            raise StatementLookupIncomplete(
                f"The lookup's wait of {LOOKUP_TIMEOUT_SECONDS:g} seconds ran out before it "
                f"read {what}. The statement may be there; look it up again, or submit a "
                "receipt naming it."
            )
        assert self._settings.client is not None
        return _Statement(self._settings, self._settings.client, budget)

    async def _rows(self, sql: str, what: str) -> list[Any]:
        result = await self._statement(what).run(sql, str(uuid.uuid4()), self._context, write=False)
        answer = result.structured or {}
        if result.is_error:
            raise StatementLookupIncomplete(
                f"Snowflake couldn't answer {what}: {result.content} The statement may be "
                "there; look it up again, or submit a receipt naming it."
            )
        rows = answer.get("rows")
        return list(rows) if isinstance(rows, Sequence) else []

    async def current_tag(self) -> str:
        what = "the user's query tag"
        current = await self._statement(what).current_tag(self._context)
        if not isinstance(current, str):
            raise StatementLookupIncomplete(f"Snowflake couldn't answer {what}: {current.content}")
        return current

    async def search(self, marker: str, dispatched_at: datetime | None) -> dict[str, Any] | None:
        """The statement whose tag ends with ``marker``: among those that ended from
        ``dispatched_at`` on (or are still running), then among those before it."""

        if dispatched_at is None:
            parts = [("", "the query history")]
        else:
            # Microseconds since the epoch, which TO_TIMESTAMP_LTZ reads at scale 6.
            since = f"TO_TIMESTAMP_LTZ({_microseconds(dispatched_at)}, 6)"
            parts = [
                (f"END_TIME_RANGE_START => {since}, ", "the query history since the call"),
                (f"END_TIME_RANGE_END => {since}, ", "the query history before the call"),
            ]
        for time_range, what in parts:
            found = await self._read(marker, time_range, what)
            if found is not None:
                return found
        return None

    async def _read(self, marker: str, time_range: str, what: str) -> dict[str, Any] | None:
        # The statements a CALL or a scripting block runs carry its session's tag too, and
        # start after it: the earliest-started match is the call's own statement. One row
        # always answers, with the count read and that statement's columns (null for none).
        # The marker is ``cayu.call:`` and hex digits, so it is safe between quotes.
        sql = (
            "WITH history AS (SELECT query_id, execution_status, error_code, query_tag, "
            "start_time FROM TABLE(INFORMATION_SCHEMA.QUERY_HISTORY("
            f"{time_range}RESULT_LIMIT => {QUERY_HISTORY_RESULT_LIMIT}))) "
            "SELECT (SELECT COUNT(*) FROM history), earliest.query_id, "
            "earliest.execution_status, earliest.error_code FROM (SELECT 1 AS one) "
            "LEFT JOIN (SELECT query_id, execution_status, error_code FROM history "
            f"WHERE ENDSWITH(query_tag, '{marker}') ORDER BY start_time LIMIT 1) AS earliest "
            "ON TRUE"
        )
        rows = await self._rows(sql, what)
        try:
            [[read, query_id, status, code]] = rows
            read = int(read)
        except (TypeError, ValueError):
            raise StatementLookupIncomplete(
                f"Snowflake's answer for {what} isn't the count and statement asked for."
            ) from None
        if isinstance(query_id, str) and isinstance(status, str):
            return {
                "statement_handle": query_id,
                "execution_status": status.upper(),
                "error_code": None if code is None else str(code),
            }
        if read >= QUERY_HISTORY_RESULT_LIMIT:
            raise StatementLookupIncomplete(
                f"{what.capitalize()} holds more than the {QUERY_HISTORY_RESULT_LIMIT} "
                "statements one read covers, and the statement may be among the rest. Submit "
                "a receipt naming it, or check the query history by hand."
            )
        return None


def _microseconds(when: datetime) -> int:
    delta = when.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _settled(
    context: ToolEffectReconciliationContext,
    found: dict[str, Any],
    outcome: Literal["completed", "failed"],
) -> ToolEffectReconciliationResult:
    if outcome == "completed":
        message = _common.answer_result(found).content
        # Ran to the end: what it changed is in Snowflake.
        observation: Literal["sent", "partial"] = "sent"
    else:
        message = _common.error_result(
            "statement_failed",
            f"Snowflake ran statement {found['statement_handle']} and it failed "
            f"(error {found['error_code']}). A single statement's changes are rolled back; "
            "one that calls a procedure may have committed part of its work.",
            "Read what the statement would change before running it again.",
        ).content
        observation = "partial"
    return ToolEffectReconciliationResult(
        outcome=outcome,
        observation=observation,
        receipt=ToolEffectReceipt(
            receipt_id=found["statement_handle"],
            receipt_schema=RECEIPT_SCHEMA,
            receipt_schema_version=1,
            tool_call_id=context.tool_call_id,
            idempotency_key=context.idempotency_key,
            tool_name=context.tool_name,
            external_system="snowflake",
            outcome=outcome,
            message=message,
            structured=found,
            observed_at=datetime.now(UTC),
            source="reconciler",
        ),
    )


def _unknown(
    outcome: Literal["not_found", "conflict", "unsupported"],
) -> ToolEffectReconciliationResult:
    return ToolEffectReconciliationResult(outcome=outcome, observation="outcome_unknown")
