"""A Snowflake statement a restart left unknown: each statement's query tag names its call,
and the reconciler finds it in the query history, reading only."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from tests.connector_broker_support import Answer, FakeBroker, Sent, context

from cayu.connectors import snowflake
from cayu.connectors.snowflake._reconciler import (
    QUERY_HISTORY_RESULT_LIMIT,
    RECEIPT_SCHEMA,
    StatementLookupIncomplete,
)
from cayu.connectors.snowflake.toolkit import MAX_QUERY_TAG_CHARACTERS, call_tag, tagged
from cayu.runtime._tool_effect_reconciliation import (
    register_tool_effect_reconciler,
    validate_reconciliation_result,
)
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationResult,
    tool_effect_arguments_digest,
)
from cayu.tools import Tool, ToolEffect
from cayu.vaults.redaction import SecretRedactor

KEY = "call-key"
MARKER = call_tag(KEY)
HANDLE = "01b2c3d4-0000-1111-0000-000000000001"
DISPATCHED = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
SHOW = "SHOW PARAMETERS LIKE 'QUERY_TAG' IN SESSION"
ARGUMENTS = {"statement": "delete from people where id = 3", "database": "SALES"}


def _rows(columns: list[str], rows: list[list[Any]]) -> Answer:
    return Answer(
        body={
            "statementHandle": "01b2c3d4-0000-1111-0000-0000000000ff",
            "resultSetMetaData": {
                "numRows": len(rows),
                "rowType": [{"name": name, "type": "text"} for name in columns],
            },
            "data": rows,
        }
    )


def _tag(value: str) -> Answer:
    return _rows(
        ["key", "value", "default", "level", "description", "type"],
        [["QUERY_TAG", value, "", "USER" if value else "", "", "STRING"]],
    )


def _history(read: int, found: dict[str, Any] | None = None) -> Answer:
    """One read's answer: the count read, and the earliest-started tagged statement."""

    found = found or {}
    columns = ["COUNT", "QUERY_ID", "EXECUTION_STATUS", "ERROR_CODE"]
    row = [found.get(name) for name in ("query_id", "execution_status", "error_code")]
    return _rows(columns, [[str(read), *row]])


def _statement(status: str = "SUCCESS", handle: str = HANDLE, **extra: Any) -> dict[str, Any]:
    return {"query_id": handle, "execution_status": status, **extra}


class _Snowflake:
    """Answers the tag read with ``tag`` and each history read with the next of ``reads``;
    any other statement is the call's own, answered as run."""

    def __init__(self, tag: str = "", reads: list[Answer] | None = None) -> None:
        self.tag = tag
        self.reads = list(reads or [])
        self.broker = FakeBroker(self.answer)

    def answer(self, sent: Sent) -> Answer:
        statement = sent.json()["statement"]
        if statement == SHOW:
            return _tag(self.tag)
        if "QUERY_HISTORY" in statement:
            return self.reads.pop(0)
        return _rows(["number of rows deleted"], [["1"]])

    def statements(self) -> list[str]:
        return [sent.json()["statement"] for sent in self.broker.sent]


def _execute(snowflake_fake: _Snowflake) -> Tool:
    tools = snowflake.tools(snowflake_fake.broker.client, include_writes=True, database="OPS")
    [execute] = [tool for tool in tools if tool.name == "snowflake_execute"]
    return execute


def _reconcile(
    fake: _Snowflake,
    receipt: ToolEffectReceipt | None = None,
    arguments: dict[str, Any] | None = ARGUMENTS,
    dispatched_at: datetime | None = DISPATCHED,
) -> ToolEffectReconciliationResult:
    registration = _execute(fake).tool_effect_reconciler
    assert registration is not None
    registered = register_tool_effect_reconciler(
        registration, effect=ToolEffect.EXTERNAL, redactor=SecretRedactor()
    )
    call_context = ToolEffectReconciliationContext(
        session_id="session-1",
        session_instance_id="instance-1",
        tool_round_id="round-1",
        tool_call_id="call-1",
        tool_name="snowflake_execute",
        idempotency_key=KEY,
        intent_digest="a" * 64,
        arguments_digest=tool_effect_arguments_digest(arguments or {}),
        record_revision=1,
        arguments=arguments,
        dispatched_at=dispatched_at,
    )
    result = asyncio.run(registered.operation(context=call_context, receipt=receipt))
    # What the runtime itself checks against the registered contract before settling.
    return validate_reconciliation_result(result, registered=registered, context=call_context)


def _receipt(handle: Any) -> ToolEffectReceipt:
    return ToolEffectReceipt(
        receipt_id="named-by-a-person",
        receipt_schema=RECEIPT_SCHEMA,
        receipt_schema_version=1,
        tool_call_id="call-1",
        idempotency_key=KEY,
        tool_name="snowflake_execute",
        outcome="completed",
        message="Found it.",
        structured={"statement_handle": handle},
        observed_at=DISPATCHED,
        source="operator",
    )


def _unknown(result: ToolEffectReconciliationResult) -> str:
    assert result.observation == "outcome_unknown" and result.receipt is None
    return result.outcome


def test_execute_appends_its_calls_marker_to_the_users_query_tag() -> None:
    fake = _Snowflake(tag='{"team":"finance"}')
    result = asyncio.run(_execute(fake).run(context(idempotency_key=KEY), ARGUMENTS))

    assert not result.is_error
    assert fake.statements() == [SHOW, ARGUMENTS["statement"]]
    parameters = fake.broker.sent[-1].json()["parameters"]
    assert parameters == {
        "MULTI_STATEMENT_COUNT": "1",
        "QUERY_TAG": '{"team":"finance"} ' + MARKER,
    }
    # A digest of the key names the call, never the key; another call's differs.
    assert KEY not in MARKER
    assert call_tag("another-call") != MARKER


def test_a_user_without_a_tag_gets_the_marker_alone_and_queries_arent_tagged() -> None:
    fake = _Snowflake()
    asyncio.run(_execute(fake).run(context(idempotency_key=KEY), ARGUMENTS))
    assert fake.broker.sent[-1].json()["parameters"]["QUERY_TAG"] == MARKER

    fake = _Snowflake(tag="etl")
    [query] = snowflake.tools(fake.broker.client)
    asyncio.run(query.run(context(idempotency_key=KEY), {"statement": "select 1"}))
    asyncio.run(_execute(fake).run(context(), {"statement": "delete from t"}))
    # Neither a read-only query nor a call without a key reads the tag or sets one.
    assert fake.statements() == ["select 1", "delete from t"]
    assert all("QUERY_TAG" not in sent.json()["parameters"] for sent in fake.broker.sent)


def test_a_tag_with_no_room_for_the_marker_is_left_as_the_author_set_it() -> None:
    room = MAX_QUERY_TAG_CHARACTERS - len(MARKER) - 1
    assert tagged("t" * room, MARKER) == "t" * room + " " + MARKER
    assert tagged("t" * (room + 1), MARKER) is None

    fake = _Snowflake(tag="t" * (room + 1))
    result = asyncio.run(_execute(fake).run(context(idempotency_key=KEY), ARGUMENTS))
    assert not result.is_error
    assert "QUERY_TAG" not in fake.broker.sent[-1].json()["parameters"]

    # The lookup then can't find it, and says the call can't be looked up.
    fake.reads = [_history(4), _history(9)]
    assert _unknown(_reconcile(fake)) == "unsupported"


def test_a_tag_that_cant_be_read_fails_the_call_before_its_statement_runs() -> None:
    def connector(sent: Sent) -> Answer:
        return Answer(status=422, body={"code": "002003", "message": "No access."})

    broker = FakeBroker(connector)
    [_, execute] = snowflake.tools(broker.client, include_writes=True)
    result = asyncio.run(execute.run(context(idempotency_key=KEY), ARGUMENTS))

    assert result.is_error
    assert [sent.json()["statement"] for sent in broker.sent] == [SHOW]


def test_a_lookup_finds_the_statement_from_the_dispatch_time_and_only_reads() -> None:
    fake = _Snowflake(reads=[_history(3, _statement())])
    result = _reconcile(fake)

    assert (result.outcome, result.observation) == ("completed", "sent")
    assert result.receipt is not None and result.receipt.structured == {
        "statement_handle": HANDLE,
        "execution_status": "SUCCESS",
        "error_code": None,
    }
    [read] = fake.statements()
    micros = int(DISPATCHED.timestamp()) * 1_000_000
    assert f"END_TIME_RANGE_START => TO_TIMESTAMP_LTZ({micros}, 6)" in read
    assert f"ENDSWITH(query_tag, '{MARKER}')" in read
    # A CALL's own statements carry its tag and start after it: the earliest is the call's.
    assert "ORDER BY start_time LIMIT 1" in read
    assert f"RESULT_LIMIT => {QUERY_HISTORY_RESULT_LIMIT}" in read
    # In the database the call ran in, where INFORMATION_SCHEMA is read.
    assert fake.broker.sent[0].json()["database"] == "SALES"
    assert all(sent.slot == "snowflake-write" for sent in fake.broker.sent)


def test_a_statement_stamped_before_the_dispatch_time_is_still_found() -> None:
    # Snowflake's clock behind ours: the statement ended "before" the call was dispatched.
    fake = _Snowflake(reads=[_history(5), _history(40, _statement())])
    assert _reconcile(fake).outcome == "completed"
    since, before = fake.statements()
    assert "END_TIME_RANGE_START" in since and "END_TIME_RANGE_END" in before


def test_without_a_dispatch_time_the_latest_history_is_read_once() -> None:
    fake = _Snowflake(reads=[_history(5)])
    assert _unknown(_reconcile(fake, dispatched_at=None, arguments=None)) == "not_found"
    history, tag = fake.statements()
    assert "END_TIME_RANGE" not in history and tag == SHOW
    # Without the call's arguments, the toolkit's own database.
    assert fake.broker.sent[0].json()["database"] == "OPS"


def test_a_failed_statement_settles_the_call_failed_and_a_running_one_waits() -> None:
    failed = _reconcile(
        _Snowflake(reads=[_history(3, _statement("FAILED_WITH_ERROR", error_code="100035"))])
    )
    assert (failed.outcome, failed.observation) == ("failed", "partial")
    assert failed.receipt is not None and failed.receipt.outcome == "failed"
    assert failed.receipt.structured == {
        "statement_handle": HANDLE,
        "execution_status": "FAILED_WITH_ERROR",
        "error_code": "100035",
    }

    running = _reconcile(_Snowflake(reads=[_history(3, _statement("RUNNING"))]))
    assert _unknown(running) == "not_found" and running.retryable


def test_a_history_past_one_reads_limit_or_a_refused_read_is_incomplete() -> None:
    fake = _Snowflake(reads=[_history(QUERY_HISTORY_RESULT_LIMIT)])
    with pytest.raises(StatementLookupIncomplete, match="more than the 10000"):
        _reconcile(fake)

    fake = _Snowflake(reads=[Answer(status=422, body={"code": "002003", "message": "No."})])
    with pytest.raises(StatementLookupIncomplete, match="No."):
        _reconcile(fake)


def test_a_receipt_is_checked_against_the_statement_the_tag_names() -> None:
    found = _Snowflake(reads=[_history(3, _statement())])
    assert _reconcile(found, _receipt(HANDLE)).outcome == "completed"

    other = _Snowflake(
        reads=[_history(3, _statement(handle="01b2c3d4-0000-1111-0000-0000000000aa"))]
    )
    assert _unknown(_reconcile(other, _receipt(HANDLE))) == "conflict"
    missing = _Snowflake(reads=[_history(3), _history(3)])
    assert _unknown(_reconcile(missing, _receipt(HANDLE))) == "conflict"
    bad = _Snowflake()
    assert _unknown(_reconcile(bad, _receipt("no handle; drop table"))) == "conflict"
    assert not bad.broker.sent
