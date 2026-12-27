"""``finish_tool_approval`` does what the equal request would do, wherever the process died."""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import shutil
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.session_store_conformance.support import _open_store
from tests.core.test_finish_tool_approval import NOW, REQUEST, SESSION, _another, _Host

from cayu import EventType, deadlines
from cayu.approvals import ToolApprovalFinishRefused, ToolAuthorizationGrantScope
from cayu.approvals.authorization_grant_service import _approval_request_with_marker
from cayu.budgets import BudgetLimit, RunLimits
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.context.structured_output import StructuredOutputSpec
from cayu.context.thinking import ThinkingConfig
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.providers.base import ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._stored_approval import LATEST_FIELDS
from cayu.sessions.records import SessionStatusConflict
from cayu.tools.base import ToolEffect
from cayu.vaults.redaction import SecretRedactor

# Obviously fake; the short one is found inside a word only by the strictest check.
LONG, SHORT = "obviously-fake-secret", "zq47xw"
SECRETS = {"secret_redactor": SecretRedactor([LONG, SHORT])}
LIMIT = ExecutionDeadline(expires_at=datetime(2090, 1, 1, tzinfo=UTC))
LOOK = [ModelStreamEvent.tool_call(id="look-1", name="look", arguments={})]

E = EventType
POINTS = {
    "approve": [
        "claimed",
        (E.SESSION_RESUMED, 1),
        (E.TOOL_CALL_APPROVED, 1),
        (E.TOOL_CALL_APPROVED, 2),
        "prepared",
        (E.TOOL_CALL_STARTED, 1),
        (E.TOOL_CALL_STARTED, 2),
        "staged",
        (E.TOOL_CALL_COMPLETED, 1),
        (E.TOOL_CALL_COMPLETED, 2),
        "closed",
    ],
    "deny": [
        "claimed",
        (E.SESSION_RESUMED, 1),
        "staged",
        (E.TOOL_CALL_APPROVAL_DENIED, 1),
        (E.TOOL_CALL_APPROVAL_DENIED, 2),
        "closed",
    ],
}


PLAIN = {"metadata": {"invoice": "7"}}
VARIANTS = {
    "deadline": {"fields": {**PLAIN, "execution_deadline": LIMIT}},
    "late": {"fields": PLAIN, "expires": 60, "later": timedelta(minutes=2)},
    "reason": {"fields": {**PLAIN, "reason": f"Pay {SHORT} now, {LONG}."}, **SECRETS},
    # Approving and remembering: the grant service marks the request's metadata.
    "grant": {"fields": PLAIN, "remember": True},
    "secret": {"fields": {"metadata": {f"pin-{SHORT}": LONG}}, **SECRETS},
    "settings": {
        "fields": {**PLAIN, "max_steps": 9, "limits": RunLimits(max_tool_calls=7)},
        "asked": {"max_steps": 9, "limits": RunLimits(max_tool_calls=7)},
    },
}


REFUSED = {"late": "expired", "secret": "request_held_secret"}
# Its secrets can't be put back, so what was not started by then is never run.
BLOCKED = ("staged", "dynamic")


def _cases():
    """Each point with two calls that have an outside effect, then what differs elsewhere."""

    for decision, points in POINTS.items():
        for point in points:
            yield decision, point, 2, None, ToolEffect.EXTERNAL, None
        for point, factory in (("claimed", None), ("staged", "dynamic"), ("closed", "dynamic")):
            yield decision, point, 2, factory, ToolEffect.IDEMPOTENT, None
        for variant in VARIANTS:
            if variant == "grant" and decision == "deny":
                continue
            late = 3 if decision == "approve" else 2
            for point in points[: late if variant == "late" else 1]:
                yield decision, point, 1, None, ToolEffect.IDEMPOTENT, variant


def _comparable(host, events, session, checkpoint):
    """All that lasts of a session, without what differs between any two runs."""

    known: dict[str, str] = {}

    def named(match) -> str:
        return known.setdefault(match[0], f"id-{len(known)}")

    kept = []
    for event in events:
        payload = {
            key: value for key, value in event.payload.items() if key not in ("finished_by",)
        }
        if isinstance(payload.get("resolved_by"), dict):
            payload["resolved_by"] = {**payload["resolved_by"], "claims": None}
        kept.append([event.type.value, event.tool_name, payload])
    requests = [request.model_dump(mode="json") for request in host.provider.requests]
    text = json.dumps(
        {
            "events": kept,
            "ran": host.seen,
            "model": requests,
            "status": session.status.value,
            "deadline": str(session.execution_deadline.expires_at).split("+")[0],
            "checkpoint": sorted(checkpoint or {}),
        },
        default=str,
    )
    text = re.sub(r"\d{4}-\d\d-\d\dT[\d:.]+(Z|\+00:00)", "time", text)
    text = re.sub(
        r"[0-9a-f]{64}|[0-9a-f]{32}|[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", named, text
    )
    text = re.sub(r'"[a-z_]*(_ms|_seconds)": [\d.]+', "", text)
    return json.loads(re.sub(r",\s*(?=[,}])|(?<=\{)\s*,", "", text))


async def _both(
    tmp_path,
    decision,
    point,
    calls,
    fields,
    later=timedelta(),
    asked=None,
    remember=False,
    **options,
):
    """Die at ``point``, then continue one copy with the request and the other without."""

    first = tmp_path / "request"
    first.mkdir()
    host = _Host(await _open_store(("sqlite", first, None)), calls=calls, **options)
    await host.ask(**(asked or {}))
    request = await host.request(decision, **fields)
    if remember:
        scope = ToolAuthorizationGrantScope(kind="session", id=SESSION)
        request = _approval_request_with_marker(request, grant_id="grant-1", scope=scope)
    at, count = point if isinstance(point, tuple) else (point, 1)
    await host.resolve_and_die(request, at, count)
    before = [args["amount"] for args in host.paid]
    second = tmp_path / "finish"
    shutil.copytree(first, second)
    results = []
    for folder in (first, second):
        host = _another(("sqlite", folder, None), calls=calls, now=NOW + later, **options)
        host.provider._responses = [[*LOOK, ModelStreamEvent.completed()], host.done]
        stored = json.dumps(await host.store.load_checkpoint(SESSION))
        assert LONG not in stored and SHORT not in stored
        await host.recover()
        checkpoint = await host.store.load_checkpoint(SESSION)
        raised = None
        try:
            if folder is first:
                async for _ in host.app.resolve_tool_approval(request):
                    pass
            else:
                await host.finish(request)
        except ToolApprovalFinishRefused as refused:
            assert host.seen == [] and await host.store.load_checkpoint(SESSION) == checkpoint
            raised = refused.refusal
        except Exception as error:
            raised = type(error).__name__
        events = await host.store.load_events(SESSION)
        session = await host.store.load(SESSION)
        after = await host.store.load_checkpoint(SESSION)
        results.append((raised, _comparable(host, events, session, after)))
        await host.app.aclose()
    return before, *results


def _lines(value) -> list[str]:
    return json.dumps(value, indent=1, sort_keys=True).splitlines()


def _difference(wanted, got) -> str:
    return "\n".join(difflib.unified_diff(_lines(wanted), _lines(got), "request", "finish", n=1))


def _case_id(case):
    decision, point, calls, factory, effect, variant = case
    at = point if isinstance(point, str) else f"{point[0].value}-{point[1]}"
    return f"{decision}-{at}-{calls}-{factory}-{effect.value}-{variant}"


async def _compare(tmp_path, case) -> None:
    decision, point, calls, factory, effect, variant = case
    options = {"fields": PLAIN, **VARIANTS.get(variant, {})}
    before, (raised, wanted), (refused, got) = await _both(
        tmp_path, decision, point, calls, factory=factory, effect=effect, **options
    )
    if refused is not None:
        expected = "already_started" if "started" in _case_id(case) else REFUSED.get(variant)
        assert refused == expected and (variant, decision) != ("late", "deny")
        return
    assert refused == raised and variant != "secret"
    assert _lines(got) == _lines(wanted), _difference(wanted, got)
    # Being equal isn't enough: it is also what the person decided.
    ran = before + [args["amount"] for name, args, *_ in got["ran"] if name == "pay"]
    left_out = {1} if point == "prepared" else {2} if (point, factory) == BLOCKED else set()
    due = set(range(1, calls + 1)) - left_out if decision == "approve" else set()
    assert sorted(ran) == sorted(due)
    kinds = [kind for kind, *_ in got["events"]]
    assert E.TOOL_CALL_APPROVAL_EXPIRED.value not in kinds


@pytest.mark.parametrize("case", list(_cases()), ids=_case_id)
def test_a_finish_does_what_the_equal_request_does(tmp_path, case) -> None:
    asyncio.run(_compare(tmp_path, case))


LATER = ExecutionDeadline(expires_at=datetime(2091, 1, 1, tzinfo=UTC))
PRICE = ModelPrice.fixed(
    provider_name="example",
    model="test",
    input_per_million="1",
    output_per_million="1",
)
SETTINGS = {
    "max_steps": 9,
    "limits": RunLimits(max_tool_calls=7),
    "budget_limits": (
        BudgetLimit(max_estimated_cost=5, pricing=PriceBook(prices=(PRICE,)), allow_unpriced=True),
    ),
    "retry_policy": RetryPolicy(max_attempts=2),
    "structured_output": StructuredOutputSpec(name="done", json_schema={"type": "object"}),
    "thinking": ThinkingConfig(effort="low"),
}
# What the first request said and what its equal retry said instead.
CHANGES = {
    "shorter": ({"execution_deadline": LATER}, {"execution_deadline": LIMIT}),
    "longer": ({"execution_deadline": LIMIT}, {"execution_deadline": LATER}),
    "added": ({}, {"execution_deadline": LIMIT}),
    "removed": ({"execution_deadline": LIMIT}, {}),
    "all-added": ({}, {**SETTINGS, "execution_deadline": LIMIT}),
    "all-removed": ({**SETTINGS, "execution_deadline": LIMIT}, {}),
}
BEFORE_A_CALL = ("claimed", "timed", E.SESSION_RESUMED, E.TOOL_CALL_APPROVED)


def _retries():
    """A changed deadline lost at every write, and the other changes on both sides of one."""

    for ended in (*BEFORE_A_CALL, "closed-stream"):
        for lost in BEFORE_A_CALL:
            yield "shorter", ended, lost
    for change in CHANGES:
        if change != "shorter":
            yield change, "claimed", "claimed"
            yield change, E.SESSION_RESUMED, E.SESSION_RESUMED
            yield change, "closed-stream", "claimed"


def test_the_changes_cover_every_field_an_equal_request_may_change() -> None:
    assert set(CHANGES["all-added"][1]) == set(CHANGES["all-removed"][0]) == set(LATEST_FIELDS)


@pytest.mark.parametrize(("change", "ended", "lost"), list(_retries()))
def test_a_finish_does_what_the_latest_equal_request_does(tmp_path, change, ended, lost) -> None:
    async def scenario():
        first, second = ({**PLAIN, **fields} for fields in CHANGES[change])
        folder = tmp_path / "request"
        folder.mkdir()
        host = _Host(await _open_store(("sqlite", folder, None)))
        await host.ask(**(SETTINGS if change.startswith("all") else {}))
        request, retry = await host.request(**first), await host.request(**second)
        if ended == "closed-stream":
            await host.resolve_and_close(request, E.SESSION_RESUMED)
        else:
            await host.resolve_and_die(request, ended)
            host = _another(("sqlite", folder, None))
            await host.recover()
        await host.resolve_and_die(retry, lost)
        copied = tmp_path / "finish"
        shutil.copytree(folder, copied)
        results = []
        for place in (folder, copied):
            host = _another(("sqlite", place, None))
            host.provider._responses = [host.done, host.done]
            await host.recover()
            if place is folder:
                async for _ in host.app.resolve_tool_approval(retry):
                    pass
            else:
                kept = (await host.store.load_checkpoint(SESSION))[REQUEST]["request"]
                said = retry.model_dump(mode="json", include=set(LATEST_FIELDS))
                assert {name: kept.get(name) for name in said} == said
                await host.finish(retry)
            assert [name for name, *_ in host.seen] == ["pay"]
            deadline = second.get("execution_deadline")
            if deadline is not None:
                assert host.seen[0][-1] == str(deadline.expires_at).split("+")[0]
            state = (
                await host.store.load_events(SESSION),
                await host.store.load(SESSION),
                await host.store.load_checkpoint(SESSION),
            )
            results.append(_comparable(host, *state))
            await host.app.aclose()
        wanted, got = results
        assert _lines(got) == _lines(wanted), _difference(wanted, got)

    asyncio.run(scenario())


@pytest.mark.parametrize("ended", ["closed-stream", "claimed", E.TOOL_CALL_APPROVED])
def test_a_deadline_that_a_retry_shortened_and_that_passed_runs_nothing(
    tmp_path, monkeypatch, ended
) -> None:
    class TwoHoursLater(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(hours=2)

    async def scenario():
        case = ("sqlite", tmp_path, None)
        host = _Host(await _open_store(case))
        await host.ask()
        request = await host.request(**PLAIN, execution_deadline=LIMIT)
        if ended == "closed-stream":
            await host.resolve_and_close(request, E.SESSION_RESUMED)
        else:
            await host.resolve_and_die(request, ended)
            host = _another(case)
            await host.recover()
        soon = ExecutionDeadline(expires_at=datetime.now(UTC) + timedelta(hours=1))
        retry = request.model_copy(update={"execution_deadline": soon})
        await host.resolve_and_die(retry, E.SESSION_RESUMED)
        monkeypatch.setattr(deadlines, "datetime", TwoHoursLater)
        host = _another(case)
        await host.recover()
        with pytest.raises(ExecutionDeadlineExceeded):
            await host.finish(request)
        assert host.paid == []
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("why", ["different", "late", "race"])
def test_a_retry_that_is_not_accepted_changes_nothing_stored(tmp_path, why) -> None:
    async def scenario():
        case = ("sqlite", tmp_path, None)
        host = _Host(await _open_store(case))
        await host.ask()
        request = await host.request(**PLAIN, execution_deadline=LIMIT)
        await host.resolve_and_die(request, "claimed")
        host = _another(case)
        await host.recover()
        before = (await host.store.load_checkpoint(SESSION))[REQUEST]
        change = {"execution_deadline": LATER}
        if why == "different":  # Another reason is another decision.
            change["reason"] = "Something else."
        if why == "late":
            passed = datetime.now(UTC) - timedelta(seconds=1)
            change["execution_deadline"] = ExecutionDeadline(expires_at=passed)
        retry = request.model_copy(update=change)
        if why == "race":  # Another process claims between this one's read and its claim.
            store = host.app._runtime_session_store
            apply = store.apply_invocation_lifecycle_command
            winner = _another(case)

            async def beaten(command):
                store.apply_invocation_lifecycle_command = apply
                await winner.resolve_and_die(request, "claimed")
                return await apply(command)

            store.apply_invocation_lifecycle_command = beaten
        refused, last = False, None
        try:
            async for event in host.app.resolve_tool_approval(retry):
                last = event
        except (ExecutionDeadlineExceeded, SessionStatusConflict):
            refused = True
        # Another decision is refused inside a run, which its stream reports.
        assert refused is (why != "different")
        assert refused or "conflict" in last.payload["error"] or "claimed" in last.payload["error"]
        assert (await host.store.load_checkpoint(SESSION))[REQUEST] == before
        assert host.paid == []
        await host.app.aclose()

    asyncio.run(scenario())
