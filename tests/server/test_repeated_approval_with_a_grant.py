"""An approval that came with a grant, repeated after the process that took it stopped.

A repeat finishes the approved call and gives no more than the first request did.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from tests.runtime.authorization_grant_support import (
    OWNER,
    GatedPolicy,
    Harness,
    _command_turn,
)
from tests.server.test_tool_authorization_grant_routes import _approve_body, _client

from cayu import EventType
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolAuthorizationGrantError,
    ToolAuthorizationGrantRequest,
    ToolAuthorizationGrantScopeKind,
    ToolAuthorizationGrantStatus,
)
from cayu.approvals.authorization_grants import TOOL_AUTHORIZATION_GRANT_METADATA_KEY
from cayu.budgets import RunLimits
from cayu.runtime import _approval_support as approval_support
from cayu.server.authorization_grants import GRANT_ID_HEADER
from cayu.sessions.memory import InMemorySessionStore
from cayu.vaults import StaticVault

# The approval expires after one minute and the grant after three.
REPEATED = {"in time": 0.5, "after the approval expired": 2, "after the grant ended": 5}
TERMS = ToolAuthorizationGrantRequest(
    scope=ToolAuthorizationGrantScopeKind.SESSION, expires_in_seconds=180
)


class _ForAMinute(GatedPolicy):
    async def authorize(self, request):
        asked = await super().authorize(request)
        return asked.model_copy(update={"approval_expires_in_seconds": 60})


class _StopsOnce(InMemorySessionStore):
    invocation_lifecycle_command_version = 1
    stopped = False

    async def append_events(self, session_id, events):
        if not self.stopped and any(e.type == EventType.TOOL_CALL_APPROVED for e in events):
            self.stopped = True
            raise ConnectionError("the process stopped before it recorded the approval")
        await super().append_events(session_id, events)


def _harness(tmp_path, **options) -> Harness:
    return Harness(
        tmp_path,
        turns=_command_turn("call_1", ["ls"]),
        then=_ForAMinute(),
        sessions=_StopsOnce(),
        app_clock=True,
        **options,
    )


def _request(pending, metadata) -> ToolApprovalRequest:
    return ToolApprovalRequest(
        session_id="s1",
        approval_id=pending.approval_id,
        tool_round_id=pending.tool_round_id,
        tool_call_id=pending.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
        resolved_by=OWNER,
        metadata=metadata,
    )


class _Python:
    """The library's calls; what they refuse is raised."""

    def __init__(self, harness: Harness, metadata=None) -> None:
        self._harness, self._metadata = harness, metadata or {}

    def _collect(self, stream) -> None:
        async def collect():
            async for _ in stream:
                pass

        asyncio.run(collect())

    def _request(self, pending) -> ToolApprovalRequest:
        return _request(pending, self._metadata)

    def with_grant(self, pending, scope=TERMS.scope) -> None:
        terms = TERMS.model_copy(update={"scope": scope})
        self._collect(self._harness.service.approve_and_grant(self._request(pending), terms))

    def plain(self, pending) -> None:
        self._collect(self._harness.app.resolve_tool_approval(self._request(pending)))

    def refused(self, pending, scope=TERMS.scope, because="revoked") -> None:
        with pytest.raises(ToolAuthorizationGrantError, match=because):
            self.with_grant(pending, scope)


class _Http:
    """The two routes; a grant is named in the answer when there is one."""

    def __init__(self, harness: Harness, metadata=None) -> None:
        self._harness, self._client = harness, _client(harness)
        self._metadata = metadata or {}

    def _post(self, path, body):
        return self._client.post(path, json=body, headers={"x-test-subject": "owner"})

    def _approve(self, pending, scope=TERMS.scope):
        body = {**_approve_body(pending, expires_in_seconds=180), "metadata": self._metadata}
        body["grant"]["scope"] = scope.value
        return self._post("/api/tool-authorization-grants/approve", body)

    def with_grant(self, pending, scope=TERMS.scope) -> None:
        answer = self._approve(pending, scope)
        assert answer.status_code == 200, answer.text
        grants = asyncio.run(self._harness.service.list_grants())
        assert answer.headers.get(GRANT_ID_HEADER) == (grants[0].grant_id if grants else None)

    def plain(self, pending) -> None:
        body = {**_approve_body(pending), "decision": "approve", "metadata": self._metadata}
        del body["grant"]
        answer = self._post("/api/tool-approvals/resolve", body)
        assert answer.status_code == 200, answer.text

    def refused(self, pending, scope=TERMS.scope, because="revoked") -> None:
        answer = self._approve(pending, scope)
        assert answer.status_code == 409 and GRANT_ID_HEADER not in answer.headers
        assert because in answer.json()["detail"]


@pytest.mark.parametrize("caller", [_Python, _Http])
@pytest.mark.parametrize("route", ["with grant", "plain"])
@pytest.mark.parametrize("repeated", REPEATED)
@pytest.mark.parametrize("grant", ["kept", "lost", "revoked", "revoked and lost"])
def test_a_repeated_approval_gives_no_more_than_the_first_one(
    tmp_path, caller, route, repeated, grant
) -> None:
    harness = _harness(tmp_path)
    service, ask = harness.service, caller(harness)
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    ask.with_grant(pending)
    assert harness.sessions.stopped and harness.tool.calls == []
    (first,) = asyncio.run(service.list_grants())
    assert first.status is ToolAuthorizationGrantStatus.STAGED
    if "revoked" in grant:
        first = asyncio.run(service.revoke(first.grant_id, actor=OWNER))
    if "lost" in grant:
        harness.grants._grants.clear()
    harness.clock.now += timedelta(minutes=REPEATED[repeated])
    asyncio.run(service.reconcile_staged())

    if route == "with grant" and grant == "revoked":
        ask.refused(pending)
        assert harness.tool.calls == []
        assert asyncio.run(service.list_grants()) == (first,)
        # The call itself was approved, and approving it without a grant finishes it.
    if route == "plain" or grant == "revoked":
        ask.plain(pending)
        asyncio.run(service.reconcile_staged())
    else:
        ask.with_grant(pending)
    assert harness.tool.calls == [{"argv": ["ls"]}]
    # Its answer may be lost too. Whichever way the call was finished, a repeat finds it.
    ask.plain(pending)
    if grant == "revoked":
        ask.refused(pending)
    else:
        ask.with_grant(pending)
    assert harness.tool.calls == [{"argv": ["ls"]}]

    grants = asyncio.run(service.list_grants())
    usable = asyncio.run(service.list_applicable(session_id="s1"))
    if grant != "kept":
        assert grants == ((first,) if grant == "revoked" else ()) and usable == ()
        return
    (after,) = grants
    assert after.status is ToolAuthorizationGrantStatus.ACTIVE
    assert (after.created_at, after.expires_at) == (first.created_at, first.expires_at)
    assert bool(usable) is (repeated != "after the grant ended")


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("caller", [_Python, _Http])
@pytest.mark.parametrize("first", ["plain", "with_grant"])
def test_a_grant_that_the_decision_did_not_ask_for_is_refused(
    tmp_path, caller, first, closed
) -> None:
    harness = _harness(tmp_path)
    ask = caller(harness)
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    getattr(ask, first)(pending)
    assert harness.sessions.stopped and harness.tool.calls == []
    if closed:
        getattr(ask, first)(pending)
    harness.grants._grants.clear()
    done = list(harness.tool.calls)
    assert len(done) == closed

    # A plain approval asked for none, and this one for a grant of its session.
    kind = "session" if first == "plain" else "workspace"
    because = "is not pending" if closed else "was decided without this grant"
    ask.refused(pending, scope=ToolAuthorizationGrantScopeKind(kind), because=because)
    assert harness.tool.calls == done and asyncio.run(harness.service.list_grants()) == ()
    ask.plain(pending)
    assert harness.tool.calls == [{"argv": ["ls"]}]


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("scope", ToolAuthorizationGrantScopeKind)
@pytest.mark.parametrize("caller", [_Python, _Http])
@pytest.mark.parametrize("audit", ["whole", "with a vault", "cut off", "cut off without the grant"])
def test_a_repeat_is_recognised_whatever_the_approvals_event_shows(
    tmp_path, monkeypatch, audit, caller, scope, closed
) -> None:
    # The event is for people: long metadata is cut there, with a vault or without.
    if audit == "cut off without the grant":
        # As an earlier release stored it, which let long metadata push Cayu's keys out.
        bounded = approval_support.bounded_resolution_metadata_payload

        def without_the_grant(metadata, **options):
            kept = {
                key: value
                for key, value in metadata.items()
                if key != TOOL_AUTHORIZATION_GRANT_METADATA_KEY
            }
            return bounded(kept, **options)

        monkeypatch.setattr(
            approval_support, "bounded_resolution_metadata_payload", without_the_grant
        )
    vault = StaticVault({"key": "obviously-fake"}) if audit == "with a vault" else None
    harness = _harness(tmp_path, vault=vault)
    note = {"checks": "x" * 12 * 1024} if audit.startswith("cut off") else {"checks": "x"}
    ask = caller(harness, note)
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    ask.with_grant(pending, scope)
    if closed:
        ask.with_grant(pending, scope)
    assert len(harness.tool.calls) == closed
    harness.grants._grants.clear()

    ask.with_grant(pending, scope)
    ask.plain(pending)
    assert harness.tool.calls == [{"argv": ["ls"]}]
    assert asyncio.run(harness.service.list_grants()) == ()
    events = asyncio.run(harness.sessions.load_events("s1"))
    (approved,) = [event for event in events if event.type == EventType.TOOL_CALL_APPROVED]
    shown = TOOL_AUTHORIZATION_GRANT_METADATA_KEY in approved.payload["metadata"]
    assert shown is (audit != "cut off without the grant")
    assert approved.payload.get("metadata_truncated", False) is audit.startswith("cut off")


@pytest.mark.parametrize("caller", [_Python, _Http])
def test_a_repeat_is_recognised_after_a_run_limit_closed_the_approval(tmp_path, caller) -> None:
    vault = StaticVault({"key": "obviously-fake"})
    harness = _harness(tmp_path, vault=vault)
    harness.clock.now = datetime.now(UTC)  # The session's age is by its store's clock.
    ask = caller(harness)
    limits = RunLimits(max_elapsed_seconds=600, scope="session")
    asyncio.run(harness.run("s1", limits=limits))
    pending = asyncio.run(harness.pending("s1"))
    ask.with_grant(pending)
    harness.clock.now += timedelta(minutes=30)
    ask.with_grant(pending)
    harness.grants._grants.clear()
    closing = f"approval-close:{pending.approval_id}"
    close = asyncio.run(harness.sessions.load_runtime_publication_receipt("s1", closing))
    assert close.intent["decision"] == "limit_reached"

    ask.with_grant(pending)
    ask.plain(pending)
    assert harness.tool.calls == []


def test_an_approval_that_another_person_repeats_is_not_the_same_one(tmp_path) -> None:
    harness = _harness(tmp_path)
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    _Http(harness).with_grant(pending)
    body = {**_approve_body(pending), "decision": "approve"}
    del body["grant"]
    answer = _client(harness).post(
        "/api/tool-approvals/resolve", json=body, headers={"x-test-subject": "intruder"}
    )
    assert "claimed with a different resolution request" in answer.text
    assert harness.tool.calls == []
