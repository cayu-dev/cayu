"""Authenticated HTTP lifecycle for durable tool authorization grants."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from tests.runtime.authorization_grant_support import Harness, _command_turn
from tests.server.server_test_support import _sse_frames

from cayu.approvals import ProcessCommandGrantMatcher, ToolArgumentReview
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.server.authorization_grants import ToolAuthorizationGrantServer


def _auth(request: Request) -> AuthContext:
    subject = request.headers.get("x-test-subject")
    if not subject:
        raise HTTPException(status_code=401, detail="unauthenticated")
    return AuthContext(subject=subject, tenant="acme")


async def _owner_reads(principal: AuthContext, grant) -> bool:
    return principal.subject in {"owner", "intruder"}


def _server(harness: Harness):
    return create_server(
        harness.app,
        config=ServerConfig.protected(_auth),
        tool_authorization_grants=ToolAuthorizationGrantServer(
            harness.service, authorize_read=_owner_reads
        ),
    )


def _client(harness: Harness) -> TestClient:
    return TestClient(_server(harness))


def _approve_body(pending, **grant) -> dict:
    return {
        "session_id": "s1",
        "approval_id": pending.approval_id,
        "tool_round_id": pending.tool_round_id,
        "tool_call_id": pending.tool_call_id,
        "reason": "routine",
        "grant": {"scope": "session", **grant},
    }


def test_grant_routes_require_authentication_and_trusted_actor(tmp_path) -> None:
    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    client = _client(harness)
    path = "/api/tool-authorization-grants/approve"

    assert client.get("/api/tool-authorization-grants").status_code == 401
    assert client.post(path, json=_approve_body(pending)).status_code == 401
    spoofed = {**_approve_body(pending), "resolved_by": {"subject": "owner"}}
    assert (
        client.post(path, json=spoofed, headers={"x-test-subject": "intruder"}).status_code == 422
    )
    smuggled = _approve_body(pending)
    smuggled["grant"]["tool_name"] = "other"
    assert client.post(path, json=smuggled, headers={"x-test-subject": "owner"}).status_code == 422

    denied = client.post(path, json=_approve_body(pending), headers={"x-test-subject": "intruder"})
    assert denied.status_code == 403
    assert asyncio.run(harness.service.list_grants()) == ()
    assert asyncio.run(harness.pending("s1")).approval_id == pending.approval_id
    assert harness.tool.calls == []


def test_inbox_access_rule_refuses_approving_with_a_grant(tmp_path) -> None:
    scopes = []

    async def not_owner(principal: AuthContext, item) -> bool:
        scopes.append(item)
        return principal.subject != "owner"

    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    server = create_server(
        harness.app,
        config=ServerConfig.protected(_auth),
        tool_authorization_grants=ToolAuthorizationGrantServer(
            harness.service, authorize_read=_owner_reads
        ),
        inbox_access=not_owner,
    )

    refused = TestClient(server).post(
        "/api/tool-authorization-grants/approve",
        json=_approve_body(pending),
        headers={"x-test-subject": "owner"},
    )

    assert refused.status_code == 404
    assert len(scopes) == 1
    [action] = asyncio.run(harness.app.session_store.query_pending_actions()).actions
    assert scopes[0].attention_id == action.attention_id
    assert scopes[0].session_id == "s1"
    assert scopes[0].kind == "approval"
    assert asyncio.run(harness.service.list_grants()) == ()
    assert asyncio.run(harness.pending("s1")).approval_id == pending.approval_id
    assert harness.tool.calls == []


@pytest.mark.parametrize("limited", [True, False])
def test_approving_with_a_grant_says_what_knowledge_was_withheld(tmp_path, limited) -> None:
    from cayu.knowledge.reliance import KnowledgeRelianceNow, KnowledgeReliedOnNow

    async def approvals_only(principal: AuthContext, item) -> bool:
        return item.kind == "approval"

    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    hidden = KnowledgeRelianceNow(
        approval_id=pending.approval_id,
        revisions=(
            KnowledgeReliedOnNow(
                entry_id="guidance",
                revision=1,
                store_id="e" * 32,
                shown_as=("text",),
                session_id="s1",
                state="current",
            ),
        ),
        complete=True,
    )
    told = []

    async def read(session_id, approval_id, withheld_from_approver, *_deadline):
        told.append(
            None if withheld_from_approver is None else await withheld_from_approver(hidden)
        )

    harness.app._recovery_coordinator.approval_knowledge = read
    server = create_server(
        harness.app,
        config=ServerConfig.protected(_auth),
        tool_authorization_grants=ToolAuthorizationGrantServer(
            harness.service, authorize_read=_owner_reads
        ),
        inbox_access=approvals_only if limited else None,
    )
    answer = TestClient(server).post(
        "/api/tool-authorization-grants/approve",
        json=_approve_body(pending),
        headers={"x-test-subject": "owner"},
    )
    assert answer.status_code == 200, answer.text
    assert told == [True if limited else None]


def test_a_grant_approval_that_names_other_knowledge_leaves_no_grant_behind(
    tmp_path, monkeypatch
) -> None:
    from cayu.knowledge import _approved_call_check
    from cayu.knowledge.reliance import KnowledgeRelianceNow
    from cayu.server import _inbox_reliance

    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    asked = []
    unread = [True]

    async def relied_on(_app, session_id, approval_id):
        if unread:
            unread.clear()
            raise ConnectionError("the store is away")
        asked.append((session_id, approval_id))
        return KnowledgeRelianceNow(approval_id=approval_id, revisions=(), complete=True)

    async def relied_on_now(app, session_id, approval_id, **_):
        return await relied_on(app, session_id, approval_id)

    monkeypatch.setattr(_inbox_reliance, "knowledge_relied_on", relied_on)
    monkeypatch.setattr(_approved_call_check, "knowledge_relied_on", relied_on_now)
    client = _client(harness)
    owner = {"x-test-subject": "owner"}

    def approve(seen: str, **grant):
        return client.post(
            "/api/tool-authorization-grants/approve",
            json={**_approve_body(pending, **grant), "knowledge_seen": seen},
            headers=owner,
        )

    # The first try's read fails; the second finds other knowledge.
    for _ in range(2):
        refused = approve("0" * 64, justification="the first terms")
        assert refused.status_code == 409, refused.text
        assert refused.json()["detail"]["code"] == "knowledge_changed"
    assert asyncio.run(harness.pending("s1")).approval_id == pending.approval_id
    listed = client.get("/api/tool-authorization-grants", headers=owner)
    assert listed.json()["grants"] == []

    shown = {"revisions": [], "in_doubt": False, "complete": True, "incomplete_because": []}
    current = _inbox_reliance._shown(**shown).digest
    stage, staged = harness.grants.stage, []

    async def stage_once(grant):
        # Once accepted, the approval doesn't wait on another write of its grant.
        assert not staged
        staged.append(grant)
        return await stage(grant)

    monkeypatch.setattr(harness.grants, "stage", stage_once)
    approved = approve(current, justification="other terms")
    assert approved.status_code == 200, approved.text
    assert set(asked) == {("s1", pending.approval_id)}
    listed = client.get("/api/tool-authorization-grants", headers=owner)
    [grant] = listed.json()["grants"]
    assert (grant["grant"]["status"], grant["grant"]["justification"]) == ("active", "other terms")


def test_grant_lifecycle_over_http(tmp_path) -> None:
    turns = _command_turn("call_1", ["ls"]) + _command_turn("call_2", ["ls"])
    harness = Harness(tmp_path, turns=turns)
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    client = _client(harness)
    owner = {"x-test-subject": "owner"}

    with client.stream(
        "POST",
        "/api/tool-authorization-grants/approve",
        json=_approve_body(pending, sampled_review_rate_bps=0, justification="unchanged"),
        headers=owner,
    ) as response:
        assert response.status_code == 200
        named = response.headers["x-cayu-tool-authorization-grant-id"]
        types = [frame["data"]["type"] for frame in _sse_frames(response) if "data" in frame]
    assert "tool.call.approved" in types
    assert harness.tool.calls == [{"argv": ["ls"]}]

    listed = client.get(
        "/api/tool-authorization-grants", params={"status": "active"}, headers=owner
    )
    assert listed.status_code == 200
    (view,) = listed.json()["grants"]
    grant_id = view["grant"]["grant_id"]
    # The accepted approval names the grant it made.
    assert named == grant_id
    assert view["effective_status"] == "active"
    assert view["grant"]["created_by"] == {
        "subject": "owner",
        "tenant": "acme",
        "source": "http_auth",
    }
    assert view["grant"]["origin"]["approval_id"] == pending.approval_id
    assert view["grant"]["matcher"] == {
        "kind": "process_command",
        "version": 1,
        "argv": ["ls"],
        "cwd": None,
        "private_inputs_digest": ProcessCommandGrantMatcher.from_arguments(
            {"argv": ["ls"]}
        ).private_inputs_digest,
    }

    later = asyncio.run(harness.run("s1"))
    assert "tool.call.approval_requested" not in [str(event.type) for event in later]
    uses = client.get(f"/api/tool-authorization-grants/{grant_id}/uses", headers=owner).json()
    assert [use["decision"] for use in uses["uses"]] == ["allowed"]

    forbidden = client.post(
        f"/api/tool-authorization-grants/{grant_id}/revoke",
        json={"reason": "not mine"},
        headers={"x-test-subject": "intruder"},
    )
    assert forbidden.status_code == 403
    revoked = client.post(
        f"/api/tool-authorization-grants/{grant_id}/revoke",
        json={"reason": "sampled errors"},
        headers=owner,
    )
    assert revoked.status_code == 200
    assert revoked.json()["effective_status"] == "revoked"
    assert client.get("/api/tool-authorization-grants/missing", headers=owner).status_code == 404


def test_grant_routes_are_declared_in_openapi_only_when_configured(tmp_path) -> None:
    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    paths = _server(harness).openapi()["paths"]
    assert {
        "/api/tool-authorization-grants",
        "/api/tool-authorization-grants/approve",
        "/api/tool-authorization-grants/{grant_id}",
        "/api/tool-authorization-grants/{grant_id}/uses",
        "/api/tool-authorization-grants/{grant_id}/revoke",
        "/api/tool-authorization-grants/{grant_id}/reconcile",
    } <= set(paths)
    plain = create_server(harness.app, config=ServerConfig.protected(_auth))
    assert not any("tool-authorization-grants" in path for path in plain.openapi()["paths"])
    with pytest.raises(ValueError, match="authenticated access"):
        create_server(
            harness.app,
            config=ServerConfig.local_development(),
            tool_authorization_grants=ToolAuthorizationGrantServer(
                harness.service, authorize_read=_owner_reads
            ),
        )


_GRANT_SNAPSHOT = Path(__file__).parent / "snapshots" / "tool-authorization-grants-openapi.json"


def _grant_contract(schema: dict) -> dict:
    """The grant routes and only the component schemas they reference."""

    from tests.server.test_server_contract import _openapi_contract_summary

    summary = _openapi_contract_summary(schema)
    paths = {
        path: item
        for path, item in summary["paths"].items()
        if path.startswith("/api/tool-authorization-grants")
    }
    components = summary["components"]
    selected: dict = {}
    pending = [paths]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/components/schemas/"):
                name = ref.rsplit("/", 1)[1]
                if name not in selected:
                    selected[name] = components[name]
                    pending.append(components[name])
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return {"paths": paths, "components": dict(sorted(selected.items()))}


def test_grant_routes_openapi_contract_matches_snapshot(tmp_path) -> None:
    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    schema = _server(harness).openapi()

    assert _grant_contract(schema) == json.loads(_GRANT_SNAPSHOT.read_text())


def test_grant_listing_pages_over_http_and_refuses_task_fields(tmp_path) -> None:
    from tests.runtime.test_tool_authorization_grant_hardening import _seed_expired_grants

    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    client = _client(harness)
    owner = {"x-test-subject": "owner"}
    with_task = {**_approve_body(pending), "task_worker_id": "worker-1"}
    assert (
        client.post(
            "/api/tool-authorization-grants/approve", json=with_task, headers=owner
        ).status_code
        == 422
    )
    with client.stream(
        "POST",
        "/api/tool-authorization-grants/approve",
        json=_approve_body(pending),
        headers=owner,
    ) as response:
        assert response.status_code == 200
        list(response.iter_lines())
    asyncio.run(_seed_expired_grants(harness, count=4))

    seen: list[str] = []
    params: dict = {"limit": 2}
    while True:
        body = client.get("/api/tool-authorization-grants", params=params, headers=owner).json()
        seen.extend(view["grant"]["grant_id"] for view in body["grants"])
        if body["next"] is None:
            break
        params = {"limit": 2, **body["next"]}

    assert len(seen) == len(set(seen)) == 5


def test_grant_uses_page_over_http_by_cursor(tmp_path) -> None:
    from cayu.approvals import ToolAuthorizationGrantUse, ToolAuthorizationGrantUseDecision

    turns = _command_turn("call_1", ["ls"])
    harness = Harness(tmp_path, turns=turns)
    asyncio.run(harness.run("s1"))
    client = _client(harness)
    owner = {"x-test-subject": "owner"}
    pending = asyncio.run(harness.pending("s1"))
    with client.stream(
        "POST", "/api/tool-authorization-grants/approve", json=_approve_body(pending), headers=owner
    ) as response:
        list(response.iter_lines())
    (grant,) = asyncio.run(harness.service.list_grants())
    for index in range(5):
        asyncio.run(
            harness.grants.record_use(
                ToolAuthorizationGrantUse(
                    grant_id=grant.grant_id,
                    policy_id=grant.policy_id,
                    scope=grant.scope,
                    session_id="s1",
                    session_instance_id=grant.origin.session_instance_id,
                    tool_round_id=f"round-{index}",
                    tool_call_id="call",
                    tool_name="exec_command",
                    arguments_digest="sha256:args",
                    decision=ToolAuthorizationGrantUseDecision.ALLOWED,
                    sample_bucket=9_999,
                    sampled_review_rate_bps=0,
                    recorded_at=grant.created_at,
                )
            )
        )

    seen: list[str] = []
    params: dict = {"limit": 2}
    while True:
        body = client.get(
            f"/api/tool-authorization-grants/{grant.grant_id}/uses", params=params, headers=owner
        ).json()
        seen.extend(use["tool_round_id"] for use in body["uses"])
        if body["next_cursor"] is None:
            break
        params = {"limit": 2, "cursor": body["next_cursor"]}

    assert sorted(seen) == [f"round-{index}" for index in range(5)]
    assert len(seen) == len(set(seen))


def test_the_contract_says_whether_grants_are_served(tmp_path) -> None:
    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    owner = {"x-test-subject": "owner"}

    served = _client(harness).get("/api/contract", headers=owner)
    assert served.status_code == 200, served.text
    assert served.json()["capabilities"]["surfaces"]["tool_authorization_grants"] == {
        "configured": True,
        "read": {"enabled": True, "unavailable_reason": None},
        "mutate": {"enabled": True, "unavailable_reason": None},
    }

    plain = TestClient(create_server(harness.app, config=ServerConfig.protected(_auth)))
    assert plain.get("/api/contract", headers=owner).json()["capabilities"]["surfaces"][
        "tool_authorization_grants"
    ] == {
        "configured": False,
        "read": {"enabled": False, "unavailable_reason": "not_configured"},
        "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
    }


def test_a_grant_approval_needs_the_callers_own_protected_review(tmp_path) -> None:
    harness = Harness(
        tmp_path,
        turns=_command_turn("call_1", ["ls"]) + _command_turn("call_2", ["ls"]),
        human_review_policy=ToolArgumentReview({"exec_command": ("argv",)}, binding_key=b"k" * 32),
    )
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))
    owner = {"x-test-subject": "owner"}
    with _client(harness) as client:
        purpose = client.get("/api/app", headers=owner).json()["human_review_purpose"]

        def reference(headers: dict) -> dict:
            review = client.get(
                "/api/sessions/s1/human-review", params={"purpose": purpose}, headers=headers
            )
            assert review.status_code == 200, review.text
            return review.json()["reference"]

        # Without a review the policy lets nobody decide, and nothing is staged.
        unreviewed = client.post(
            "/api/tool-authorization-grants/approve", json=_approve_body(pending), headers=owner
        )
        assert unreviewed.status_code == 403, unreviewed.text
        # Someone else's review is refused for this caller.
        stolen = client.post(
            "/api/tool-authorization-grants/approve",
            json={
                **_approve_body(pending),
                "review_reference": reference({"x-test-subject": "intruder"}),
            },
            headers=owner,
        )
        assert stolen.status_code == 403, stolen.text
        assert asyncio.run(harness.service.list_grants()) == ()
        assert harness.tool.calls == []

        with client.stream(
            "POST",
            "/api/tool-authorization-grants/approve",
            json={**_approve_body(pending), "review_reference": reference(owner)},
            headers=owner,
        ) as approved:
            assert approved.status_code == 200
            types = [frame["data"]["type"] for frame in _sse_frames(approved) if "data" in frame]
        assert "tool.call.approved" in types

    (grant,) = asyncio.run(harness.service.list_grants())
    assert grant.status.value == "active"
    assert harness.tool.calls == [{"argv": ["ls"]}]


def test_a_session_alias_that_names_nothing_is_a_client_error(tmp_path) -> None:
    harness = Harness(tmp_path, turns=_command_turn("call_1", ["ls"]))
    asyncio.run(harness.run("s1"))
    pending = asyncio.run(harness.pending("s1"))

    refused = _client(harness).post(
        "/api/tool-authorization-grants/approve",
        json={**_approve_body(pending), "session_id": "cayu_authority_nope"},
        headers={"x-test-subject": "owner"},
    )

    assert refused.status_code == 422, refused.text
    assert asyncio.run(harness.service.list_grants()) == ()
