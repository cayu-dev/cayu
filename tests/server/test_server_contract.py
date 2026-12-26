from __future__ import annotations

# ruff: noqa: E402
import json
import warnings
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from cayu.applications import CayuApp
from cayu.artifacts.local import LocalArtifactStore
from cayu.budgets.pricing import default_price_book
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.environments.factory import (
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
)
from cayu.events import EVENT_ID_MAX_CHARS, Event, EventType
from cayu.server import (
    AuthContext,
    DashboardConfig,
    ServerApiConfig,
    ServerConfig,
    create_server,
)
from cayu.server.contracts import (
    SERVER_CONTRACT_VERSION,
    SSE_LAST_EVENT_ID_FORMAT,
    CapabilityOperation,
    EvalsOperationReadiness,
)
from cayu.server.sse import (
    SSE_ERROR_SESSION_ID_MAX_BYTES,
    SSE_ERROR_TEXT_MAX_BYTES,
    SSE_ERROR_TYPE_MAX_BYTES,
    SSE_EVENT_DATA_MAX_BYTES,
    SSE_REPLAY_START_MARKER_FORMAT,
    SseEventFrameTooLargeError,
    error_to_sse_message,
    event_to_sse_data,
    event_to_sse_message,
    parse_last_event_id,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tasks.memory import InMemoryTaskStore


class _TestKnowledgeStore(InMemoryKnowledgeStore):
    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("access_scope", KnowledgeAccessScope.privileged())
        super().__init__(*args, **kwargs)


_SNAPSHOT_PATH = Path(__file__).parent / "snapshots" / "openapi-contract-summary.json"
_STREAMING_ROUTES = {
    "/api/run",
    "/api/resume",
    "/api/provider-operations/resolve",
    "/api/sessions/{session_id}/compact",
    "/api/sessions/{session_id}/messages",
    "/api/sessions/{session_id}/interrupt",
    "/api/tool-approvals/resolve",
    "/api/tool-approvals/recover",
    "/api/tool-rounds/recover",
    "/api/user-input/resolve",
    "/api/user-input/recover",
}


class _UncalledEnvironmentFactory(EnvironmentFactory):
    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        del request
        raise AssertionError("Capability discovery must not materialize environment factories.")


def _client() -> TestClient:
    return TestClient(create_server(CayuApp(), config=ServerConfig.local_development()))


def test_every_route_and_operation_id_is_registered_once() -> None:
    server = create_server(CayuApp(), config=ServerConfig.local_development())
    routes = [route for route in server.routes if isinstance(route, APIRoute)]
    endpoints = Counter((method, route.path) for route in routes for method in route.methods)
    operation_ids = Counter(route.unique_id for route in routes)
    assert [key for key, count in endpoints.items() if count > 1] == []
    assert [key for key, count in operation_ids.items() if count > 1] == []
    (rollup,) = [route for route in routes if route.path == "/api/sessions/rollup"]
    assert type(rollup).__name__ == "_BoundedSessionPricingRoute"
    # FastAPI warns about a duplicate operation id while it builds the schema.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        server.openapi()


def _normalize_schema_node(value):
    if isinstance(value, dict):
        return {key: _normalize_schema_node(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_normalize_schema_node(item) for item in value]
    return value


def _openapi_content_contract(content: dict) -> dict:
    return {
        media_type: _normalize_schema_node(media.get("schema", {}))
        for media_type, media in sorted(content.items())
    }


def _openapi_request_contract(request_body: dict) -> dict:
    result = {
        "content": _openapi_content_contract(request_body.get("content", {})),
    }
    if "required" in request_body:
        result["required"] = request_body["required"]
    return result


def _openapi_response_contract(responses: dict) -> dict:
    return {
        status: {
            "content": _openapi_content_contract(response.get("content", {})),
        }
        for status, response in sorted(responses.items())
    }


def _openapi_parameter_contract(parameters: list[dict]) -> list[dict]:
    return [
        {
            "name": parameter.get("name"),
            "in": parameter.get("in"),
            "required": parameter.get("required", False),
            "schema": _normalize_schema_node(parameter.get("schema", {})),
        }
        for parameter in sorted(
            parameters,
            key=lambda parameter: (parameter.get("in", ""), parameter.get("name", "")),
        )
    ]


def _openapi_contract_summary(schema: dict) -> dict:
    summary = {
        "info": schema["info"],
        "paths": {},
        "components": _normalize_schema_node(schema.get("components", {}).get("schemas", {})),
    }
    for path, path_item in schema["paths"].items():
        summary["paths"][path] = {}
        for method, operation in sorted(path_item.items()):
            if method not in {"delete", "get", "patch", "post", "put"}:
                continue
            summary["paths"][path][method] = {
                "operation_id": operation.get("operationId"),
                "parameters": _openapi_parameter_contract(operation.get("parameters", [])),
                "request_body": _openapi_request_contract(operation.get("requestBody", {})),
                "responses": _openapi_response_contract(operation.get("responses", {})),
            }
    return summary


def test_openapi_contract_summary_matches_snapshot() -> None:
    client = _client()
    schema = client.get("/openapi.json").json()
    contract = client.get("/api/contract").json()
    browser = client.get(contract["client"]["module_url"])
    assert browser.status_code == 200
    assert f'CONTRACT_VERSION = "{SERVER_CONTRACT_VERSION}"' in browser.text
    assert all(
        path in schema["paths"]
        for path in (
            "/api/evals/suite-views",
            "/api/evals/suite-views/resolve-corpus",
            "/api/evals/suite-views/{suite_key}",
            "/api/evals/run-views/{run_key}",
            "/api/evals/reports",
            "/api/evals/reports/{run_key}/download",
        )
    )
    assert any(
        parameter["name"] == "placement"
        for parameter in schema["paths"]["/api/evals/run-views/{run_key}"]["get"]["parameters"]
    )
    artifact_parameters = {
        item["name"] for item in schema["paths"]["/api/artifacts"]["get"]["parameters"]
    }
    assert {"q", "order_by"} <= artifact_parameters
    assert "session_title" in schema["components"]["schemas"]["ApiArtifactSummary"]["properties"]
    expected = json.loads(_SNAPSHOT_PATH.read_text())

    assert _openapi_contract_summary(schema) == expected


def test_contract_endpoint_declares_versioning_sse_and_client_generation() -> None:
    response = _client().get("/api/contract")

    assert response.status_code == 200
    body = response.json()
    assert body["api_prefix"] == "/api"
    assert body["contract_version"] == SERVER_CONTRACT_VERSION
    assert body["versioning"]["contract_version"] == SERVER_CONTRACT_VERSION
    assert body["versioning"]["breaking_change_requires"] == [
        "openapi_snapshot_update",
        "client_regeneration",
        "migration_note",
    ]
    assert body["sse"]["content_type"] == "text/event-stream"
    assert body["sse"]["event_id_format"] == SSE_LAST_EVENT_ID_FORMAT
    assert body["sse"]["max_event_id_chars"] == EVENT_ID_MAX_CHARS
    assert body["sse"]["mutation_id_header"] == "Cayu-Mutation-ID"
    assert body["sse"]["mutation_acceptance_event_type"] == "server.mutation.accepted"
    assert body["sse"]["replay_start_marker_format"] == SSE_REPLAY_START_MARKER_FORMAT
    assert body["sse"]["unknown_event_marker_behavior"] == "reject"
    assert body["sse"]["event_data_schema"] == "SseEventEnvelope"
    assert body["sse"]["error_data_schema"] == "SseErrorEnvelope"
    assert body["sse"]["max_event_data_bytes"] == SSE_EVENT_DATA_MAX_BYTES
    assert body["sse"]["max_error_text_bytes"] == SSE_ERROR_TEXT_MAX_BYTES
    assert body["sse"]["session_follow"] == {
        "method": "GET",
        "path_template": "/api/sessions/{session_id}/events/stream",
        "event_id_format": SSE_LAST_EVENT_ID_FORMAT,
        "start_query_param": "after_sequence",
        "resume_header": "Last-Event-ID",
        "unknown_event_marker_behavior": "reject",
        "filter_query_params": ["event_type", "exclude_event_type", "interaction_id"],
        "event_data_schema": "SseEventEnvelope",
        "heartbeat_interval_seconds": 15.0,
        "end_event_name": "end",
        "end_data_schema": "SseSessionFollowEndEnvelope",
        "terminal_behavior": "end_after_terminal_event",
        "idle_timeout_seconds": 300.0,
        "max_streams_per_principal": 16,
        "max_streams_per_session": 32,
        "limit_exceeded_status": 429,
        "end_data_example": {
            "type": "session.follow.end",
            "session_id": "session-123",
            "status": "completed",
        },
    }
    assert body["client_generation"] == {
        "openapi_url": "/openapi.json",
        "supported_targets": ["typescript", "python"],
        "source_of_truth": "openapi",
    }
    assert body["capabilities"]["configured_store_roles"] == ["session"]
    assert body["capabilities"]["actor"] is None
    assert body["capabilities"]["surfaces"] == {
        "deployment_kind": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "artifact_search": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "usage_cost_details": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "usage_series": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_overview_series": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_overview_count_filters": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "tool_display": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "tool_inventory": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "tool_usage": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_index": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_value_filters": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_operation_ids": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_label_filters": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_graph_creation": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "task_creation": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_trace": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_followups": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": True, "unavailable_reason": None},
        },
        "structured_output_transcript": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_display_metadata": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_overview_queries": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_overview": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_overview_first_message": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "environment_details": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "shared_allocations": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": True, "unavailable_reason": None},
        },
        "app_info": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "browser_recordings": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "dashboard": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "workflow": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "session_follow": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "supervision": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "inbox_queries": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "inbox_role_filter": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "inbox": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": True, "unavailable_reason": None},
        },
        "tool_authorization_grants": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
        "tasks": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
        "kept_knowledge": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
        "reviewed_knowledge": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
        "artifacts": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "usage": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "pricing": {
            "configured": True,
            "read": {"enabled": True, "unavailable_reason": None},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "evaluation_promotion": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
        "eval_suite_views": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "eval_reported_views": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
        },
        "evals": {
            "configured": False,
            "read": {"enabled": False, "unavailable_reason": "not_configured"},
            "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
        },
    }
    assert body["capabilities"]["mutations"] == {
        "session_execution": {"enabled": True, "unavailable_reason": None},
        "session_interruption": {"enabled": True, "unavailable_reason": None},
        "provider_operation_resolution": {"enabled": True, "unavailable_reason": None},
        "pending_action_resolution": {"enabled": True, "unavailable_reason": None},
        "session_annotations": {"enabled": True, "unavailable_reason": None},
        "task_lifecycle": {"enabled": False, "unavailable_reason": "not_configured"},
        "knowledge_review": {"enabled": False, "unavailable_reason": "not_configured"},
    }
    assert body["capabilities"]["evals_readiness"] == {
        "session_additions": {"state": "gated", "reason_code": "eval_store_not_configured"},
        "captured_evaluation": {
            "state": "gated",
            "reason_code": "eval_target_not_configured",
        },
        "catalog_read": {"state": "gated", "reason_code": "eval_store_not_configured"},
        "catalog_write": {"state": "gated", "reason_code": "eval_store_not_configured"},
        "captured_result_persistence": {
            "state": "gated",
            "reason_code": "eval_store_not_configured",
        },
        "scenario_conversion": {
            "state": "gated",
            "reason_code": "eval_target_not_configured",
        },
        "fresh_launch": {"state": "gated", "reason_code": "eval_target_not_configured"},
        "cancellation": {"state": "gated", "reason_code": "eval_store_not_configured"},
        "comparison": {"state": "gated", "reason_code": "eval_store_not_configured"},
        "reports": {"state": "gated", "reason_code": "eval_store_not_configured"},
    }


def test_contract_reports_configured_optional_capabilities_and_redacted_actor(tmp_path) -> None:
    artifact_store = LocalArtifactStore(tmp_path / "artifacts", store_id="contract-artifacts")
    app = CayuApp(
        task_store=InMemoryTaskStore(),
        knowledge_store=_TestKnowledgeStore(),
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="contract-environment"),
            artifact_store=artifact_store,
        )
    )

    auth_calls = 0

    def authenticate(_request) -> AuthContext:
        nonlocal auth_calls
        auth_calls += 1
        return AuthContext(
            subject="operator-a",
            tenant="tenant-a",
            claims={"credential": "must-not-appear"},
        )

    client = TestClient(
        create_server(
            app,
            config=ServerConfig.protected(
                authenticate,
                dashboard=DashboardConfig(
                    runtime_config={
                        "priceBook": default_price_book(),
                        "privateToken": "dashboard-secret-must-not-appear",
                    }
                ),
            ),
        )
    )

    response = client.get("/api/contract")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert auth_calls == 1
    capabilities = response.json()["capabilities"]
    assert capabilities["configured_store_roles"] == [
        "session",
        "task",
        "knowledge",
        "artifact",
    ]
    assert capabilities["actor"] == {"subject": "operator-a", "tenant": "tenant-a"}
    assert "must-not-appear" not in response.text
    for name, surface in capabilities["surfaces"].items():
        if name == "task_graph_creation":
            assert surface == {
                "configured": True,
                "read": {"enabled": False, "unavailable_reason": "unsupported"},
                "mutate": {"enabled": True, "unavailable_reason": None},
            }
            continue
        if name in {"browser_recordings", "eval_suite_views", "eval_reported_views"}:
            assert surface == {
                "configured": False,
                "read": {"enabled": False, "unavailable_reason": "not_configured"},
                "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
            }
            continue
        if name in {"evaluation_promotion", "evals", "tool_authorization_grants"}:
            assert surface == {
                "configured": False,
                "read": {"enabled": False, "unavailable_reason": "not_configured"},
                "mutate": {"enabled": False, "unavailable_reason": "not_configured"},
            }
            continue
        assert surface["configured"] is True
        assert surface["read"] == {"enabled": True, "unavailable_reason": None}
    assert capabilities["surfaces"]["artifacts"]["mutate"] == {
        "enabled": False,
        "unavailable_reason": "unsupported",
    }
    assert capabilities["surfaces"]["usage"]["mutate"] == {
        "enabled": False,
        "unavailable_reason": "unsupported",
    }
    assert capabilities["surfaces"]["pricing"]["mutate"] == {
        "enabled": False,
        "unavailable_reason": "unsupported",
    }
    assert capabilities["mutations"]["task_lifecycle"]["enabled"] is True
    assert capabilities["mutations"]["knowledge_review"]["enabled"] is True


def test_system_diagnostics_reports_bounded_protected_runtime_state(tmp_path) -> None:
    raw_store_id = str(tmp_path / "private-artifact-path")
    artifact_store = LocalArtifactStore(
        tmp_path / "artifacts",
        store_id=raw_store_id,
    )
    app = CayuApp(
        task_store=InMemoryTaskStore(),
        knowledge_store=_TestKnowledgeStore(),
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="diagnostic-environment"),
            artifact_store=artifact_store,
        )
    )
    price_book = default_price_book()
    auth_calls = 0

    def authenticate(_request) -> AuthContext:
        nonlocal auth_calls
        auth_calls += 1
        return AuthContext(
            subject="operator-a",
            tenant="tenant-a",
            claims={"credential": "diagnostic-secret-must-not-appear"},
        )

    client = TestClient(
        create_server(
            app,
            config=ServerConfig.protected(
                authenticate,
                deployment_name="production-eu",
                dashboard=DashboardConfig(
                    runtime_config={
                        "priceBook": price_book,
                        "privateToken": "dashboard-secret-must-not-appear",
                    }
                ),
            ),
        )
    )

    response = client.get("/api/system/diagnostics")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "private, no-store"
    assert auth_calls == 1
    body = response.json()
    assert body["deployment"] == {
        "kind": "local",
        "name": "production-eu",
        "name_status": "available",
        "api_access": "authenticated",
        "dashboard_access": "authenticated",
        "dashboard_enabled": True,
        "docs_enabled": False,
    }
    assert body["versions"]["server_contract"] == SERVER_CONTRACT_VERSION
    assert body["versions"]["cayu"] == body["capabilities"]["cayu_version"]
    assert body["capabilities"]["actor"] == {
        "subject": "operator-a",
        "tenant": "tenant-a",
    }
    assert body["artifact_stores"] == {
        "registrations": [
            {
                "fingerprint": f"sha256:{sha256(raw_store_id.encode()).hexdigest()}",
                "store_contract_operations": ["list", "read", "write", "delete"],
            }
        ],
        "total_count": 1,
        "truncated": False,
    }
    assert body["pricing_catalog"] == {
        "configured": True,
        "metadata_status": "available",
        "price_book_version": price_book.price_book_version,
        "generated_at": price_book.generated_at,
    }
    assert raw_store_id not in response.text
    assert "diagnostic-secret-must-not-appear" not in response.text
    assert "dashboard-secret-must-not-appear" not in response.text


def test_system_diagnostics_bounds_dynamic_artifact_registrations(tmp_path) -> None:
    app = CayuApp()
    client = TestClient(create_server(app, config=ServerConfig.local_development()))

    before = client.get("/api/system/diagnostics").json()
    assert before["artifact_stores"] == {
        "registrations": [],
        "total_count": 0,
        "truncated": False,
    }
    assert before["capabilities"]["surfaces"]["artifacts"]["configured"] is False

    raw_store_ids = []
    for index in range(65):
        store_id = str(tmp_path / f"artifact-store-{index}")
        raw_store_ids.append(store_id)
        app.register_environment(
            Environment(
                EnvironmentSpec(name=f"diagnostic-environment-{index}"),
                artifact_store=LocalArtifactStore(
                    tmp_path / f"artifacts-{index}",
                    store_id=store_id,
                ),
            )
        )

    response = client.get("/api/system/diagnostics")

    assert response.status_code == 200
    body = response.json()
    assert body["artifact_stores"]["total_count"] == 65
    assert len(body["artifact_stores"]["registrations"]) == 64
    assert body["artifact_stores"]["truncated"] is True
    assert body["capabilities"]["surfaces"]["artifacts"]["configured"] is True
    assert body["artifact_stores"]["registrations"][0]["fingerprint"] == (
        f"sha256:{sha256(raw_store_ids[0].encode()).hexdigest()}"
    )
    assert all(store_id not in response.text for store_id in raw_store_ids)


# The surfaces a CLI released with server contract 95 knows. It refuses system diagnostics that
# hold any other, even as null, so a surface added under 95 is either left out of diagnostics,
# as SystemDiagnosticsSnapshot.project does, or comes with a new contract version. A new version
# also stops every ejected dashboard until it is upgraded. Don't just add the name here.
_DIAGNOSTICS_SURFACES_OF_CONTRACT_95 = frozenset(
    {
        "app_info",
        "artifact_search",
        "artifacts",
        "browser_recordings",
        "dashboard",
        "deployment_kind",
        "environment_details",
        "eval_reported_views",
        "eval_suite_views",
        "evals",
        "evaluation_promotion",
        "inbox",
        "inbox_queries",
        "kept_knowledge",
        "pricing",
        "reviewed_knowledge",
        "session_display_metadata",
        "session_follow",
        "session_followups",
        "session_overview",
        "session_overview_count_filters",
        "session_overview_first_message",
        "session_overview_queries",
        "session_overview_series",
        "session_trace",
        "shared_allocations",
        "structured_output_transcript",
        "supervision",
        "task_creation",
        "task_graph_creation",
        "task_index",
        "task_label_filters",
        "task_operation_ids",
        "task_value_filters",
        "tasks",
        "tool_authorization_grants",
        "tool_display",
        "tool_inventory",
        "tool_usage",
        "usage",
        "usage_cost_details",
        "usage_series",
        "workflow",
    }
)


def test_system_diagnostics_hold_only_surfaces_released_with_the_contract() -> None:
    client = TestClient(create_server(CayuApp(), config=ServerConfig.local_development()))

    contract = client.get("/api/contract").json()["capabilities"]["surfaces"]
    diagnostics = client.get("/api/system/diagnostics").json()["capabilities"]["surfaces"]

    assert SERVER_CONTRACT_VERSION == "95"
    assert set(diagnostics) - _DIAGNOSTICS_SURFACES_OF_CONTRACT_95 == set()
    # The server contract still says what diagnostics leave out.
    assert contract.pop("inbox_role_filter")["read"]["enabled"] is True
    assert diagnostics == contract


def test_system_diagnostics_omits_oversized_optional_provenance() -> None:
    price_book = default_price_book().model_dump(mode="json")
    price_book["price_book_version"] = "v" * 257
    client = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.local_development(
                deployment_name="d" * 129,
                dashboard=DashboardConfig(runtime_config={"priceBook": price_book}),
            ),
        )
    )

    response = client.get("/api/system/diagnostics")

    assert response.status_code == 200
    body = response.json()
    assert body["deployment"]["name"] is None
    assert body["deployment"]["name_status"] == "omitted"
    assert body["pricing_catalog"] == {
        "configured": True,
        "metadata_status": "omitted",
        "price_book_version": None,
        "generated_at": None,
    }
    assert "d" * 129 not in response.text
    assert "v" * 257 not in response.text


@pytest.mark.parametrize("registration_kind", ["concrete", "factory"])
def test_contract_reflects_artifact_store_registered_after_server_construction(
    registration_kind: str,
    tmp_path,
) -> None:
    app = CayuApp()
    client = TestClient(create_server(app, config=ServerConfig.local_development()))
    artifact_store = LocalArtifactStore(
        tmp_path / registration_kind,
        store_id=f"late-{registration_kind}-artifacts",
    )

    before = client.get("/api/contract").json()["capabilities"]
    assert before["surfaces"]["artifacts"]["configured"] is False
    assert before["configured_store_roles"] == ["session"]

    if registration_kind == "concrete":
        app.register_environment(
            Environment(
                EnvironmentSpec(name="late-concrete-environment"),
                artifact_store=artifact_store,
            )
        )
    else:
        app.register_environment_factory(
            EnvironmentSpec(name="late-factory-environment"),
            _UncalledEnvironmentFactory(),
            artifact_store=artifact_store,
        )

    after = client.get("/api/contract").json()["capabilities"]
    assert after["surfaces"]["artifacts"] == {
        "configured": True,
        "read": {"enabled": True, "unavailable_reason": None},
        "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
    }
    assert after["configured_store_roles"] == ["session", "artifact"]


@pytest.mark.parametrize(
    "configured_feature", ["tasks", "reviewed_knowledge", "artifacts", "pricing"]
)
def test_contract_keeps_optional_capability_combinations_independent(
    configured_feature: str,
    tmp_path,
) -> None:
    app = CayuApp(
        task_store=InMemoryTaskStore() if configured_feature == "tasks" else None,
        knowledge_store=(
            _TestKnowledgeStore() if configured_feature == "reviewed_knowledge" else None
        ),
    )
    if configured_feature == "artifacts":
        app.register_environment(
            Environment(
                EnvironmentSpec(name="artifact-environment"),
                artifact_store=LocalArtifactStore(
                    tmp_path / "artifacts",
                    store_id="independent-artifacts",
                ),
            )
        )
    dashboard = DashboardConfig(
        runtime_config=(
            {"priceBook": default_price_book()}
            if configured_feature == "pricing"
            else {"priceBook": None}
        )
    )

    capabilities = (
        TestClient(
            create_server(
                app,
                config=ServerConfig.local_development(dashboard=dashboard),
            )
        )
        .get("/api/contract")
        .json()["capabilities"]
    )

    optional_surface_names = {"tasks", "reviewed_knowledge", "artifacts", "pricing"}
    configured_surfaces = {
        name
        for name, capability in capabilities["surfaces"].items()
        if name in optional_surface_names and capability["configured"]
    }
    assert configured_surfaces == {configured_feature}
    assert (
        capabilities["surfaces"]["kept_knowledge"] == capabilities["surfaces"]["reviewed_knowledge"]
    )
    expected_roles = {
        "tasks": ["session", "task"],
        "reviewed_knowledge": ["session", "knowledge"],
        "artifacts": ["session", "artifact"],
        "pricing": ["session"],
    }
    assert capabilities["configured_store_roles"] == expected_roles[configured_feature]
    assert capabilities["surfaces"]["usage"] == {
        "configured": True,
        "read": {"enabled": True, "unavailable_reason": None},
        "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
    }
    assert capabilities["mutations"]["task_lifecycle"]["enabled"] is (configured_feature == "tasks")
    assert capabilities["mutations"]["knowledge_review"]["enabled"] is (
        configured_feature == "reviewed_knowledge"
    )


def test_contract_reports_disabled_dashboard_without_inventing_pricing_availability() -> None:
    client = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.local_development(
                dashboard=DashboardConfig(
                    enabled=False,
                    runtime_config={"priceBook": default_price_book()},
                )
            ),
        )
    )

    surfaces = client.get("/api/contract").json()["capabilities"]["surfaces"]

    assert surfaces["dashboard"] == {
        "configured": False,
        "read": {"enabled": False, "unavailable_reason": "not_configured"},
        "mutate": {"enabled": False, "unavailable_reason": "unsupported"},
    }
    assert surfaces["pricing"]["configured"] is False
    diagnostics = client.get("/api/system/diagnostics").json()
    assert diagnostics["deployment"]["dashboard_enabled"] is False
    assert diagnostics["deployment"]["dashboard_access"] is None
    assert diagnostics["pricing_catalog"] == {
        "configured": False,
        "metadata_status": "not_configured",
        "price_book_version": None,
        "generated_at": None,
    }


def test_contract_rejects_an_invalid_session_store_capability_declaration() -> None:
    class InvalidCapabilityStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        supports_usage_aggregates = "yes"  # type: ignore[assignment]

    with pytest.raises(
        TypeError,
        match="session_usage_aggregates_supported must be a bool",
    ):
        create_server(
            CayuApp(session_store=InvalidCapabilityStore()),
            config=ServerConfig.local_development(),
        )


def test_contract_rejects_an_invalid_session_topology_capability_declaration() -> None:
    class InvalidCapabilityStore(InMemorySessionStore):
        invocation_lifecycle_command_version = 1
        supports_session_topology = "yes"  # type: ignore[assignment]

    with pytest.raises(
        TypeError,
        match="session_topology_supported must be a bool",
    ):
        create_server(
            CayuApp(session_store=InvalidCapabilityStore()),
            config=ServerConfig.local_development(),
        )


def test_capability_operation_rejects_inconsistent_availability() -> None:
    with pytest.raises(ValueError, match="cannot have an unavailable reason"):
        CapabilityOperation(enabled=True, unavailable_reason="unsupported")
    with pytest.raises(ValueError, match="require an unavailable reason"):
        CapabilityOperation(enabled=False)


def test_evals_operation_readiness_rejects_inconsistent_reason_codes() -> None:
    with pytest.raises(ValueError, match="Ready Evals operations cannot have a reason code"):
        EvalsOperationReadiness(
            state="ready",
            reason_code="eval_store_not_configured",
        )
    with pytest.raises(ValueError, match="Unavailable Evals operations require a reason code"):
        EvalsOperationReadiness(state="gated", reason_code=None)
    with pytest.raises(ValueError, match="Gated Evals operations require a gated reason code"):
        EvalsOperationReadiness(
            state="gated",
            reason_code="scenario_v2_not_available",
        )
    with pytest.raises(
        ValueError,
        match="Unsupported Evals operations require an unsupported reason code",
    ):
        EvalsOperationReadiness(
            state="unsupported",
            reason_code="eval_target_not_configured",
        )

    assert (
        EvalsOperationReadiness(
            state="unsupported",
            reason_code="session_lineage_not_supported",
        ).reason_code
        == "session_lineage_not_supported"
    )


def test_openapi_declares_auth_tenant_as_provenance_only() -> None:
    schema = _client().get("/openapi.json").json()
    operation = schema["paths"]["/api/contract"]["get"]
    auth_context_schema = operation["x-cayu-auth-context"]

    assert auth_context_schema["title"] == "AuthContext"
    assert auth_context_schema["additionalProperties"] is False
    assert auth_context_schema["required"] == ["subject"]
    auth_context_description = " ".join(auth_context_schema["description"].split())
    assert "operator-action provenance" in auth_context_description
    assert "does not scope sessions" in auth_context_description

    tenant_description = auth_context_schema["properties"]["tenant"]["description"]
    assert (
        tenant_description == AuthContext.model_json_schema()["properties"]["tenant"]["description"]
    )
    for warning in (
        "provenance only",
        "not a storage partition",
        "authorization rule",
        "row-level filter",
        "tenant-isolation primitive",
        "does not scope Cayu data",
    ):
        assert warning in tenant_description

    operation_description = operation["description"]
    assert "AuthContext.tenant is actor provenance only" in operation_description
    assert "does not filter or isolate Cayu data" in operation_description


def test_custom_api_path_updates_contract_and_openapi_paths() -> None:
    client = TestClient(
        create_server(
            CayuApp(),
            config=ServerConfig.local_development(api=ServerApiConfig(path="/cayu/api")),
        )
    )

    response = client.get("/cayu/api/contract")

    assert response.status_code == 200
    assert response.json()["api_prefix"] == "/cayu/api"
    assert (
        response.json()["sse"]["session_follow"]["path_template"]
        == "/cayu/api/sessions/{session_id}/events/stream"
    )
    assert client.get("/api/contract").status_code == 404

    schema = client.get("/openapi.json").json()
    assert "/cayu/api/run" in schema["paths"]
    assert "/api/run" not in schema["paths"]


def test_streaming_routes_document_sse_response_contract() -> None:
    schema = _client().get("/openapi.json").json()
    components = schema["components"]["schemas"]

    assert "SseEventEnvelope" in components
    assert "SseErrorEnvelope" in components
    assert "SseSessionFollowEndEnvelope" in components
    follow = schema["paths"]["/api/sessions/{session_id}/events/stream"]
    assert set(follow) == {"get"}
    follow_responses = follow["get"]["responses"]
    assert sorted(follow_responses["200"]["content"]) == ["text/event-stream"]
    assert (
        "SseSessionFollowEndEnvelope"
        in (follow_responses["200"]["content"]["text/event-stream"]["schema"]["description"])
    )
    for status_code in ("404", "409", "429"):
        assert follow_responses[status_code]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ApiErrorResponse"
        }
    for path in _STREAMING_ROUTES:
        operation = schema["paths"][path]["post"]
        response = operation["responses"]["200"]
        assert sorted(response["content"]) == ["text/event-stream"]
        description = response["content"]["text/event-stream"]["schema"]["description"]
        assert "SseEventEnvelope" in description
        assert "SseErrorEnvelope" in description
        for status_code in ("404", "409", "500"):
            assert operation["responses"][status_code]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/ApiErrorResponse"
            }


def test_artifact_routes_document_typed_errors_and_content_response() -> None:
    schema = _client().get("/openapi.json").json()
    operation = schema["paths"]["/api/artifacts/{artifact_id}/content"]["get"]

    artifact_store_parameter = next(
        parameter
        for parameter in operation["parameters"]
        if parameter["name"] == "artifact_store_id"
    )
    assert artifact_store_parameter["required"] is True
    assert artifact_store_parameter["schema"]["minLength"] == 1

    success = operation["responses"]["200"]
    assert success["content"]["application/octet-stream"]["schema"] == {
        "type": "string",
        "format": "binary",
    }
    assert set(success["headers"]) == {
        "Cache-Control",
        "Content-Disposition",
        "X-Content-Type-Options",
        "X-Cayu-Artifact-Id",
        "X-Cayu-Artifact-Store-Id",
    }
    for status_code in ("404", "409", "413", "500", "503"):
        assert operation["responses"][status_code]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ApiErrorResponse"
        }

    for path in ("/api/artifacts", "/api/artifacts/{artifact_id}"):
        responses = schema["paths"][path]["get"]["responses"]
        for status_code in ("404", "409", "500", "503"):
            assert responses[status_code]["content"]["application/json"]["schema"] == {
                "$ref": "#/components/schemas/ApiErrorResponse"
            }


def test_sse_serialization_matches_contract_envelope() -> None:
    event = Event(
        id="event_1",
        type=EventType.TOOL_CALL_COMPLETED,
        session_id="session_1",
        interaction_id="interaction_1",
        agent_name="assistant",
        environment_name="production",
        workflow_name="review",
        tool_name="read_file",
        payload={"path": "README.md"},
    )

    data = json.loads(event_to_sse_data(event))

    assert data["id"] == "event_1"
    assert data["type"] == "tool.call.completed"
    assert data["session_id"] == "session_1"
    assert data["interaction_id"] == "interaction_1"
    assert data["agent_name"] == "assistant"
    assert data["environment_name"] == "production"
    assert data["workflow_name"] == "review"
    assert data["tool_name"] == "read_file"
    assert data["payload"] == {"path": "README.md"}
    assert isinstance(data["timestamp"], str)
    assert event_to_sse_message(event)["id"] == "session_1:event_1"


def test_sse_replay_markers_distinguish_events_from_explicit_start() -> None:
    assert parse_last_event_id("session_1:event_1") == ("session_1", "event_1")
    assert parse_last_event_id("session_1:") == ("session_1", None)
    assert parse_last_event_id(
        "tenant:session_1:event_1",
        expected_session_id="tenant:session_1",
    ) == ("tenant:session_1", "event_1")
    assert parse_last_event_id(
        "tenant:session_1:",
        expected_session_id="tenant:session_1",
    ) == ("tenant:session_1", None)
    assert parse_last_event_id(
        "legacy-[REDACTED_SECRET]:session:cayu_event_1",
        expected_session_id="legacy-private:session",
        public_session_id="legacy-[REDACTED_SECRET]:session",
    ) == ("legacy-[REDACTED_SECRET]:session", "cayu_event_1")
    assert parse_last_event_id(":event_1") is None
    assert parse_last_event_id(" session_1:event_1") is None
    assert parse_last_event_id("session_1:event_1\n") is None
    assert parse_last_event_id(f"session_1:{'e' * (EVENT_ID_MAX_CHARS + 1)}") is None


def test_sse_event_frame_limit_rejects_before_serializing_durable_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = Event(
        id="event_large",
        type="custom.large",
        session_id="session_large",
        payload={"value": "small"},
    )
    # Normal event admission now rejects this. Exercise a later mutation at
    # the transport boundary without bypassing its allocation-free preflight.
    event.payload["value"] = "x" * SSE_EVENT_DATA_MAX_BYTES

    def fail_if_serialized(*args: object, **kwargs: object) -> str:
        pytest.fail("oversized SSE payload reached json.dumps")

    monkeypatch.setattr("cayu.server.sse.json.dumps", fail_if_serialized)
    with pytest.raises(SseEventFrameTooLargeError) as captured:
        event_to_sse_message(event)

    assert captured.value.session_id == "session_large"
    assert captured.value.actual_bytes is None
    assert captured.value.max_bytes == SSE_EVENT_DATA_MAX_BYTES
    assert len(event.payload["value"]) == SSE_EVENT_DATA_MAX_BYTES


def test_sse_event_frame_preflight_matches_compact_utf8_encoding() -> None:
    event = Event(
        id="event_utf8",
        type="custom.utf8",
        session_id="session_utf8",
        payload={"value": 'é"\n😀'},
    )
    data = event_to_sse_data(event)
    data_bytes = len(data.encode("utf-8"))

    assert event_to_sse_message(event, max_data_bytes=data_bytes)["data"] == data
    with pytest.raises(SseEventFrameTooLargeError):
        event_to_sse_message(event, max_data_bytes=data_bytes - 1)


def test_sse_event_frame_preflight_counts_utf8_del() -> None:
    event = Event(
        id="event_del",
        type="custom.utf8",
        session_id="session_del",
        payload={"value": "\x7f"},
    )
    data = event_to_sse_data(event)
    data_bytes = len(data.encode("utf-8"))

    assert "\x7f" in data
    assert event_to_sse_message(event, max_data_bytes=data_bytes)["data"] == data
    with pytest.raises(SseEventFrameTooLargeError) as captured:
        event_to_sse_message(event, max_data_bytes=data_bytes - 1)

    assert captured.value.actual_bytes is None


def test_sse_event_frame_rejects_mutated_unicode_surrogates_safely() -> None:
    from cayu._validation import DurableValueError

    event = Event(
        id="event_surrogate",
        type="custom.utf8",
        session_id="session_surrogate",
        payload={"value": "safe"},
    )
    event.payload["value"] = "\ud800"
    with pytest.raises(DurableValueError) as caught:
        event_to_sse_message(event)
    assert caught.value.code == "unicode_surrogate"


def test_sse_error_frame_is_classified_and_utf8_bounded() -> None:
    message = error_to_sse_message(
        RuntimeError("raw secret must not be used"),
        kind="observer",
        code="observer_lagged",
        retryable=True,
        session_id="session_1",
        error_text="é" * SSE_ERROR_TEXT_MAX_BYTES,
    )
    data = json.loads(message["data"])

    assert message["event"] == "error"
    assert data["type"] == "stream.error"
    assert data["kind"] == "observer"
    assert data["code"] == "observer_lagged"
    assert data["retryable"] is True
    assert data["session_id"] == "session_1"
    assert data["error_type"] == "RuntimeError"
    assert "raw secret" not in data["error"]
    assert data["error"].endswith("... [truncated]")
    assert len(data["error"].encode("utf-8")) <= SSE_ERROR_TEXT_MAX_BYTES


def test_sse_error_frame_bounds_auxiliary_identity_fields() -> None:
    oversized_error_type = type("X" * (SSE_ERROR_TYPE_MAX_BYTES + 100), (RuntimeError,), {})
    message = error_to_sse_message(
        oversized_error_type("raw-secret"),
        kind="runtime",
        code="runtime_failed",
        retryable=False,
        session_id="s" * (SSE_ERROR_SESSION_ID_MAX_BYTES + 1),
    )
    data = json.loads(message["data"])

    assert len(data["error_type"].encode("utf-8")) <= SSE_ERROR_TYPE_MAX_BYTES
    assert data["error_type"].endswith("... [truncated]")
    assert data["session_id"] is None
    assert "raw-secret" not in data["error"]


def test_sse_error_frame_handles_lone_unicode_surrogates_safely() -> None:
    message = error_to_sse_message(
        RuntimeError("failed"),
        kind="runtime",
        code="runtime_failed",
        retryable=False,
        session_id="session_surrogate",
        error_text="bad \ud800 value",
    )

    assert json.loads(message["data"])["error"] == "bad � value"
