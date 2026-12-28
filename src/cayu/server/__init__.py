"""Cayu server — FastAPI-based control plane.

Usage::

    import os

    from cayu import CayuApp
    from cayu.server import BasicAuth, ServerConfig, create_server

    app = CayuApp(session_store=..., task_store=..., knowledge_store=...)
    app.register_agent(...)

    server = create_server(
        app,
        config=ServerConfig.protected(
            BasicAuth(username="admin", password=os.environ["CAYU_SERVER_PASSWORD"]),
            deployment_name="production",
        ),
    )

    # Run with: uvicorn my_module:server --port 8000
    # The bundled CAYU runtime dashboard is served at /cayu by default.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from inspect import Parameter, signature
from math import isfinite
from pathlib import Path
from typing import Any

from cayu._validation import require_clean_nonblank, thaw_json_value
from cayu.applications import CayuApp
from cayu.budgets.pricing import PriceBook, default_price_book
from cayu.cloud_inventory import cloud_inventory_lifespan
from cayu.project_control_plane import (
    ProjectControlPlaneContext,
    ResolvedProjectControlPlaneContext,
    resolve_project_control_plane_context,
)
from cayu.runtime._session_drives import cut_off_drives
from cayu.runtime.loop_policies import LoopPolicy
from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation
from cayu.server._event_side_effect_health import EventSideEffectRecoveryLoop
from cayu.sessions.event_delivery import safe_error
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    RecoveryBlockerCode,
    RecoveryExecutionRequest,
    RecoveryPlan,
    RecoveryPlanBounds,
    RecoveryPlanRequest,
    RecoveryPlanSelection,
)

_STARTUP_RECOVERY_MAX_CONCURRENCY = 8
# Sessions skipped because another process still held a live execution lease are
# retried after that lease expires, a bounded number of times.
_STARTUP_EXECUTION_OWNER_RETRY_PASSES = 3
_STARTUP_EXECUTION_OWNER_RETRY_MARGIN_SECONDS = 1.0
_STARTUP_EXECUTION_OWNER_RETRY_MAX_DELAY_SECONDS = 1200.0

try:
    from fastapi import Request  # noqa: TC002 - FastAPI resolves endpoint annotations at runtime
    from starlette.middleware import Middleware
    from starlette.responses import RedirectResponse

    from cayu.connections._asker import ResponseSent, ServingRequest
    from cayu.runtime.service_manifest import (
        PublicServiceManifest,
        RuntimeStoreDurability,
        ServiceIdentityStoreKind,
        ServiceMode,
    )
    from cayu.runtime.system_diagnostics import DeploymentKind, resolve_deployment_kind
    from cayu.server._browser_client import browser_client_base_path, browser_client_router
    from cayu.server._diagnostics import SystemDiagnosticsSnapshot, dashboard_pricing_metadata
    from cayu.server._heavy_reads import ClientDisconnectMiddleware
    from cayu.server._request_timing import RequestTimingMiddleware, RequestTimingRecorder
    from cayu.server.auth import AuthConfigurationError, AuthContext, AuthDependency, BasicAuth
    from cayu.server.bearer_token import BearerTokenAuth
    from cayu.server.config import (
        DEFAULT_EVENT_SIDE_EFFECT_STARTUP_TIMEOUT_SECONDS,
        DEFAULT_INTERRUPTION_SHUTDOWN_GRACE_SECONDS,
        DEFAULT_KNOWLEDGE_PUBLICATION_SHUTDOWN_GRACE_SECONDS,
        DEFAULT_RECOVERY_INACTIVE_AFTER_SECONDS,
        DEFAULT_REPLAY_IDLE_TIMEOUT_SECONDS,
        DEFAULT_SESSION_FOLLOW_HEARTBEAT_SECONDS,
        DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_PRINCIPAL,
        DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_SESSION,
        AuthenticatedAccess,
        BrowserControlServerConfig,
        CorsConfig,
        DashboardConfig,
        DocsConfig,
        EvalsConfig,
        EvaluationPromotionConfig,
        OpenAccess,
        RequestTimingConfig,
        ServerAccessConfig,
        ServerApiConfig,
        ServerConfig,
        ServerLifecycleConfig,
        auth_dependency_for,
        normalize_api_path,
        normalize_dashboard_path,
        normalize_dashboard_runtime_config,
    )
    from cayu.server.contracts import SERVER_API_PREFIX, validate_usage_rollup_price_book
    from cayu.server.eval_report_auth import EvalReportingAccess
    from cayu.server.inbox import InboxAccess
    from cayu.server.oidc import OidcBearerAuth, OidcSigningKeys, OidcTokenError
    from cayu.server.project_routes import claim_cayu_routes
    from cayu.server.proxy_identity import ControlPlaneRoles, ProxyIdentityAuth
    from cayu.server.routes import create_router
    from cayu.server.service import (
        AuthenticatedProductAccess,
        CayuService,
        DevelopmentProductAccess,
        OperatorAccess,
        PlaceholderOperatorAccess,
        PlaceholderProductAccess,
        ProductAccess,
        ProductExecutionClaimLost,
        ProductIdempotencyConflict,
        ProductOperation,
        ProductOperationExecutionClaim,
        ProductOperationReservation,
        ProductOperationSettlementConflict,
        ProductOperationStore,
        ProductPrincipal,
        ProductRecoveryStatus,
        ProductResultReceipt,
        ProductResultReceiptConflict,
        create_agent_service,
    )
    from cayu.server.sse import event_to_sse_data
    from cayu.server.static import DashboardStaticFiles
    from cayu.server.web_app import WebAppError, serve_web_app
except ModuleNotFoundError as exc:
    # Only remap to the optional-dependency hint when one of the server extra's
    # packages is absent. A deeper/unrelated missing module (a corrupt install,
    # a missing transitive dep) must surface as its own error instead of being
    # masked.
    if (exc.name or "").partition(".")[0] not in {
        "fastapi",
        "starlette",
        "sse_starlette",
        "uvicorn",
    }:
        raise
    raise RuntimeError(
        "Cayu's server requires the optional server packages. "
        'Install them with `pip install "cayu[server]"`.'
    ) from exc

__all__ = [
    "AuthConfigurationError",
    "AuthContext",
    "AuthDependency",
    "AuthenticatedAccess",
    "AuthenticatedProductAccess",
    "BasicAuth",
    "BearerTokenAuth",
    "BrowserControlServerConfig",
    "CayuService",
    "ControlPlaneRoles",
    "CorsConfig",
    "DashboardConfig",
    "DashboardStaticFiles",
    "DevelopmentProductAccess",
    "DocsConfig",
    "EvalReportingAccess",
    "EvalsConfig",
    "EvaluationPromotionConfig",
    "OidcBearerAuth",
    "OidcSigningKeys",
    "OidcTokenError",
    "OpenAccess",
    "OperatorAccess",
    "PlaceholderOperatorAccess",
    "PlaceholderProductAccess",
    "ProductAccess",
    "ProductExecutionClaimLost",
    "ProductIdempotencyConflict",
    "ProductOperation",
    "ProductOperationExecutionClaim",
    "ProductOperationReservation",
    "ProductOperationSettlementConflict",
    "ProductOperationStore",
    "ProductPrincipal",
    "ProductRecoveryStatus",
    "ProductResultReceipt",
    "ProductResultReceiptConflict",
    "ProjectControlPlaneContext",
    "ProxyIdentityAuth",
    "PublicServiceManifest",
    "RequestTimingConfig",
    "RuntimeStoreDurability",
    "ServerAccessConfig",
    "ServerApiConfig",
    "ServerConfig",
    "ServerLifecycleConfig",
    "ServiceIdentityStoreKind",
    "ServiceMode",
    "WebAppError",
    "create_agent_service",
    "create_router",
    "create_server",
    "event_to_sse_data",
    "mount_cayu",
    "mount_dashboard",
    "serve_web_app",
]

logger = logging.getLogger(__name__)
_STORAGE_GROWTH_REPORT_TIMEOUT_SECONDS = 30.0

_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_INTERVAL_SECONDS = 30.0
_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_BATCH_SIZE = 1000
_ALLOWED_FASTAPI_OPTIONS = frozenset(
    {
        "contact",
        "description",
        "license_info",
        "lifespan",
        "openapi_tags",
        "root_path",
        "root_path_in_servers",
        "servers",
        "summary",
        "terms_of_service",
        "version",
    }
)


def _dashboard_browser_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Give the browser the bundled book unless a deployment chose one or set ``None``.

    This is display pricing only. Evaluation promotion keeps using the book a
    deployment configured explicitly.
    """

    resolved = dict(config)
    if "priceBook" not in resolved:
        resolved["priceBook"] = default_price_book().model_dump(mode="json")
    return resolved


def _configured_dashboard_price_book(config: Mapping[str, Any]) -> PriceBook | None:
    value = config.get("priceBook")
    if value is None:
        return None
    return validate_usage_rollup_price_book(value)


def create_server(
    app: CayuApp,
    *,
    config: ServerConfig,
    project_context: ProjectControlPlaneContext | None = None,
    browser_recordings: Any | None = None,
    tool_authorization_grants: Any | None = None,
    tool_call_preauthorizations: Any | None = None,
    inbox_access: InboxAccess | None = None,
    inbox_cursor_key: bytes | None = None,
    fastapi_options: Mapping[str, Any] | None = None,
) -> Any:
    """Create a FastAPI server wired to a CayuApp.

    Returns a FastAPI application with standard cayu API routes
    and optional static dashboard serving.

    Args:
        app: The CayuApp instance with registered specialists/providers.
        config: Fully resolved server identity and policy. Construct it directly
            after resolving any external settings or secrets. An authenticated
            policy's dependency returns ``AuthContext``; its ``tenant`` value is
            operator-action provenance only and does not filter Cayu data or
            provide tenant isolation.
        project_context: Optional framework-owned project identity and storage
            assembled by ``cayu serve``. Embedded servers continue to use the
            explicit low-level Evals configuration APIs.
        tool_authorization_grants: Optional ``ToolAuthorizationGrantServer``
            from ``cayu.server.authorization_grants``. Its authenticated grant
            routes are mounted under the API path; requires authenticated access.
        tool_call_preauthorizations: Optional ``ToolCallPreauthorizationServer``
            from ``cayu.server.tool_call_preauthorizations``, mounted under the API
            path like the grant routes; requires authenticated access.
        inbox_access: Optional ``cayu.server.inbox.InboxAccess`` rule deciding which
            authenticated callers may see and settle each approval, question, recovery
            item and knowledge proposal, on every route that lists or settles them,
            including the tool authorization grant routes. Without it, every
            authenticated caller may. Requires authenticated access.
        inbox_cursor_key: Optional deployment-owned 32-byte key, shared by all
            workers, that seals task keysets and the inbox cursors of callers
            ``inbox_access`` limits. Without it the server generates its own key, so its sealed
            cursors get 422 after a restart or on another worker. Pass one when
            several workers serve an inbox with an access rule.
        fastapi_options: Optional non-policy FastAPI constructor options. Cayu
            validates the option names and retains ownership of its title,
            documentation routes, and lifespan composition.
    """
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware

    if type(config) is not ServerConfig:
        raise TypeError("config must be a resolved ServerConfig instance.")
    resolved_config = config
    resolved_project_context = resolve_project_control_plane_context(project_context, app)
    resolved_deployment_kind = resolve_deployment_kind(
        resolved_config.deployment_kind,
        None if resolved_project_context is None else resolved_project_context.deployment_kind,
        default="local",
    )
    api_auth = auth_dependency_for(resolved_config.access)
    from cayu.server._browser_control_server import BrowserControlServer

    browser_control_server = None
    if resolved_config.browser_control is not None:
        runtime = app._browser_control_runtime
        if runtime is None or api_auth is None:
            raise ValueError(
                "Browser control requires application policy and authenticated access."
            )
        browser_control_server = BrowserControlServer(
            runtime=runtime, config=resolved_config.browser_control, auth=api_auth
        )
    if browser_recordings is not None:
        from cayu.server.browser_recording import BrowserRecordingServer

        if type(browser_recordings) is not BrowserRecordingServer or api_auth is None:
            raise ValueError(
                "Recording playback requires authenticated access and application policy."
            )
    if tool_authorization_grants is not None:
        from cayu.server.authorization_grants import ToolAuthorizationGrantServer

        if type(tool_authorization_grants) is not ToolAuthorizationGrantServer or api_auth is None:
            raise ValueError(
                "Tool authorization grant routes require a ToolAuthorizationGrantServer "
                "and authenticated access."
            )
        if tool_authorization_grants.service.app is not app:
            raise ValueError("Tool authorization grant routes must use this server's CayuApp.")
    if tool_call_preauthorizations is not None:
        from cayu.server.tool_call_preauthorizations import ToolCallPreauthorizationServer

        if (
            type(tool_call_preauthorizations) is not ToolCallPreauthorizationServer
            or api_auth is None
        ):
            raise ValueError(
                "Tool-call preauthorization routes require a ToolCallPreauthorizationServer "
                "and authenticated access."
            )
    # A disabled API serves no fork-controller or Cayu Cloud reader routes either.
    fork_controller_router = (
        _environment_fork_controller_router(app, resolved_config.api.path)
        if resolved_config.api.enabled
        else None
    )
    cloud_reporting_router = (
        _environment_cloud_reporting_router(
            app, resolved_config.api.path, project_context=resolved_project_context
        )
        if resolved_config.api.enabled
        else None
    )
    dashboard_auth = auth_dependency_for(resolved_config.dashboard.access or resolved_config.access)
    _warn_unsupported_fastapi()
    _bind_control_plane_roles(resolved_config.api.path, api_auth, dashboard_auth)
    lifecycle = resolved_config.lifecycle
    resolved_fastapi_options = _validate_fastapi_options(FastAPI, fastapi_options)
    if resolved_config.dashboard.enabled:
        _require_dashboard_assets(
            resolved_config.dashboard.directory,
            disable_with="dashboard.enabled=False",
        )
    user_lifespan = resolved_fastapi_options.pop("lifespan", None)
    recovery_statuses = lifecycle.startup_recovery_statuses

    async def drain_server_work() -> None:
        try:
            if browser_recordings is not None:
                await browser_recordings.drain()
            if browser_control_server is not None and not await browser_control_server.drain():
                raise RuntimeError("Browser control shutdown remains unsettled.")
        finally:
            # A retained browser owner must not prevent the application's own
            # shutdown from making progress.
            await _shutdown_cayu_app(app, timeout_s=_server_shutdown_timeout_seconds(lifecycle))

    side_effect_health = EventSideEffectRecoveryLoop(
        interval_seconds=_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_INTERVAL_SECONDS,
        batch_limit=_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_BATCH_SIZE,
    )

    async def recover_startup_state() -> _StartupRecoveryFollowUp | None:
        await _recover_persisted_event_side_effects_during_startup(
            app,
            timeout_s=lifecycle.event_side_effect_startup_timeout_seconds,
            status=side_effect_health,
        )
        follow_up: _StartupRecoveryFollowUp | None = None
        if recovery_statuses is not None:
            request = RecoveryPlanRequest(
                selection=RecoveryPlanSelection(
                    statuses=recovery_statuses,
                    inactive_for_seconds=lifecycle.recovery_inactive_after_seconds,
                )
            )
            plan = await _execute_incomplete_session_startup_recovery_page(app, request)
            continuation_request: RecoveryPlanRequest | None = None
            if plan.next_cursor is not None:
                continuation_request = request.model_copy(
                    update={
                        "selection": request.selection.model_copy(
                            update={"cursor": plan.next_cursor}
                        )
                    }
                )
            deferred_session_ids = _execution_owner_deferred_session_ids(plan)
            if continuation_request is not None or deferred_session_ids:
                follow_up = _StartupRecoveryFollowUp(
                    request=request,
                    continuation=continuation_request,
                    deferred_session_ids=tuple(deferred_session_ids),
                )
        await app.resume_pending_interruption_cascades(
            interrupting_inactive_for_seconds=(lifecycle.recovery_inactive_after_seconds)
        )
        return follow_up

    @asynccontextmanager
    async def cayu_lifespan(server):
        _require_open_app(app)
        side_effect_recovery_task: asyncio.Task[None] | None = None
        incomplete_session_recovery_task: asyncio.Task[None] | None = None
        attention_repair_task: asyncio.Task[None] | None = None
        event_watcher_task: asyncio.Task[None] | None = None
        storage_growth_task: asyncio.Task[None] | None = None
        orphan_reconciliation_task: asyncio.Task[None] | None = None
        grant_reconciliation_task: asyncio.Task[Any] | None = None
        try:
            # aclose() owns stopping them, within the shutdown deadline.
            await app.start_managed_settings(role="web")
            await app.start_model_slots()
            if browser_recordings is not None:
                browser_recordings.start()
            follow_up = await recover_startup_state()
            incomplete_session_recovery_task = _start_incomplete_session_startup_recovery(
                app,
                follow_up,
            )
            side_effect_recovery_task = _start_persisted_event_side_effect_recovery(
                app, side_effect_health
            )
            attention_repair_task = _start_human_attention_repair(app)
            event_watcher_task = _start_registered_event_watchers(app)
            storage_growth_task = _start_storage_growth_report(app)
            orphan_reconciliation_task = _start_orphaned_session_reconciliation(app, lifecycle)
            grant_reconciliation_task = _start_staged_grant_reconciliation(app)
            yield
        finally:
            try:
                try:
                    # Stop the server's own loops before the app seals, so
                    # neither starts new work against a closing application.
                    await _cancel_background_task(orphan_reconciliation_task)
                    await _cancel_background_task(grant_reconciliation_task)
                    await _cancel_background_task(event_watcher_task)
                    await _cancel_background_task(storage_growth_task)
                    await _cancel_background_task(incomplete_session_recovery_task)
                    await _cancel_background_task(attention_repair_task)
                    await _cancel_background_task(side_effect_recovery_task)
                finally:
                    await drain_server_work()
            finally:
                await _close_project_control_plane_context(resolved_project_context)

    @asynccontextmanager
    async def policy_lifespan(server):
        resources = nullcontext() if user_lifespan is None else user_lifespan(server)
        async with (
            resources as state,
            cayu_lifespan(server),
            cloud_inventory_lifespan(
                app,
                project_root=(
                    None
                    if resolved_project_context is None
                    else resolved_project_context.app_manifest_project_root
                ),
            ),
        ):
            yield state

    resolved_fastapi_options["lifespan"] = policy_lifespan
    resolved_fastapi_options["debug"] = False
    if resolved_config.docs.enabled:
        resolved_fastapi_options["docs_url"] = "/docs"
        resolved_fastapi_options["redoc_url"] = "/redoc"
        resolved_fastapi_options["openapi_url"] = "/openapi.json"
    else:
        resolved_fastapi_options["docs_url"] = None
        resolved_fastapi_options["redoc_url"] = None
        resolved_fastapi_options["openapi_url"] = None

    server = FastAPI(title=resolved_config.title, **resolved_fastapi_options)
    server.state.cayu_event_side_effect_recovery = side_effect_health
    server.state.cayu_server_config = resolved_config
    server.state.cayu_server_config_summary = resolved_config.safe_summary()
    server.state.cayu_project_control_plane_summary = (
        None if resolved_project_context is None else resolved_project_context.safe_summary()
    )

    # Innermost: a route's response ends who is asking before any background task runs.
    server.add_middleware(ResponseSent)
    # Just outside it, so a heavy read cancelled because its client left ends here quietly.
    server.add_middleware(ClientDisconnectMiddleware)
    # Each request's verified proxy identity is forwarded to Cayu Cloud's connection broker
    # only while the request is served.
    server.add_middleware(ServingRequest)
    if resolved_config.cors.allowed_origins:
        server.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_config.cors.allowed_origins),
            allow_methods=list(resolved_config.cors.allow_methods),
            allow_headers=list(resolved_config.cors.allow_headers),
            allow_credentials=resolved_config.cors.allow_credentials,
        )
    # Added last so it is the outermost application middleware and times the
    # complete request, including CORS handling.
    request_timing = _install_request_timing(
        server,
        resolved_config.request_timing,
        api_path=resolved_config.api.path,
        observe_prefix=None,
    )

    session_store = app.session_store
    task_store = app.task_store
    knowledge_store = app.knowledge_store
    control_plane_path = resolved_config.api.path
    if resolved_config.api.enabled:
        browser_client_base = browser_client_base_path(control_plane_path)
        resolved_dashboard_runtime_config = dict(
            thaw_json_value(resolved_config.dashboard.runtime_config)
        )
        pricing_metadata = (
            dashboard_pricing_metadata(_dashboard_browser_config(resolved_dashboard_runtime_config))
            if resolved_config.dashboard.enabled
            else None
        )
        configured_dashboard_price_book = (
            _configured_dashboard_price_book(resolved_dashboard_runtime_config)
            if resolved_config.dashboard.enabled
            else None
        )
        evaluation_promotion_pricing = (
            configured_dashboard_price_book
            if resolved_config.evaluation_promotion is not None
            else None
        )
        router = create_router(
            cayu_app=app,
            session_store=session_store,
            task_store=task_store,
            knowledge_store=knowledge_store,
            knowledge_access_scope=app.knowledge_access_scope,
            knowledge_review_namespace=app.knowledge_review_namespace,
            knowledge_review_labels=app.knowledge_review_labels,
            auth=api_auth,
            api_path=control_plane_path,
            openapi_url=server.openapi_url,
            replay_idle_timeout_s=lifecycle.replay_idle_timeout_s,
            session_follow_heartbeat_s=lifecycle.session_follow_heartbeat_s,
            session_follow_max_streams_per_principal=(
                lifecycle.session_follow_max_streams_per_principal
            ),
            session_follow_max_streams_per_session=lifecycle.session_follow_max_streams_per_session,
            dashboard_configured=resolved_config.dashboard.enabled,
            browser_recordings_configured=browser_recordings is not None,
            tool_authorization_grants_configured=tool_authorization_grants is not None,
            dashboard_pricing_configured=pricing_metadata is not None,
            deployment_name=resolved_config.deployment_name,
            deployment_kind=resolved_deployment_kind,
            dashboard_access_authenticated=(
                None if not resolved_config.dashboard.enabled else dashboard_auth is not None
            ),
            docs_enabled=resolved_config.docs.enabled,
            dashboard_pricing_metadata=pricing_metadata,
            evaluation_promotion=resolved_config.evaluation_promotion,
            evaluation_promotion_pricing=evaluation_promotion_pricing,
            generated_evals_pricing=configured_dashboard_price_book,
            evals=resolved_config.evals,
            eval_reporting=resolved_config.eval_reporting,
            inbox_access=inbox_access,
            inbox_cursor_key=inbox_cursor_key,
            _project_context=resolved_project_context,
            _browser_client_base_path=browser_client_base,
            _request_timing=request_timing,
        )
        server.include_router(router)
        if browser_client_base is not None:
            server.include_router(
                browser_client_router(base_path=browser_client_base, auth=api_auth)
            )
        if browser_control_server is not None:
            server.include_router(browser_control_server.router, prefix=control_plane_path)
        if browser_recordings is not None:
            server.include_router(
                browser_recordings.router(auth=api_auth), prefix=control_plane_path
            )
        if tool_authorization_grants is not None:
            server.include_router(
                tool_authorization_grants.router(auth=api_auth, inbox_access=inbox_access),
                prefix=control_plane_path,
            )
        if tool_call_preauthorizations is not None:
            server.include_router(
                tool_call_preauthorizations.router(auth=api_auth), prefix=control_plane_path
            )
    if fork_controller_router is not None:
        server.include_router(fork_controller_router)
    if cloud_reporting_router is not None:
        server.include_router(cloud_reporting_router)

    if resolved_config.dashboard.enabled:
        dashboard_mounted = mount_dashboard(
            server,
            dashboard_dir=resolved_config.dashboard.directory,
            dashboard_path=resolved_config.dashboard.path,
            auth=dashboard_auth,
            api_base_url=control_plane_path,
            dashboard_config=_with_human_review_purpose(
                _dashboard_browser_config(
                    thaw_json_value(resolved_config.dashboard.runtime_config)
                ),
                app,
            ),
        )
        if not dashboard_mounted:
            raise _dashboard_assets_unavailable_error(
                resolved_config.dashboard.directory,
                disable_with="dashboard.enabled=False",
            )

    claim_cayu_routes(server)
    return server


def _with_human_review_purpose(config: dict[str, Any], app: CayuApp) -> dict[str, Any]:
    """Point the dashboard at the policy's review purpose unless the config names one."""

    purpose = app.human_review_purpose
    if purpose is None or config.get("humanReviewPurpose") is not None:
        return config
    return {**config, "humanReviewPurpose": purpose}


def _validate_fastapi_options(
    fastapi_cls: type[Any],
    options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise TypeError("fastapi_options must be a mapping of FastAPI constructor options.")
    if any(not isinstance(name, str) for name in options):
        raise TypeError("fastapi_options keys must be strings.")

    resolved_options = dict(options)
    disallowed = sorted(resolved_options.keys() - _ALLOWED_FASTAPI_OPTIONS)
    if disallowed:
        raise ValueError(
            "Unsupported or policy-bearing FastAPI options: "
            f"{', '.join(disallowed)}. Use ServerConfig for Cayu policy or "
            "mount_cayu() when the host application must own broader FastAPI behavior."
        )

    supported_options = {
        name
        for name, parameter in signature(fastapi_cls).parameters.items()
        if parameter.kind is not Parameter.VAR_KEYWORD
    }
    unsupported = sorted(resolved_options.keys() - supported_options)
    if unsupported:
        raise ValueError(f"Unsupported FastAPI options: {', '.join(unsupported)}.")
    return resolved_options


def mount_cayu(
    server: Any,
    app: CayuApp,
    *,
    path: str = "/cayu",
    deployment_kind: DeploymentKind | None = None,
    dashboard: bool = True,
    dashboard_dir: str | Path | None = None,
    access: ServerAccessConfig,
    dashboard_config: dict[str, Any] | None = None,
    evaluation_promotion: EvaluationPromotionConfig | None = None,
    evals: EvalsConfig | None = None,
    eval_reporting: EvalReportingAccess | None = None,
    replay_idle_timeout_s: float = DEFAULT_REPLAY_IDLE_TIMEOUT_SECONDS,
    session_follow_heartbeat_s: float = DEFAULT_SESSION_FOLLOW_HEARTBEAT_SECONDS,
    session_follow_max_streams_per_principal: int = (
        DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_PRINCIPAL
    ),
    session_follow_max_streams_per_session: int = DEFAULT_SESSION_FOLLOW_MAX_STREAMS_PER_SESSION,
    event_side_effect_startup_timeout_seconds: float = (
        DEFAULT_EVENT_SIDE_EFFECT_STARTUP_TIMEOUT_SECONDS
    ),
    interruption_shutdown_grace_seconds: float = DEFAULT_INTERRUPTION_SHUTDOWN_GRACE_SECONDS,
    knowledge_publication_shutdown_grace_seconds: float = (
        DEFAULT_KNOWLEDGE_PUBLICATION_SHUTDOWN_GRACE_SECONDS
    ),
    interruption_recovery_inactive_after_seconds: int = DEFAULT_RECOVERY_INACTIVE_AFTER_SECONDS,
    continuation_loop_policy_provider: (
        Callable[[str], Awaitable[tuple[LoopPolicy, ...]]] | None
    ) = None,
    inbox_access: InboxAccess | None = None,
    inbox_cursor_key: bytes | None = None,
    name: str = "cayu-dashboard",
    request_timing: RequestTimingConfig | bool | None = None,
    observe_host_requests: bool = False,
    _project_context: ProjectControlPlaneContext | None = None,
    _system_diagnostics_snapshot_sink: (Callable[[SystemDiagnosticsSnapshot], None] | None) = None,
) -> None:
    """Mount CAYU's control plane and dashboard into an existing FastAPI app.

    This is the high-level adapter for product apps that already own their
    server. It mounts API routes at ``{path}/api`` and the dashboard shell at
    ``{path}``, so the browser can use one same-origin product path. The
    dependency-free browser client is served at ``{path}/client.js`` with types
    at ``{path}/client.d.ts``, even when ``dashboard=False``. Its composed
    lifespan recovers persisted event side effects, then cascade parents
    inactive for at least ``interruption_recovery_inactive_after_seconds``. On
    shutdown it closes the app with ``app.aclose()`` under one deadline of
    ``interruption_shutdown_grace_seconds`` plus
    ``knowledge_publication_shutdown_grace_seconds``, and logs every step that
    did not settle. A shut-down app cannot start another lifespan.

    ``access`` explicitly selects authenticated or deliberately open access to
    the complete mounted surface. ``AuthenticatedAccess`` wraps the existing
    auth dependency contract. Authentication does not make the surface
    tenant-scoped: ``AuthContext.tenant`` is operator-action provenance only,
    and Cayu's built-in reads are not filtered by it. Treat the mount as an
    operator surface unless the host application enforces end-to-end tenant
    authorization and storage isolation.

    ``OpenAccess(trusted_local_development=True)`` is the embedded equivalent of
    ``cayu serve --dev``: every mounted route rejects requests unless both the
    client address and the ``Host`` header are loopback, and in exchange durable
    ``evals`` and ``evaluation_promotion`` are available without an auth
    dependency.

    The dashboard page sends its own ``Content-Security-Policy``. A host that
    applies a policy to the mount path must allow at least what
    ``cayu.server.static.dashboard_content_security_policy`` returns: the hashed
    inline config script, inline styles, ``base-uri 'self'``, ``blob:``/``data:``
    images and media, and ``connect-src`` for the API origin.

    ``dashboard_config`` must be a JSON object. Cayu validates and copies it
    before modifying the host application. ``evaluation_promotion`` remains
    disabled unless a complete configuration is supplied and requires
    authenticated or trusted-local ``access``. Durable eval execution likewise
    remains disabled unless complete ``evals`` wiring is supplied.
    ``continuation_loop_policy_provider`` lets an embedding boundary attach
    trusted in-process policies to control-plane continuations; HTTP callers
    cannot supply or serialize those policies. ``inbox_access`` decides which
    authenticated callers may see and settle each approval, question, recovery
    item and knowledge proposal, on every mounted route that lists or settles them;
    without it every authenticated caller may. ``inbox_cursor_key`` is an optional
    32-byte deployment key, shared by all workers, that seals task keysets and
    inbox cursors of callers the rule limits; without it the server generates its own.

    ``request_timing`` records per-request cost for the mounted Cayu routes, and
    for every host route as well when ``observe_host_requests`` is true. The
    default (``None``) turns it on for local development, meaning deliberate
    ``OpenAccess`` or a mount assembled by ``cayu serve``, and leaves it off for
    other authenticated mounts. Pass ``True`` or a ``RequestTimingConfig`` to
    opt in, or ``False`` to turn it off. ``observe_host_requests=True`` also opts
    in unless timing is explicitly off.
    """
    host_routes = tuple(server.routes)
    resolved_project_context = resolve_project_control_plane_context(_project_context, app)
    deployment_kind = resolve_deployment_kind(
        deployment_kind,
        None if resolved_project_context is None else resolved_project_context.deployment_kind,
        default="embedded",
    )
    auth = auth_dependency_for(access)
    mount_path = normalize_dashboard_path(path, field_name="path")
    api_path = _join_public_paths(mount_path, "api")
    resolved_request_timing = _resolve_mount_request_timing(
        request_timing,
        observe_host_requests=observe_host_requests,
        open_access=isinstance(access, OpenAccess),
        cayu_serve=resolved_project_context is not None,
    )
    prepared_dashboard: tuple[str, DashboardStaticFiles] | None = None
    resolved_dashboard_config = _with_human_review_purpose(
        normalize_dashboard_runtime_config(
            {} if dashboard_config is None else dashboard_config,
            field_name="dashboard_config",
        ),
        app,
    )
    if dashboard:
        prepared_dashboard = _prepare_dashboard_mount(
            dashboard_dir=dashboard_dir,
            dashboard_path=mount_path,
            auth=auth,
            api_base_url=api_path,
            dashboard_config=resolved_dashboard_config,
        )
        if prepared_dashboard is None:
            raise _dashboard_assets_unavailable_error(
                dashboard_dir,
                disable_with="dashboard=False",
            )
    event_side_effect_startup_timeout_seconds = _validate_positive_seconds(
        event_side_effect_startup_timeout_seconds,
        "event_side_effect_startup_timeout_seconds",
    )
    interruption_shutdown_grace_seconds = _validate_positive_seconds(
        interruption_shutdown_grace_seconds,
        "interruption_shutdown_grace_seconds",
    )
    knowledge_publication_shutdown_grace_seconds = _validate_positive_seconds(
        knowledge_publication_shutdown_grace_seconds,
        "knowledge_publication_shutdown_grace_seconds",
    )
    if (
        type(interruption_recovery_inactive_after_seconds) is not int
        or interruption_recovery_inactive_after_seconds < 0
    ):
        raise ValueError(
            "interruption_recovery_inactive_after_seconds must be a non-negative integer."
        )
    mount_request_timing = (
        None
        if resolved_request_timing is None
        else RequestTimingRecorder(
            resolved_request_timing,
            excluded_routes=frozenset({_request_cost_route(api_path)}),
        )
    )
    router = create_router(
        cayu_app=app,
        session_store=app.session_store,
        task_store=app.task_store,
        knowledge_store=app.knowledge_store,
        knowledge_access_scope=app.knowledge_access_scope,
        knowledge_review_namespace=app.knowledge_review_namespace,
        knowledge_review_labels=app.knowledge_review_labels,
        auth=auth,
        api_path=api_path,
        openapi_url=getattr(server, "openapi_url", None),
        replay_idle_timeout_s=replay_idle_timeout_s,
        session_follow_heartbeat_s=session_follow_heartbeat_s,
        session_follow_max_streams_per_principal=session_follow_max_streams_per_principal,
        session_follow_max_streams_per_session=session_follow_max_streams_per_session,
        dashboard_configured=dashboard,
        dashboard_pricing_configured=(
            prepared_dashboard is not None and prepared_dashboard[1].dashboard_pricing_configured
        ),
        deployment_name=None,
        deployment_kind=deployment_kind,
        dashboard_access_authenticated=(auth is not None if dashboard else None),
        docs_enabled=None,
        dashboard_pricing_metadata=(
            None if prepared_dashboard is None else prepared_dashboard[1].dashboard_pricing_metadata
        ),
        evaluation_promotion=evaluation_promotion,
        evaluation_promotion_pricing=(
            None
            if prepared_dashboard is None or evaluation_promotion is None
            else _configured_dashboard_price_book(resolved_dashboard_config)
        ),
        generated_evals_pricing=(
            None
            if prepared_dashboard is None
            else _configured_dashboard_price_book(resolved_dashboard_config)
        ),
        evals=evals,
        eval_reporting=eval_reporting,
        continuation_loop_policy_provider=continuation_loop_policy_provider,
        inbox_access=inbox_access,
        inbox_cursor_key=inbox_cursor_key,
        _project_context=resolved_project_context,
        _system_diagnostics_snapshot_sink=_system_diagnostics_snapshot_sink,
        _browser_client_base_path=mount_path,
        _request_timing=mount_request_timing,
    )
    client_router = browser_client_router(base_path=mount_path, auth=auth)
    fork_controller_router = _environment_fork_controller_router(app, api_path)
    cloud_reporting_router = _environment_cloud_reporting_router(
        app, api_path, project_context=resolved_project_context
    )

    # All caller-controlled values and route construction are validated before
    # changing the host application. A rejected mount must leave it reusable.
    server.add_middleware(ClientDisconnectMiddleware, path_prefix=api_path)
    server.add_middleware(ServingRequest)
    # Innermost, inside any middleware the host registered before mounting Cayu: a route's
    # response ends who is asking before a host middleware's background task runs.
    server.user_middleware.append(Middleware(ResponseSent))
    _install_request_timing(
        server,
        resolved_request_timing,
        api_path=api_path,
        observe_prefix=None if observe_host_requests else mount_path,
        recorder=mount_request_timing,
    )
    _compose_interruption_drain_lifespan(
        server,
        app,
        timeout_s=interruption_shutdown_grace_seconds,
        knowledge_publication_timeout_s=knowledge_publication_shutdown_grace_seconds,
        recovery_inactive_after_seconds=interruption_recovery_inactive_after_seconds,
        side_effect_startup_timeout_s=event_side_effect_startup_timeout_seconds,
        project_context=resolved_project_context,
    )
    server.state.cayu_project_control_plane_summary = (
        None if resolved_project_context is None else resolved_project_context.safe_summary()
    )
    _warn_unsupported_fastapi()
    _bind_control_plane_roles(api_path, auth)
    server.include_router(router)
    server.include_router(client_router)
    if fork_controller_router is not None:
        server.include_router(fork_controller_router)
    if cloud_reporting_router is not None:
        server.include_router(cloud_reporting_router)
    if prepared_dashboard is not None:
        prepared_mount_path, dashboard_app = prepared_dashboard
        _attach_dashboard_mount(
            server,
            mount_path=prepared_mount_path,
            dashboard_app=dashboard_app,
            name=name,
        )
    claim_cayu_routes(server, before=host_routes)


_SUPPORTED_FASTAPI_MINORS = range(115, 137)


def _warn_unsupported_fastapi() -> None:
    from fastapi import __version__

    # Keep the bounds aligned with the server extra. A host can supply its
    # own FastAPI without installing the extra or a version parsing library.
    release = re.fullmatch(r"0\.(\d+)(?:\.\d+)*(?:\.post\d+)?(?:\+[\w.-]+)?", __version__)
    if release is None or int(release[1]) not in _SUPPORTED_FASTAPI_MINORS:
        logger.warning(
            "FastAPI version %s is outside the supported range. "
            "Install 'cayu[server]' to use fastapi>=0.%d,<0.%d.",
            __version__,
            _SUPPORTED_FASTAPI_MINORS.start,
            _SUPPORTED_FASTAPI_MINORS.stop,
        )


def _bind_control_plane_roles(api_path: str, *dependencies: Any) -> None:
    """Tell each auth dependency's ``ControlPlaneRoles`` where the API is served."""

    for dependency in dependencies:
        roles = getattr(dependency, "control_plane_roles", None)
        if isinstance(roles, ControlPlaneRoles):
            roles.add_api_path(api_path)


def _resolve_mount_request_timing(
    request_timing: RequestTimingConfig | bool | None,
    *,
    observe_host_requests: bool,
    open_access: bool,
    cayu_serve: bool,
) -> RequestTimingConfig | None:
    if type(observe_host_requests) is not bool:
        raise TypeError("observe_host_requests must be a bool.")
    if request_timing is None:
        enabled = open_access or cayu_serve or observe_host_requests
        return RequestTimingConfig() if enabled else None
    if request_timing is True:
        return RequestTimingConfig()
    if request_timing is False:
        if observe_host_requests:
            raise ValueError("observe_host_requests requires request timing.")
        return None
    if type(request_timing) is not RequestTimingConfig:
        raise TypeError("request_timing must be a RequestTimingConfig, a bool, or None.")
    return request_timing


def _request_cost_route(api_path: str) -> str:
    return _join_public_paths(api_path, "diagnostics/requests")


def _install_request_timing(
    server: Any,
    config: RequestTimingConfig | None,
    *,
    api_path: str,
    observe_prefix: str | None,
    recorder: RequestTimingRecorder | None = None,
) -> RequestTimingRecorder | None:
    if config is None:
        return None
    if recorder is None:
        # The summary route itself is not recorded, so measuring cost does
        # not add to it.
        recorder = RequestTimingRecorder(
            config,
            excluded_routes=frozenset({_request_cost_route(api_path)}),
        )
    server.add_middleware(
        RequestTimingMiddleware,
        recorder=recorder,
        observe_prefix=observe_prefix,
    )
    server.state.cayu_request_timing = recorder
    # Whether Cayu's request log has a line for every request this server answers, so a
    # runner such as `cayu serve` can leave out the server's own access log.
    server.state.cayu_request_log_covers_server = config.request_log and observe_prefix in {
        None,
        "/",
    }
    return recorder


def mount_dashboard(
    server: Any,
    *,
    dashboard_dir: str | Path | None = None,
    dashboard_path: str | None = "/cayu",
    auth: AuthDependency | None = None,
    api_base_url: str = SERVER_API_PREFIX,
    dashboard_config: dict[str, Any] | None = None,
    name: str = "dashboard",
) -> bool:
    """Mount the built CAYU dashboard on a FastAPI app.

    Product apps that compose CAYU with ``create_router`` can call this helper
    after registering their API routes. It serves one subpath-safe dashboard
    build under ``dashboard_path`` and injects runtime config so the dashboard
    uses the selected mount path.

    ``auth`` protects only the dashboard shell and static assets; the API at
    ``api_base_url`` must have its own equivalent protection. A returned
    ``AuthContext.tenant`` is provenance only and does not filter dashboard or
    API data. Treat this helper as an operator surface unless the host proves
    end-to-end tenant authorization and storage isolation.

    ``dashboard_config`` must be a JSON object. Cayu validates and takes an
    owned copy before registering any dashboard route.

    Returns ``True`` when a dashboard was mounted and ``False`` when mounting
    was disabled, the dashboard directory is absent, or its ``index.html``
    entrypoint is unavailable.
    """
    prepared_dashboard = _prepare_dashboard_mount(
        dashboard_dir=dashboard_dir,
        dashboard_path=dashboard_path,
        auth=auth,
        api_base_url=api_base_url,
        dashboard_config=dashboard_config,
    )
    if prepared_dashboard is None:
        return False

    mount_path, dashboard_app = prepared_dashboard
    _attach_dashboard_mount(
        server,
        mount_path=mount_path,
        dashboard_app=dashboard_app,
        name=name,
    )
    return True


def _prepare_dashboard_mount(
    *,
    dashboard_dir: str | Path | None,
    dashboard_path: str | None,
    auth: AuthDependency | None,
    api_base_url: str,
    dashboard_config: dict[str, Any] | None,
) -> tuple[str, DashboardStaticFiles] | None:
    if dashboard_path is None:
        return None

    mount_path = normalize_dashboard_path(dashboard_path, field_name="dashboard_path")
    api_url = _normalize_api_base_url(api_base_url)
    dist_path = _dashboard_assets_path(dashboard_dir)
    if not dist_path.is_dir() or not (dist_path / "index.html").is_file():
        return None

    dashboard_app = DashboardStaticFiles(
        directory=str(dist_path),
        html=True,
        auth=auth,
        base_path=mount_path,
        api_base_url=api_url,
        dashboard_config=_dashboard_browser_config(
            normalize_dashboard_runtime_config(
                {} if dashboard_config is None else dashboard_config,
                field_name="dashboard_config",
            )
        ),
    )
    return mount_path, dashboard_app


def _attach_dashboard_mount(
    server: Any,
    *,
    mount_path: str,
    dashboard_app: DashboardStaticFiles,
    name: str,
) -> None:

    if mount_path != "/":

        async def redirect_to_dashboard(request: Request) -> RedirectResponse:
            canonical_url = request.url.replace(path=f"{request.url.path}/")
            return RedirectResponse(canonical_url, status_code=307)

        server.add_api_route(
            mount_path,
            redirect_to_dashboard,
            methods=["GET", "HEAD"],
            include_in_schema=False,
            name=f"{name}-slash-redirect",
        )

    server.mount(
        mount_path,
        dashboard_app,
        name=name,
    )


def _dashboard_assets_path(dashboard_dir: str | Path | None) -> Path:
    if isinstance(dashboard_dir, str):
        dashboard_dir = require_clean_nonblank(dashboard_dir, "dashboard_dir")
    return Path(dashboard_dir) if dashboard_dir is not None else Path(__file__).parent / "dashboard"


def _dashboard_assets_unavailable_error(
    dashboard_dir: str | Path | None,
    *,
    disable_with: str,
) -> RuntimeError:
    return RuntimeError(
        "Dashboard assets are unavailable at "
        f"{_dashboard_assets_path(dashboard_dir)}. The directory must contain index.html. "
        f"Set {disable_with} when the dashboard is intentionally omitted."
    )


def _require_dashboard_assets(
    dashboard_dir: str | Path | None,
    *,
    disable_with: str,
) -> None:
    dashboard_path = _dashboard_assets_path(dashboard_dir)
    if not dashboard_path.is_dir() or not (dashboard_path / "index.html").is_file():
        raise _dashboard_assets_unavailable_error(
            dashboard_dir,
            disable_with=disable_with,
        )


def _validate_positive_seconds(value: float, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{field_name} must be a finite positive number.")
    return float(value)


_SHUTDOWN_STEP_LOG_SUBJECTS = {
    "open_operations": "Runs and other admitted operations",
    "cloud_workers": "Cayu Cloud pollers",
    "browser_control": "Browser control",
    "provider_reconciliations": "Provider-operation reconciliations",
    "background_interruptions": "Background interruption cascades",
    "recovery_cleanups": "Supervised recovery cleanups",
    "provider_operation_cancellations": "Provider-operation cancellations",
    "environment_cleanups": "Retained environment cleanups",
    "idle_environment_resources": "Idle environment resources",
    "knowledge_publications": "Retained knowledge publications",
    "collaboration_requests": "Collaboration requests",
    "session_exports": "Session exports",
    "verified_completions": "Completion verification and result resolution",
    "event_watchers": "Event watcher deliveries",
    "session_operations": "Detached session writes",
    "knowledge_rechecks": "Knowledge rechecks left running after a use",
    "mcp_toolsets": "MCP toolset refreshes",
    "runtime_timing": "Runtime timing delivery",
    "owned_resources": "Application-owned resources",
}


def _require_open_app(app: CayuApp) -> None:
    if app.lifecycle_state != "open":
        raise RuntimeError(
            "This CayuApp was already shut down; build a new app for each server lifespan."
        )


def _server_shutdown_timeout_seconds(lifecycle: ServerLifecycleConfig) -> float:
    return (
        lifecycle.interruption_shutdown_grace_seconds
        + lifecycle.knowledge_publication_shutdown_grace_seconds
    )


async def _shutdown_cayu_app(app: CayuApp, *, timeout_s: float) -> None:
    """Close the application under one deadline and log every unsettled step."""

    try:
        outcome = await app.aclose(timeout_s=timeout_s)
    except Exception as error:
        # Content-free: an exception message can carry secrets.
        logger.error("Failed to shut down the Cayu application (%s).", type(error).__qualname__)
        await cut_off_drives(app)
        return
    await cut_off_drives(app)
    for step in outcome.steps:
        subject = _SHUTDOWN_STEP_LOG_SUBJECTS.get(step.subsystem, step.subsystem)
        if step.status == "failed":
            logger.error("%s failed during shutdown (%s).", subject, step.failure_type)
        elif (
            step.subsystem == "provider_operation_cancellations"
            and step.status == "incomplete"
            and step.reason != "unowned_cancellations"
            # Claim heartbeats or renewal writes alone get the generic message.
            and app.provider_operation_cancellation_status().active_owners
        ):
            logger.warning(
                "%d provider-operation cancellation owner(s) remained unresolved after the "
                "%.3fs shutdown grace period.",
                app.provider_operation_cancellation_status().active_owners,
                outcome.timeout_seconds,
            )
        elif step.status == "incomplete":
            logger.warning(
                "%s did not settle within the %.3fs shutdown grace period (%s).",
                subject,
                outcome.timeout_seconds,
                step.reason,
            )


async def _recover_persisted_event_side_effects_until_idle(
    app: CayuApp,
    status: EventSideEffectRecoveryLoop | None = None,
) -> None:
    while True:
        started = time.monotonic()
        if status is not None:
            status.state = "running"
            status.started_at = status.started_at or datetime.now(UTC)
            status.last_sweep_started_at = datetime.now(UTC)
            status.sweep_attempts += 1
        try:
            recovered = await app.recover_persisted_event_side_effects(
                limit=_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_BATCH_SIZE
            )
            remaining = (
                None
                if recovered
                else await app.session_store.list_persisted_event_side_effect_deliveries(
                    claimable_only=True,
                    limit=1,
                )
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            if status is not None:
                status.last_sweep_completed_at = datetime.now(UTC)
                status.last_duration_seconds = time.monotonic() - started
                status.consecutive_failures += 1
                status.sweep_failures += 1
                status.last_error = safe_error("failure")
                status.last_error_at = status.last_sweep_completed_at
            raise
        else:
            if status is not None:
                status.last_sweep_completed_at = datetime.now(UTC)
                status.last_success_at = status.last_sweep_completed_at
                status.last_duration_seconds = time.monotonic() - started
                status.last_delivered_count = len(recovered)
                status.last_success_saturated = (
                    len(recovered) == _PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_BATCH_SIZE
                )
                status.saturated_batches += int(status.last_success_saturated)
                status.consecutive_failures = 0
                status.sweep_successes += 1
                status.delivered_rows += len(recovered)
        # Failed deliveries receive a durable retry deadline and are omitted
        # from the result. Check the store once more before declaring the
        # backlog idle so a full page of poison events cannot strand later work.
        if recovered:
            continue
        if not remaining:
            return


async def _recover_persisted_event_side_effects_during_startup(
    app: CayuApp,
    *,
    timeout_s: float,
    status: EventSideEffectRecoveryLoop | None = None,
) -> None:
    timeout = asyncio.timeout(timeout_s)
    try:
        async with timeout:
            await _recover_persisted_event_side_effects_until_idle(app, status)
    except TimeoutError:
        if not timeout.expired():
            logger.warning(
                "Persisted event side-effect startup sweep timed out; background recovery will retry."
            )
            return
        logger.warning(
            "Persisted event side-effect startup recovery exceeded %.3fs; "
            "unfinished durable handoffs will remain eligible for background recovery.",
            timeout_s,
        )

    except Exception:
        logger.warning(
            "Persisted event side-effect startup sweep failed; background recovery will retry."
        )


async def _recover_persisted_event_side_effects_forever(
    app: CayuApp,
    status: EventSideEffectRecoveryLoop | None = None,
) -> None:
    try:
        while True:
            await asyncio.sleep(_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_INTERVAL_SECONDS)
            try:
                await _recover_persisted_event_side_effects_until_idle(app, status)
            except asyncio.CancelledError:
                raise
            except Exception:
                if status is None or status.consecutive_failures == 1:
                    logger.warning(
                        "Persisted event side-effect recovery failed; inspect protected health."
                    )
    finally:
        if status is not None:
            status.state = "stopped"


@dataclass(frozen=True)
class _StartupRecoveryFollowUp:
    """Background startup recovery left after the first, readiness-blocking page."""

    request: RecoveryPlanRequest
    continuation: RecoveryPlanRequest | None
    deferred_session_ids: tuple[str, ...]


def _execution_owner_deferred_session_ids(plan: RecoveryPlan) -> list[str]:
    return [
        item.session_id
        for item in plan.items
        if any(
            blocker.code is RecoveryBlockerCode.ACTIVE_EXECUTION_OWNER for blocker in item.blockers
        )
    ]


async def _continue_incomplete_session_startup_recovery(
    app: CayuApp,
    request: RecoveryPlanRequest,
    deferred_session_ids: list[str] | None = None,
) -> None:
    seen_cursors = {request.selection.cursor}
    while True:
        plan = await _execute_incomplete_session_startup_recovery_page(app, request)
        if deferred_session_ids is not None:
            deferred_session_ids.extend(_execution_owner_deferred_session_ids(plan))
        if plan.next_cursor is None:
            return
        if plan.next_cursor in seen_cursors:
            raise RuntimeError("Incomplete-session startup recovery returned a repeated cursor.")
        seen_cursors.add(plan.next_cursor)
        request = request.model_copy(
            update={"selection": request.selection.model_copy(update={"cursor": plan.next_cursor})}
        )
        # A large durable backlog must not monopolize the server event loop.
        await asyncio.sleep(0)


async def _execute_incomplete_session_startup_recovery_page(
    app: CayuApp,
    request: RecoveryPlanRequest,
) -> RecoveryPlan:
    """Inspect and execute one exact, bounded registered-app startup page."""

    plan = await app.plan_recovery(request)
    await app.execute_recovery(
        RecoveryExecutionRequest(
            plan=plan,
            execution_id=f"server-startup:{plan.plan_id}",
            max_concurrency=_STARTUP_RECOVERY_MAX_CONCURRENCY,
        )
    )
    return plan


async def _startup_execution_owner_retry_delay(
    app: CayuApp,
    session_ids: list[str],
    statuses: frozenset[SessionStatus],
) -> tuple[list[str], float]:
    """Keep sessions still in the startup selection and wait out their live leases."""

    retained: list[str] = []
    latest_expiry: datetime | None = None
    for session_id in session_ids:
        private_session_id = await app._resolve_public_session_id(session_id)
        session = await app.session_store.load(private_session_id)
        if session is None or session.status not in statuses:
            continue
        retained.append(session_id)
        execution = await app.inspect_session_execution(private_session_id)
        if execution.state == "executing" and execution.lease_expires_at is not None:
            expiry = execution.lease_expires_at
            latest_expiry = expiry if latest_expiry is None else max(latest_expiry, expiry)
    delay = 0.0
    if latest_expiry is not None:
        delay = max(0.0, (latest_expiry - datetime.now(UTC)).total_seconds())
    return retained, min(
        delay + _STARTUP_EXECUTION_OWNER_RETRY_MARGIN_SECONDS,
        _STARTUP_EXECUTION_OWNER_RETRY_MAX_DELAY_SECONDS,
    )


async def _retry_execution_owner_deferred_startup_recovery(
    app: CayuApp,
    request: RecoveryPlanRequest,
    deferred_session_ids: list[str],
) -> None:
    """Re-plan sessions skipped for a live execution lease once the lease expires.

    A restart inside the lease window sees the crashed process's lease as live.
    The retried plan keeps the startup inactivity threshold, so a run that
    renewed its lease or made progress in the meantime is still left alone.
    """

    statuses = request.selection.statuses
    item_limit = RecoveryPlanBounds().item_limit
    for _ in range(_STARTUP_EXECUTION_OWNER_RETRY_PASSES):
        deferred_session_ids, delay = await _startup_execution_owner_retry_delay(
            app, deferred_session_ids, statuses
        )
        if not deferred_session_ids:
            return
        await asyncio.sleep(delay)
        still_deferred: list[str] = []
        for start in range(0, len(deferred_session_ids), item_limit):
            plan = await _execute_incomplete_session_startup_recovery_page(
                app,
                RecoveryPlanRequest(
                    selection=RecoveryPlanSelection(
                        session_ids=tuple(deferred_session_ids[start : start + item_limit]),
                        inactive_for_seconds=request.selection.inactive_for_seconds,
                    )
                ),
            )
            still_deferred.extend(_execution_owner_deferred_session_ids(plan))
        deferred_session_ids = still_deferred
    if deferred_session_ids:
        logger.warning(
            "Incomplete-session startup recovery left %d session(s) with live execution "
            "owners after %d retries; recover them explicitly once their owners stop.",
            len(deferred_session_ids),
            _STARTUP_EXECUTION_OWNER_RETRY_PASSES,
        )


async def _run_incomplete_session_startup_recovery(
    app: CayuApp,
    follow_up: _StartupRecoveryFollowUp,
) -> None:
    deferred_session_ids = list(follow_up.deferred_session_ids)
    if follow_up.continuation is not None:
        try:
            await _continue_incomplete_session_startup_recovery(
                app, follow_up.continuation, deferred_session_ids
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Failed to continue incomplete-session startup recovery.")
    if not deferred_session_ids:
        return
    try:
        await _retry_execution_owner_deferred_startup_recovery(
            app, follow_up.request, deferred_session_ids
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Failed to retry incomplete-session startup recovery after lease expiry.")


def _start_incomplete_session_startup_recovery(
    app: CayuApp,
    follow_up: _StartupRecoveryFollowUp | None,
) -> asyncio.Task[None] | None:
    if follow_up is None:
        return None
    return asyncio.create_task(
        _run_incomplete_session_startup_recovery(app, follow_up),
        name="cayu-incomplete-session-startup-recovery",
    )


async def _cancel_background_task(
    task: asyncio.Task[Any] | None,
) -> None:
    if task is None:
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


def _start_persisted_event_side_effect_recovery(
    app: CayuApp,
    status: EventSideEffectRecoveryLoop | None = None,
) -> asyncio.Task[None]:
    return asyncio.create_task(
        _recover_persisted_event_side_effects_forever(app, status),
        name="cayu-persisted-event-side-effect-recovery",
    )


def _start_storage_growth_report(app: CayuApp) -> asyncio.Task[None] | None:
    """Log one retention hint when the session store has grown without retention."""

    if not app.session_store.supports_storage_retention:
        return None

    async def report() -> None:
        from cayu.runtime.storage_retention import report_storage_growth

        try:
            await asyncio.wait_for(
                report_storage_growth(app.session_store, log=logger),
                timeout=_STORAGE_GROWTH_REPORT_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Session store growth inspection failed.", exc_info=True)

    return asyncio.create_task(report(), name="cayu-storage-growth-report")


async def _finish_stored_approvals(app: CayuApp) -> None:
    try:
        await app.finish_stored_approvals()
    except Exception:
        logger.exception("Finishing the stored decisions failed; the next start tries again.")


def _start_orphaned_session_reconciliation(
    app: CayuApp, lifecycle: ServerLifecycleConfig
) -> asyncio.Task[None] | None:
    """Run ``CayuApp.reconcile_orphaned_sessions`` at startup and every configured
    interval, if any, and finish stored decisions; shutdown cancels it."""

    interval = lifecycle.orphaned_session_reconcile_interval_seconds
    if interval is None:
        if not lifecycle.finish_stored_approvals:
            return None
        return asyncio.create_task(_finish_stored_approvals(app), name="cayu-stored-approvals")
    return asyncio.create_task(
        run_orphaned_session_reconciliation(
            app,
            asyncio.Event(),
            interval_seconds=interval,
            inactive_for_seconds=lifecycle.orphaned_session_inactive_after_seconds,
            finish_stored_approvals=lifecycle.finish_stored_approvals,
        ),
        name="cayu-orphaned-session-reconciliation",
    )


def _start_human_attention_repair(app: CayuApp) -> asyncio.Task[None] | None:
    """Run the repair loop of the human-attention handoff the application owns, if any."""

    handoff = app.human_attention_handoff
    if handoff is None:
        return None
    return asyncio.create_task(handoff.run(), name="cayu-human-attention-repair")


def _start_staged_grant_reconciliation(app: CayuApp) -> asyncio.Task[Any] | None:
    """Settle the staged grants a stopped process left, when the application hosts grants."""

    if app._tool_authorization_grant_hosting is None:
        return None
    from cayu.approvals.authorization_grant_hosting import (
        reconcile_hosted_tool_authorization_grants,
    )

    return asyncio.create_task(
        reconcile_hosted_tool_authorization_grants(app),
        name="cayu-staged-grant-reconciliation",
    )


def _start_registered_event_watchers(app: CayuApp) -> asyncio.Task[None] | None:
    """Run the watchers the application registered for this server's lifetime."""

    if not app.event_watchers:
        return None
    from cayu.observability.watchers import serve_event_watchers

    # Cancellation stops the loop; app.aclose() settles a delivery it left running.
    return asyncio.create_task(
        serve_event_watchers(app, asyncio.Event()), name="cayu-event-watchers"
    )


def _compose_interruption_drain_lifespan(
    server: Any,
    app: CayuApp,
    *,
    timeout_s: float,
    knowledge_publication_timeout_s: float,
    recovery_inactive_after_seconds: int,
    side_effect_startup_timeout_s: float,
    project_context: ResolvedProjectControlPlaneContext | None,
) -> None:
    side_effect_health = EventSideEffectRecoveryLoop(
        interval_seconds=_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_INTERVAL_SECONDS,
        batch_limit=_PERSISTED_EVENT_SIDE_EFFECT_RECOVERY_BATCH_SIZE,
    )
    server.state.cayu_event_side_effect_recovery = side_effect_health
    existing_lifespan = server.router.lifespan_context

    @asynccontextmanager
    async def lifespan(server_app):
        _require_open_app(app)
        async with existing_lifespan(server_app) as state:
            side_effect_recovery_task: asyncio.Task[None] | None = None
            attention_repair_task: asyncio.Task[None] | None = None
            event_watcher_task: asyncio.Task[None] | None = None
            try:
                # aclose() owns stopping them, within the shutdown deadline.
                await app.start_managed_settings(role="web")
                await app.start_model_slots()
                await _recover_persisted_event_side_effects_during_startup(
                    app,
                    timeout_s=side_effect_startup_timeout_s,
                    status=side_effect_health,
                )
                await app.resume_pending_interruption_cascades(
                    interrupting_inactive_for_seconds=recovery_inactive_after_seconds
                )
                side_effect_recovery_task = _start_persisted_event_side_effect_recovery(
                    app, side_effect_health
                )
                attention_repair_task = _start_human_attention_repair(app)
                event_watcher_task = _start_registered_event_watchers(app)
                async with cloud_inventory_lifespan(
                    app,
                    project_root=(
                        None
                        if project_context is None
                        else project_context.app_manifest_project_root
                    ),
                ):
                    yield state
            finally:
                try:
                    try:
                        await _cancel_background_task(event_watcher_task)
                        await _cancel_background_task(attention_repair_task)
                        await _cancel_background_task(side_effect_recovery_task)
                    finally:
                        await _shutdown_cayu_app(
                            app, timeout_s=timeout_s + knowledge_publication_timeout_s
                        )
                finally:
                    await _close_project_control_plane_context(project_context)

    server.router.lifespan_context = lifespan


async def _close_project_control_plane_context(
    context: ResolvedProjectControlPlaneContext | None,
) -> None:
    if context is not None:
        await context.owner.close()


def _normalize_api_base_url(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("api_base_url must not be blank.")
    if _is_absolute_url(stripped):
        return stripped.rstrip("/")
    return normalize_api_path(stripped, field_name="api_base_url")


def _environment_fork_controller_router(app: CayuApp, api_path: str) -> Any:
    """The fork-controller router for a controller the process environment enrolls.

    It is served at ``{api_path}/fork-controller`` with its own bearer
    authentication, never the operator's. ``None`` without that configuration.
    """

    from cayu.server.fork_controller import environment_fork_controller_router

    return environment_fork_controller_router(
        app, prefix=_join_public_paths(api_path, "fork-controller")
    )


def _environment_cloud_reporting_router(
    app: CayuApp,
    api_path: str,
    *,
    project_context: ResolvedProjectControlPlaneContext | None,
) -> Any:
    """The Cayu Cloud reader's router when the process environment names its token digests.

    It is served at ``{api_path}/cloud`` with its own bearer authentication,
    never the operator's. ``None`` without that configuration. Its schedule
    counts the eval runs waiting for the project's eval worker, when it has one.
    """

    from cayu.cloud_reporting import EvalRunScheduleSource
    from cayu.server.cloud_reporting import environment_cloud_reporting_router

    worker_keys = () if project_context is None else project_context.owner.worker_eval_target_keys
    eval_runs = (
        EvalRunScheduleSource(store=project_context.eval_store, target_keys=worker_keys)
        if project_context is not None and project_context.eval_store is not None and worker_keys
        else None
    )
    return environment_cloud_reporting_router(
        app, prefix=_join_public_paths(api_path, "cloud"), eval_runs=eval_runs
    )


def _join_public_paths(base: str, child: str) -> str:
    suffix = child.strip("/")
    if not suffix:
        return base
    return f"/{suffix}" if base == "/" else f"{base}/{suffix}"


def _is_absolute_url(value: str) -> bool:
    return "://" in value
