"""Reconnect error classification and durability for shared allocations kept across interrupts."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests._session_provenance import fixture_session_invocation
from tests.environments.test_durable_shared_allocations import (
    _Crash,
    _PlanThenSolve,
    _ReconnectingFactory,
    _records,
    _SandboxBinding,
    _World,
)
from tests.sandbox_broker.test_brokered_shared_allocation import _call, _done

from cayu import EventType, RunRequest
from cayu._application_environment_maintenance import _ForeignRecordFactory
from cayu.egress import (
    ApprovedEgressDestination,
    DockerEgressReconnectError,
    EgressReconnectNotFoundError,
    HttpEgressPolicy,
    InvalidEgressReconnectMetadataError,
    UnsupportedEgressReconnectError,
    VirtualEgressEnvironmentFactory,
)
from cayu.egress.aws_lambda_microvm_adapter import LambdaMicroVMEgressAdapter
from cayu.egress.proxy_exposure import VpcTaskProxyExposure
from cayu.environments import (
    AllocationSharingScope,
    BoundWorkspace,
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryOperation,
    EnvironmentFactoryReleaseAction,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentRebuildMismatch,
    EnvironmentRebuildRecord,
    EnvironmentSpec,
    SyncBinding,
    WorkspaceBinding,
)
from cayu.environments.aws_lambda_microvm import LambdaMicroVMEnvironmentFactory
from cayu.environments.deferred import (
    DeferredMaterialization,
    EnvironmentMaterializationError,
)
from cayu.runners import LocalRunner
from cayu.runners._sidecar_transport import (
    SidecarEndpointThrottled,
    SidecarEndpointTransientError,
    SidecarEndpointUnauthorized,
    SidecarLifecycleInProgress,
    SidecarOwnershipUnverified,
    SidecarProtocolError,
)
from cayu.runners.aws_lambda_microvm import (
    LambdaMicroVMAllocationTerminated,
    LambdaMicroVMEndpointThrottled,
    LambdaMicroVMEndpointTransientError,
    LambdaMicroVMEndpointUnauthorized,
    LambdaMicroVMError,
    LambdaMicroVMLifecycleInProgress,
    LambdaMicroVMOwnershipUnverified,
    LambdaMicroVMProtocolError,
)
from cayu.runtime._shared_allocation_records import (
    SHARED_ALLOCATIONS_CHECKPOINT_KEY,
    SharedAllocationRecords,
)
from cayu.runtime._shared_environment_allocations import (
    SharedEnvironmentAllocations,
    _is_retryable_reconnect_error,
    _SharedAllocationFactory,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionIdentity
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace


class _FakeBotocoreClientError(Exception):
    def __init__(self, code: str | None = None, *, status: int | None = None) -> None:
        super().__init__(code or f"http-{status}")
        response: dict[str, Any] = {}
        if code is not None:
            response["Error"] = {"Code": code, "Message": code}
        if status is not None:
            response["ResponseMetadata"] = {"HTTPStatusCode": status}
        self.response = response


class ConnectTimeoutError(Exception):
    pass


class ConnectionClosedError(Exception):
    pass


class EndpointConnectionError(Exception):
    pass


class ReadTimeoutError(Exception):
    pass


class ProxyConnectionError(Exception):
    pass


class _FlaggedError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class _PlainFactory(EnvironmentFactory):
    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        del request
        raise AssertionError("not called")


class _ConfigurableClassifierFactory(_PlainFactory):
    def __init__(self, classify: Callable[[EnvironmentFactoryRequest, BaseException], Any]) -> None:
        self._classify = classify

    def is_reconnect_error_retryable(
        self, request: EnvironmentFactoryRequest, error: BaseException
    ) -> bool | None:
        return self._classify(request, error)


def _http_status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://sandbox.example.invalid/reconnect")
    response = httpx.Response(status, request=request)
    return httpx.HTTPStatusError(f"HTTP {status}", request=request, response=response)


def _wrapped_cause(wrapper: BaseException, cause: BaseException) -> BaseException:
    wrapper.__cause__ = cause
    return wrapper


def _sample_request() -> EnvironmentFactoryRequest:
    return EnvironmentFactoryRequest(
        session_id="run-1.shared-aaaa",
        agent_name="worker",
        environment_name="sandbox",
        operation=EnvironmentFactoryOperation.RECONNECT,
        reconnect_metadata={"sandbox_id": "sb-1"},
    )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(TimeoutError("timed out"), id="timeout"),
        pytest.param(ConnectionResetError("reset by peer"), id="connection-reset"),
        pytest.param(SidecarEndpointTransientError("transient"), id="sidecar-transient"),
        pytest.param(SidecarEndpointThrottled("throttled"), id="sidecar-throttled"),
        pytest.param(SidecarLifecycleInProgress("suspending"), id="sidecar-lifecycle"),
        pytest.param(SidecarOwnershipUnverified("unverified"), id="sidecar-unverified"),
        pytest.param(SidecarEndpointUnauthorized("token expired"), id="sidecar-unauthorized"),
        pytest.param(httpx.ConnectTimeout("connect timeout"), id="httpx-timeout"),
        pytest.param(httpx.ConnectError("dns failure"), id="httpx-network"),
        pytest.param(httpx.RemoteProtocolError("incomplete chunk"), id="httpx-remote-protocol"),
        pytest.param(_http_status_error(408), id="httpx-408"),
        pytest.param(_http_status_error(425), id="httpx-425"),
        pytest.param(_http_status_error(429), id="httpx-429"),
        pytest.param(_http_status_error(500), id="httpx-500"),
        pytest.param(_http_status_error(503), id="httpx-503"),
        pytest.param(_FakeBotocoreClientError("InternalServerException"), id="boto-internal"),
        pytest.param(_FakeBotocoreClientError("ServiceUnavailableException"), id="boto-unavail"),
        pytest.param(_FakeBotocoreClientError("ThrottlingException"), id="boto-throttling"),
        pytest.param(_FakeBotocoreClientError("TooManyRequestsException"), id="boto-too-many"),
        pytest.param(_FakeBotocoreClientError("RequestTimeout"), id="boto-request-timeout"),
        pytest.param(_FakeBotocoreClientError("RequestTimeoutException"), id="boto-req-timeout-ex"),
        pytest.param(_FakeBotocoreClientError("SlowDown"), id="boto-slowdown"),
        pytest.param(_FakeBotocoreClientError("PriorRequestNotComplete"), id="boto-prior-req"),
        pytest.param(_FakeBotocoreClientError("UnknownError", status=502), id="boto-http-502"),
        pytest.param(ConnectTimeoutError("connect"), id="boto-connect-timeout"),
        pytest.param(ConnectionClosedError("closed"), id="boto-conn-closed"),
        pytest.param(EndpointConnectionError("endpoint"), id="boto-endpoint-conn"),
        pytest.param(ReadTimeoutError("read"), id="boto-read-timeout"),
        pytest.param(ProxyConnectionError("proxy"), id="boto-proxy-conn"),
        pytest.param(DockerEgressReconnectError("daemon_unavailable"), id="docker-daemon"),
        pytest.param(DockerEgressReconnectError("state_unavailable"), id="docker-state"),
        pytest.param(DockerEgressReconnectError("ownership_conflict"), id="docker-conflict"),
        pytest.param(DockerEgressReconnectError("ownership_uncertain"), id="docker-ownership"),
        pytest.param(DockerEgressReconnectError("control_server_unavailable"), id="docker-control"),
        pytest.param(_FlaggedError("provider busy", retryable=True), id="retryable-attr-true"),
        pytest.param(
            _wrapped_cause(
                EnvironmentMaterializationError("materialize failed", reason="connect"),
                TimeoutError("connect timeout"),
            ),
            id="materialization-error-wrapping-timeout",
        ),
        pytest.param(
            BaseExceptionGroup(
                "reconnect failed",
                [SidecarEndpointTransientError("503"), RuntimeError("cleanup failed")],
            ),
            id="group-wrapping-transient",
        ),
    ],
)
def test_default_retryable_reconnect_error_classification(error: BaseException) -> None:
    assert _is_retryable_reconnect_error(_PlainFactory(), _sample_request(), error) is True


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("sandbox missing"), id="plain-runtime-error"),
        pytest.param(FileNotFoundError("/sandbox/missing"), id="file-not-found"),
        pytest.param(EgressReconnectNotFoundError("gone"), id="egress-not-found"),
        pytest.param(_http_status_error(400), id="httpx-400"),
        pytest.param(_http_status_error(404), id="httpx-404"),
        pytest.param(
            _FakeBotocoreClientError("ResourceNotFoundException", status=404),
            id="boto-not-found",
        ),
        pytest.param(DockerEgressReconnectError("allocation_absent"), id="docker-absent"),
        pytest.param(DockerEgressReconnectError("disposed"), id="docker-disposed"),
        pytest.param(
            _wrapped_cause(
                _FlaggedError("explicitly permanent", retryable=False),
                TimeoutError("underlying timeout"),
            ),
            id="retryable-attr-false-overrides-cause",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed lasting and transient",
                [EgressReconnectNotFoundError("gone"), TimeoutError("cleanup timed out")],
            ),
            id="group-egress-not-found-plus-timeout",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed transient and lasting",
                [TimeoutError("cleanup timed out"), SidecarProtocolError("bad response")],
            ),
            id="group-timeout-plus-sidecar-protocol",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed invalid metadata and transient",
                [InvalidEgressReconnectMetadataError("stale"), ConnectionError("cleanup reset")],
            ),
            id="group-invalid-metadata-plus-connection",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed unsupported reconnect and transient",
                [UnsupportedEgressReconnectError("unsupported"), TimeoutError("cleanup")],
            ),
            id="group-unsupported-reconnect-plus-timeout",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed docker absent and transient",
                [DockerEgressReconnectError("allocation_absent"), TimeoutError("cleanup")],
            ),
            id="group-docker-absent-plus-timeout",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed http 404 and transient",
                [_http_status_error(404), TimeoutError("cleanup")],
            ),
            id="group-http-404-plus-timeout",
        ),
        pytest.param(
            BaseExceptionGroup(
                "mixed boto 404 and transient",
                [_FakeBotocoreClientError("ResourceNotFoundException", status=404), TimeoutError()],
            ),
            id="group-boto-404-plus-timeout",
        ),
        pytest.param(
            _wrapped_cause(
                EgressReconnectNotFoundError("gone"),
                TimeoutError("transient cause"),
            ),
            id="egress-not-found-with-transient-cause",
        ),
        pytest.param(
            _wrapped_cause(
                _http_status_error(404),
                ConnectionError("transient cause"),
            ),
            id="http-404-with-transient-cause",
        ),
        pytest.param(
            _wrapped_cause(
                DockerEgressReconnectError("allocation_absent"),
                TimeoutError("transient cause"),
            ),
            id="docker-absent-with-transient-cause",
        ),
        pytest.param(
            _wrapped_cause(
                _FakeBotocoreClientError("ResourceNotFoundException", status=404),
                TimeoutError("transient cause"),
            ),
            id="boto-404-with-transient-cause",
        ),
    ],
)
def test_default_non_retryable_reconnect_error_classification(error: BaseException) -> None:
    assert _is_retryable_reconnect_error(_PlainFactory(), _sample_request(), error) is False


def test_lambda_microvm_factory_and_egress_adapter_reconnect_classification() -> None:
    request = _sample_request()
    factory = LambdaMicroVMEnvironmentFactory(
        image_identifier="arn:aws:lambda:region:account:microvm-image:example",
        region_name="us-west-2",
    )
    adapter = LambdaMicroVMEgressAdapter(
        region_name="us-west-2",
        egress_network_connector_arn="arn:aws:lambda:region:account:network-connector:example",
        exposure=VpcTaskProxyExposure("10.0.1.20"),
    )
    egress_factory = VirtualEgressEnvironmentFactory(
        adapter=adapter,
        image="arn:aws:lambda:region:account:microvm-image:example",
        policies={
            "api": HttpEgressPolicy(
                name="api",
                allowed_hosts=["api.example.com"],
                allowed_endpoints=[("POST", "/v1/actions")],
            )
        },
        approved_destinations=[
            ApprovedEgressDestination(destination="api.example.com", policy_name="api")
        ],
    )

    retryable_cases: list[BaseException] = [
        LambdaMicroVMEndpointTransientError("transient"),
        LambdaMicroVMEndpointThrottled("throttled"),
        LambdaMicroVMLifecycleInProgress("suspending"),
        LambdaMicroVMOwnershipUnverified("unverified"),
        LambdaMicroVMEndpointUnauthorized("expired"),
        LambdaMicroVMError("A Lambda MicroVM attachment or its cleanup is still pending."),
        LambdaMicroVMError("Lambda MicroVM did not finish suspending within 10 seconds."),
        LambdaMicroVMError("Lambda MicroVM did not become ready within 10 seconds."),
        _wrapped_cause(
            LambdaMicroVMError("Lambda MicroVM did not become ready within 10 seconds: 503"),
            LambdaMicroVMEndpointTransientError("503"),
        ),
        _FakeBotocoreClientError("ServiceUnavailableException"),
    ]
    permanent_cases: list[BaseException] = [
        LambdaMicroVMProtocolError("wrong microvm id"),
        LambdaMicroVMAllocationTerminated(
            "already terminated", microvm_id="vm-1", state="TERMINATED"
        ),
        LambdaMicroVMError("Cannot attach to Lambda MicroVM in state FAILED."),
        LambdaMicroVMError("Cannot attach to Lambda MicroVM in state TERMINATED."),
        LambdaMicroVMError("Cannot resume Lambda MicroVM in state TERMINATED."),
        LambdaMicroVMError("Lambda MicroVM entered unexpected state FAILED."),
        BaseExceptionGroup(
            "Lambda MicroVM attachment failed.",
            [
                LambdaMicroVMError("Cannot resume Lambda MicroVM in state FAILED."),
                TimeoutError("cleanup timed out"),
            ],
        ),
        BaseExceptionGroup(
            "Lambda MicroVM attachment failed.",
            [
                LambdaMicroVMError("Lambda MicroVM entered unexpected state TERMINATED."),
                TimeoutError("cleanup timed out"),
            ],
        ),
        _wrapped_cause(
            LambdaMicroVMError("Lambda MicroVM did not become ready within 10 seconds: proto"),
            LambdaMicroVMProtocolError("bad protocol"),
        ),
        BaseExceptionGroup(
            "Lambda MicroVM attachment failed.",
            [LambdaMicroVMProtocolError("wrong id"), TimeoutError("cleanup timed out")],
        ),
        RuntimeError("unknown lasting error"),
    ]

    for candidate in (factory, egress_factory):
        for err in retryable_cases:
            assert _is_retryable_reconnect_error(candidate, request, err) is True, repr(err)
        for err in permanent_cases:
            assert _is_retryable_reconnect_error(candidate, request, err) is False, repr(err)


def _make_session(
    session_id: str,
    *,
    agent_name: str = "worker",
    parent_session_id: str | None = None,
    provider_name: str = "scripted",
    metadata: dict[str, Any] | None = None,
) -> Session:
    return Session(
        id=session_id,
        agent_name=agent_name,
        parent_session_id=parent_session_id,
        status=SessionStatus.RUNNING,
        provider_name=provider_name,
        model="scripted-model",
        invocation=fixture_session_invocation(session_id, parent_session_id=parent_session_id),
        metadata=metadata or {},
    )


def test_custom_factory_hook_overrides_and_falls_back_safely() -> None:
    request = _sample_request()
    always_true = _ConfigurableClassifierFactory(lambda req, err: True)
    always_false = _ConfigurableClassifierFactory(lambda req, err: False)
    returns_none = _ConfigurableClassifierFactory(lambda req, err: None)
    raises_error = _ConfigurableClassifierFactory(
        lambda req, err: (_ for _ in ()).throw(RuntimeError("classifier broke"))
    )

    assert _is_retryable_reconnect_error(always_true, request, RuntimeError("custom")) is True
    assert _is_retryable_reconnect_error(always_false, request, TimeoutError("custom")) is False
    assert _is_retryable_reconnect_error(returns_none, request, TimeoutError("default")) is True
    assert _is_retryable_reconnect_error(returns_none, request, RuntimeError("default")) is False
    assert _is_retryable_reconnect_error(raises_error, request, TimeoutError("fallback")) is True
    assert _is_retryable_reconnect_error(raises_error, request, RuntimeError("fallback")) is False

    # A factory override returning True on a nested node wins over a built-in lasting default
    # for that same node.
    nested_override = _ConfigurableClassifierFactory(
        lambda req, err: True if isinstance(err, DockerEgressReconnectError) else None
    )
    wrapped_lasting = _wrapped_cause(
        EnvironmentMaterializationError("materialize failed", reason="reconnect"),
        DockerEgressReconnectError("allocation_absent"),
    )
    assert _is_retryable_reconnect_error(nested_override, request, wrapped_lasting) is True

    # _SharedAllocationFactory forwards is_reconnect_error_retryable to its inner factory.
    store = InMemorySessionStore()
    registry = SharedEnvironmentAllocations(session_store=store)
    registry.bind_factory_lookup(lambda name: always_true)
    session = _make_session("s-1")
    shared_factory = _SharedAllocationFactory(
        registry,
        always_true,
        session=session,
        environment_name="sandbox",
        scope=AllocationSharingScope.PARENT,
    )
    assert shared_factory.is_reconnect_error_retryable(request, RuntimeError("x")) is True

    # _ForeignRecordFactory treats EnvironmentRebuildMismatch as retryable so another process
    # without the environment never replaces or orphans a kept allocation.
    foreign = _ForeignRecordFactory(
        _PlainFactory(),
        EnvironmentRebuildRecord(kind="example", payload={}),
        session_id="s-1",
        environment_name="sandbox",
    )
    assert (
        _is_retryable_reconnect_error(
            foreign, request, EnvironmentRebuildMismatch("s-1", "sandbox")
        )
        is True
    )


@dataclass
class _KeptSandboxState:
    next_id: int = 0
    sandboxes: dict[str, dict[str, Any]] = field(default_factory=dict)
    created: list[str] = field(default_factory=list)
    reconnected: list[str] = field(default_factory=list)
    preserved: list[str] = field(default_factory=list)
    discarded: list[str] = field(default_factory=list)
    reconnect_error: Callable[[], BaseException | None] = lambda: None
    bind_error: Callable[[], BaseException | None] = lambda: None
    disposed_ids: set[str] = field(default_factory=set)
    disposal_checks: int = 0
    dispose_on_interrupt: bool = False
    deferred: bool = False
    classifier: Callable[[EnvironmentFactoryRequest, BaseException], bool | None] | None = None


class _KeptSandboxBinding(WorkspaceBinding):
    def __init__(self, state: _KeptSandboxState, sandbox_id: str) -> None:
        self._state = state
        self._sandbox_id = sandbox_id

    async def bind(
        self,
        workspace,
        runner,
        *,
        session_id: str,
        agent_name: str | None = None,
        environment_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BoundWorkspace:
        del agent_name, environment_name
        return BoundWorkspace(
            workspace=workspace,
            source_workspace=workspace,
            runner=runner,
            path="/workspace",
            metadata={"sandbox_id": self._sandbox_id, "session_id": session_id, **(metadata or {})},
        )

    async def finalize(
        self,
        bound: BoundWorkspace,
        *,
        outcome: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        del bound, metadata
        if outcome != "interrupted" or self._state.dispose_on_interrupt:
            self._state.sandboxes.pop(self._sandbox_id, None)
        return None

    def _completion_finalization_recovery_state(self, bound: BoundWorkspace) -> dict[str, Any]:
        del bound
        return {"sandbox_id": self._sandbox_id}

    async def _recover_completion_finalization(
        self,
        workspace,
        runner,
        *,
        session_id: str,
        agent_name: str | None,
        environment_name: str | None,
        recovery_state: dict[str, Any],
    ) -> BoundWorkspace:
        del agent_name, environment_name
        err = self._state.bind_error()
        if err is not None:
            raise err
        return BoundWorkspace(
            workspace=workspace,
            source_workspace=workspace,
            runner=runner,
            path="/workspace",
            metadata={"sandbox_id": recovery_state["sandbox_id"], "session_id": session_id},
        )


class _KeptSandboxFactory(EnvironmentFactory):
    def __init__(self, state: _KeptSandboxState, root: Path) -> None:
        self._state = state
        self._root = root

    @property
    def secret_resolution_scope(self):
        return "static"

    @property
    def deferred_materialization(self) -> bool:
        return self._state.deferred

    def is_reconnect_error_retryable(
        self, request: EnvironmentFactoryRequest, error: BaseException
    ) -> bool | None:
        if self._state.classifier is not None:
            return self._state.classifier(request, error)
        return None

    async def is_allocation_disposed(self, request: EnvironmentFactoryRequest) -> bool:
        self._state.disposal_checks += 1
        sandbox_id = request.reconnect_metadata.get("sandbox_id")
        return sandbox_id in self._state.disposed_ids

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        if request.operation is EnvironmentFactoryOperation.RECONNECT:
            sandbox_id = str(request.reconnect_metadata["sandbox_id"])
            if not self._state.deferred:
                err = self._state.reconnect_error()
                if err is not None:
                    raise err
                if sandbox_id not in self._state.sandboxes:
                    raise FileNotFoundError(f"sandbox {sandbox_id} is gone")
                self._state.reconnected.append(sandbox_id)
        else:
            self._state.next_id += 1
            sandbox_id = f"sb-{self._state.next_id}"
            self._state.sandboxes[sandbox_id] = {"marker": f"work-{sandbox_id}"}
            self._state.created.append(sandbox_id)

        workspace_dir = self._root / sandbox_id
        workspace_dir.mkdir(parents=True, exist_ok=True)
        workspace = LocalWorkspace(workspace_dir)

        async def release(action: EnvironmentFactoryReleaseAction) -> None:
            if action is EnvironmentFactoryReleaseAction.PRESERVE:
                self._state.preserved.append(sandbox_id)
            else:
                self._state.discarded.append(sandbox_id)
                self._state.sandboxes.pop(sandbox_id, None)

        if self._state.deferred:
            inner_binding = _KeptSandboxBinding(self._state, sandbox_id)

            async def materialize(mode: str):
                if mode == "recover":
                    err = self._state.reconnect_error()
                    if err is not None:
                        raise EnvironmentMaterializationError(
                            "deferred reconnect failed", reason="reconnect"
                        ) from err
                    if sandbox_id not in self._state.sandboxes:
                        raise EnvironmentMaterializationError(
                            "deferred sandbox gone", reason="missing"
                        ) from FileNotFoundError(sandbox_id)
                    self._state.reconnected.append(sandbox_id)
                return LocalRunner(workspace_dir), inner_binding

            materialization = DeferredMaterialization(
                materialize,
                default_cwd=str(workspace_dir),
                placeholder_workspace=lambda _runner: workspace,
            )
            env = Environment(
                EnvironmentSpec(name=request.environment_name),
                workspace=workspace,
                runner=materialization.runner,
                binding=materialization.binding,
            )
        else:
            env = Environment(
                EnvironmentSpec(name=request.environment_name),
                workspace=workspace,
                runner=LocalRunner(workspace_dir),
                binding=_KeptSandboxBinding(self._state, sandbox_id),
            )
        return EnvironmentFactoryResult(
            environment=env,
            metadata={"sandbox_id": sandbox_id},
            reconnect_metadata={"sandbox_id": sandbox_id},
            release=release,
        )


async def _open_store(backend: str, tmp_path: Path, postgres_dsn: str | None):
    if backend == "memory":
        return InMemorySessionStore(), (lambda: asyncio.sleep(0))
    if backend == "sqlite":
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        return store, store.close
    assert backend == "postgres" and postgres_dsn is not None
    from tests.core.postgres_contention_support import drop_cayu_tables

    from cayu.storage.postgres import PostgresSessionStore

    await drop_cayu_tables(postgres_dsn)
    store = PostgresSessionStore(
        postgres_dsn,
        min_size=1,
        max_size=4,
        schema_mode=SchemaMode.CREATE,
    )
    return store, store.close


async def _noop_fence() -> None:
    return None


def _make_allocations(
    store,
    factory: EnvironmentFactory,
    *,
    process_local: bool = False,
) -> SharedEnvironmentAllocations:
    allocations = SharedEnvironmentAllocations(session_store=store)
    allocations.bind_durable_records(store, process_local_store=lambda: process_local)
    allocations.bind_factory_lookup(lambda name: factory if name == "sandbox" else None)
    allocations.set_default_scope("sandbox", AllocationSharingScope.PARENT)
    return allocations


async def _prepare_kept_allocation(
    store,
    factory: EnvironmentFactory,
    owner_id: str,
    *,
    process_local: bool = False,
) -> tuple[SharedEnvironmentAllocations, Session]:
    await store.create(
        RunRequest(
            agent_name="workflow",
            session_id=owner_id,
            messages=[],
            metadata={"cayu.workflow": "kept-reconnect-test"},
        ),
        identity=SessionIdentity(provider_name="cayu.workflow", model="scripted-model"),
    )
    child = await store.create(
        RunRequest(
            agent_name="worker",
            session_id=f"{owner_id}.step-1",
            parent_session_id=owner_id,
            messages=[],
        ),
        identity=SessionIdentity(provider_name="scripted", model="scripted-model"),
    )
    allocations = _make_allocations(store, factory, process_local=process_local)
    allocations.open_owner(owner_id, attempt_id="attempt-1", fence=_noop_fence)
    req = EnvironmentFactoryRequest(
        session_id=child.id,
        agent_name="worker",
        environment_name="sandbox",
    )
    wrapped = allocations.attachment_factory(factory, session=child, environment_name="sandbox")
    assert wrapped is not None
    result = await wrapped.create(req)
    assert result.release is not None
    await result.release(EnvironmentFactoryReleaseAction.PRESERVE)
    await allocations.end_owner(owner_id, outcome="interrupted")
    return allocations, child


async def _attempt_resume(
    store,
    factory: EnvironmentFactory,
    owner_id: str,
    child: Session,
    attempt_id: str,
    *,
    process_local: bool = False,
) -> EnvironmentFactoryResult:
    allocations = _make_allocations(store, factory, process_local=process_local)
    allocations.open_owner(owner_id, attempt_id=attempt_id, fence=_noop_fence)
    wrapped = allocations.attachment_factory(factory, session=child, environment_name="sandbox")
    assert wrapped is not None
    return await wrapped.create(
        EnvironmentFactoryRequest(
            session_id=child.id,
            agent_name="worker",
            environment_name="sandbox",
        )
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_kept_allocation_transient_reconnect_and_post_reconnect_store_failure_across_stores(
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Memory, SQLite and PostgreSQL all preserve kept_for_resume on transient or store failures."""

    postgres_dsn = request.getfixturevalue("postgres_dsn") if backend == "postgres" else None

    async def scenario() -> None:
        store, close = await _open_store(backend, tmp_path, postgres_dsn)
        try:
            state = _KeptSandboxState()
            factory = _KeptSandboxFactory(state, tmp_path / "sandboxes")
            _, child = await _prepare_kept_allocation(store, factory, f"run-{backend}")
            assert state.created == ["sb-1"]
            before = await store.load_checkpoint(f"run-{backend}") or {}
            before_raw = before[SHARED_ALLOCATIONS_CHECKPOINT_KEY]
            (kept_before,) = before_raw["records"].values()
            assert kept_before["kept_for_resume"] is True
            assert before_raw.get("orphans", {}) == {}

            # 1. Transient provider failure during reconnect: refused, kept intact for retry.
            state.reconnect_error = lambda: TimeoutError("provider briefly unreachable")
            with pytest.raises(TimeoutError):
                await _attempt_resume(store, factory, f"run-{backend}", child, "attempt-2")
            assert state.created == ["sb-1"]
            after_transient = await store.load_checkpoint(f"run-{backend}") or {}
            after_transient_raw = after_transient[SHARED_ALLOCATIONS_CHECKPOINT_KEY]
            (kept_after_transient,) = after_transient_raw["records"].values()
            assert kept_after_transient["kept_for_resume"] is True
            assert (
                kept_after_transient["allocation_session_id"]
                == kept_before["allocation_session_id"]
            )
            assert after_transient_raw.get("orphans", {}) == {}

            # 2. Crash/failure between successful reconnect and checkpoint update:
            #    PRESERVE is called, record stays kept_for_resume=True, no orphan.
            state.reconnect_error = lambda: None
            original_update = SharedAllocationRecords.update
            fail_once = [True]

            async def interrupt_update(self, record_id, current, **changes):
                if fail_once[0] and changes.get("kept_for_resume") is False:
                    fail_once[0] = False
                    raise RuntimeError("process lost before checkpoint update")
                return await original_update(self, record_id, current, **changes)

            monkeypatch.setattr(SharedAllocationRecords, "update", interrupt_update)
            with pytest.raises(RuntimeError, match="process lost before checkpoint update"):
                await _attempt_resume(store, factory, f"run-{backend}", child, "attempt-3")
            assert state.created == ["sb-1"]
            assert state.preserved == ["sb-1"]
            after_store_fail = await store.load_checkpoint(f"run-{backend}") or {}
            after_store_raw = after_store_fail[SHARED_ALLOCATIONS_CHECKPOINT_KEY]
            (kept_after_store,) = after_store_raw["records"].values()
            assert kept_after_store["kept_for_resume"] is True
            assert after_store_raw.get("orphans", {}) == {}

            # 3. Retry after recovery reconnects to the SAME sandbox and clears kept_for_resume.
            result = await _attempt_resume(store, factory, f"run-{backend}", child, "attempt-4")
            assert result.metadata["sandbox_id"] == "sb-1"
            assert state.created == ["sb-1"]
            assert state.reconnected == ["sb-1", "sb-1"]
            after_resume = await store.load_checkpoint(f"run-{backend}") or {}
            (live_record,) = after_resume[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["records"].values()
            assert "kept_for_resume" not in live_record
            assert after_resume[SHARED_ALLOCATIONS_CHECKPOINT_KEY].get("orphans", {}) == {}
        finally:
            await close()

    asyncio.run(scenario())


def test_deferred_materialization_transient_vs_lasting_reconnect_errors(tmp_path: Path) -> None:
    """Deferred bindings classify wrapped materialization reconnect errors identically."""

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        try:
            # Case A: transient materialization error preserves kept_for_resume and calls PRESERVE.
            state = _KeptSandboxState(deferred=True)
            factory = _KeptSandboxFactory(state, tmp_path / "deferred-a")
            _, child = await _prepare_kept_allocation(store, factory, "run-deferred-transient")
            state.reconnect_error = lambda: ConnectionError("daemon socket busy")
            with pytest.raises(EnvironmentMaterializationError):
                await _attempt_resume(store, factory, "run-deferred-transient", child, "attempt-2")
            assert state.created == ["sb-1"]
            assert state.preserved == ["sb-1"]
            cp = await store.load_checkpoint("run-deferred-transient") or {}
            (kept,) = cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["records"].values()
            assert kept["kept_for_resume"] is True
            assert cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY].get("orphans", {}) == {}

            state.reconnect_error = lambda: None
            resumed = await _attempt_resume(
                store, factory, "run-deferred-transient", child, "attempt-3"
            )
            assert resumed.metadata["sandbox_id"] == "sb-1"
            assert state.created == ["sb-1"]

            # Case B: lasting materialization error (sandbox gone without disposal proof) replaces.
            state_b = _KeptSandboxState(deferred=True, dispose_on_interrupt=True)
            factory_b = _KeptSandboxFactory(state_b, tmp_path / "deferred-b")
            _, child_b = await _prepare_kept_allocation(store, factory_b, "run-deferred-lasting")
            replaced = await _attempt_resume(
                store, factory_b, "run-deferred-lasting", child_b, "attempt-2"
            )
            assert replaced.metadata["sandbox_id"] == "sb-2"
            assert state_b.created == ["sb-1", "sb-2"]
            assert state_b.preserved == ["sb-1"]
            cp_b = await store.load_checkpoint("run-deferred-lasting") or {}
            assert len(cp_b[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["orphans"]) == 1

            # Case C: materialization succeeds, then the inner binding recovery raises a plain
            # RuntimeError (for example, workspace claim store unavailable) -> must PRESERVE and
            # keep the live sandbox instead of orphaning it.
            state_c = _KeptSandboxState(deferred=True)
            factory_c = _KeptSandboxFactory(state_c, tmp_path / "deferred-c")
            _, child_c = await _prepare_kept_allocation(store, factory_c, "run-deferred-bind-fail")
            state_c.bind_error = lambda: RuntimeError("claim store unavailable")
            with pytest.raises(RuntimeError, match="claim store unavailable"):
                await _attempt_resume(
                    store, factory_c, "run-deferred-bind-fail", child_c, "attempt-2"
                )
            assert state_c.created == ["sb-1"]
            assert state_c.reconnected == ["sb-1"]
            assert state_c.preserved == ["sb-1"]
            cp_c = await store.load_checkpoint("run-deferred-bind-fail") or {}
            (kept_c,) = cp_c[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["records"].values()
            assert kept_c["kept_for_resume"] is True
            assert cp_c[SHARED_ALLOCATIONS_CHECKPOINT_KEY].get("orphans", {}) == {}

            state_c.bind_error = lambda: None
            resumed_c = await _attempt_resume(
                store, factory_c, "run-deferred-bind-fail", child_c, "attempt-3"
            )
            assert resumed_c.metadata["sandbox_id"] == "sb-1"
            assert state_c.created == ["sb-1"]
            assert state_c.reconnected == ["sb-1", "sb-1"]
        finally:
            await store.close()

    asyncio.run(scenario())


def test_non_deferred_post_reconnect_bind_failure_preserves_and_never_orphans(
    tmp_path: Path,
) -> None:
    """Once a non-deferred factory reconnected, a bind failure never orphans the live sandbox."""

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        try:
            state = _KeptSandboxState()
            factory = _KeptSandboxFactory(state, tmp_path / "sandboxes")
            _, child = await _prepare_kept_allocation(store, factory, "run-bind-fail")
            state.bind_error = lambda: RuntimeError("workspace claim store temporarily unavailable")
            with pytest.raises(RuntimeError, match="workspace claim store"):
                await _attempt_resume(store, factory, "run-bind-fail", child, "attempt-2")
            assert state.created == ["sb-1"]
            assert state.preserved == ["sb-1"]
            cp = await store.load_checkpoint("run-bind-fail") or {}
            (kept,) = cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["records"].values()
            assert kept["kept_for_resume"] is True
            assert cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY].get("orphans", {}) == {}

            state.bind_error = lambda: None
            resumed = await _attempt_resume(store, factory, "run-bind-fail", child, "attempt-3")
            assert resumed.metadata["sandbox_id"] == "sb-1"
            assert state.created == ["sb-1"]
        finally:
            await store.close()

    asyncio.run(scenario())


def test_custom_factory_classifier_controls_kept_allocation_replacement(tmp_path: Path) -> None:
    """Custom is_reconnect_error_retryable(True/False) overrides built-in rules on kept records."""

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        try:
            # Override returns True for plain RuntimeError -> keeps sandbox for retry.
            state_keep = _KeptSandboxState(classifier=lambda req, err: True)
            factory_keep = _KeptSandboxFactory(state_keep, tmp_path / "keep")
            _, child_keep = await _prepare_kept_allocation(store, factory_keep, "run-keep")
            state_keep.reconnect_error = lambda: RuntimeError("provider specific transient")
            with pytest.raises(RuntimeError, match="provider specific transient"):
                await _attempt_resume(store, factory_keep, "run-keep", child_keep, "attempt-2")
            assert state_keep.created == ["sb-1"]
            state_keep.reconnect_error = lambda: None
            resumed = await _attempt_resume(
                store, factory_keep, "run-keep", child_keep, "attempt-3"
            )
            assert resumed.metadata["sandbox_id"] == "sb-1"

            # Override returns False for TimeoutError -> replaces and orphans kept sandbox.
            state_replace = _KeptSandboxState(classifier=lambda req, err: False)
            factory_replace = _KeptSandboxFactory(state_replace, tmp_path / "replace")
            _, child_replace = await _prepare_kept_allocation(store, factory_replace, "run-replace")
            state_replace.reconnect_error = lambda: TimeoutError("treated as lasting by factory")
            replaced = await _attempt_resume(
                store, factory_replace, "run-replace", child_replace, "attempt-2"
            )
            assert replaced.metadata["sandbox_id"] == "sb-2"
            assert state_replace.created == ["sb-1", "sb-2"]
            cp = await store.load_checkpoint("run-replace") or {}
            assert len(cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["orphans"]) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_disposed_by_binding_without_disposal_proof_is_still_replaced(tmp_path: Path) -> None:
    """A binding that disposed of its sandbox on interrupt without disposal proof is replaced."""

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        try:
            state = _KeptSandboxState(dispose_on_interrupt=True)
            factory = _KeptSandboxFactory(state, tmp_path / "disposed-by-binding")
            _, child = await _prepare_kept_allocation(store, factory, "run-disposed-binding")
            # The binding deleted the sandbox on interrupt, without reporting disposal proof.
            assert state.sandboxes == {}
            replaced = await _attempt_resume(
                store, factory, "run-disposed-binding", child, "attempt-2"
            )
            assert replaced.metadata["sandbox_id"] == "sb-2"
            assert state.created == ["sb-1", "sb-2"]
            cp = await store.load_checkpoint("run-disposed-binding") or {}
            assert len(cp[SHARED_ALLOCATIONS_CHECKPOINT_KEY]["orphans"]) == 1
        finally:
            await store.close()

    asyncio.run(scenario())


def test_workspace_claim_is_preserved_across_retryable_reconnect_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient reconnect error on a kept synced sandbox preserves both record and claim."""

    class _SuspendingBinding(_SandboxBinding):
        kept: dict[str, Any] | None = None

        async def finalize(self, bound, *, outcome=None, metadata=None):
            if outcome != "interrupted":
                return await super().finalize(bound, outcome=outcome, metadata=metadata)
            self.kept = self._completion_finalization_recovery_state(bound)
            return await SyncBinding.finalize(self, bound, outcome=outcome, metadata=metadata)

        def _completion_finalization_recovery_state(self, bound):
            return self.kept or super()._completion_finalization_recovery_state(bound)

    outage = [False]

    class _FlakySuspendingFactory(_ReconnectingFactory):
        async def create(self, request):
            if outage[0] and request.operation is EnvironmentFactoryOperation.RECONNECT:
                raise ConnectionError("storage backend temporarily unreachable")
            result = await super().create(request)
            result.environment.binding.__class__ = _SuspendingBinding
            return result

    world = _World(tmp_path, factory_type=_FlakySuspendingFactory)

    async def scenario():
        try:
            first = world.app(_call("write_plan"), _done())
            with pytest.raises(_Crash):
                async for _ in _PlanThenSolve(first, crash_after_plan=True).run("run-claim-retry"):
                    pass
            await first._environment_lifecycle.shared_allocations.end_owner(
                "run-claim-retry", outcome="interrupted"
            )
            kept_before = await _records(first, "run-claim-retry")
            claims_before = await first._runtime_session_store._load_workspace_claims(
                "run-claim-retry"
            )

            outage[0] = True
            failing = world.app(_call("solve"), _done())
            with pytest.raises(Exception):
                async for _ in _PlanThenSolve(failing).run("run-claim-retry"):
                    pass
            kept_after = await _records(failing, "run-claim-retry")
            claims_after = await failing._runtime_session_store._load_workspace_claims(
                "run-claim-retry"
            )

            outage[0] = False
            resumed = world.app(_call("solve"), _done())
            events = [event async for event in _PlanThenSolve(resumed).run("run-claim-retry")]
            return kept_before, kept_after, claims_before, claims_after, events
        finally:
            await world.close()

    kept_before, kept_after, claims_before, claims_after, events = asyncio.run(scenario())
    (record_before,) = kept_before["records"].values()
    (record_after,) = kept_after["records"].values()
    assert record_before["kept_for_resume"] is True
    assert record_after["kept_for_resume"] is True
    assert record_after["allocation_session_id"] == record_before["allocation_session_id"]
    assert kept_after.get("orphans", {}) == {}
    assert claims_after == claims_before and len(claims_after) == 1
    assert events[-1].type == EventType.WORKFLOW_COMPLETED
    # Only one sandbox was ever created: the retry reconnected to the kept sandbox.
    creates = [
        req
        for req in world.sandboxes.requests
        if req.operation is EnvironmentFactoryOperation.CREATE
    ]
    assert len(creates) == 1


def test_non_result_from_reconnect_raises_type_error_instead_of_attribute_error(
    tmp_path: Path,
) -> None:
    """Validating factory.create(RECONNECT) before assigning result avoids AttributeError."""

    class _BrokenReconnectFactory(_KeptSandboxFactory):
        def __init__(self, state: _KeptSandboxState, root: Path) -> None:
            super().__init__(state, root)
            self.break_all = False

        async def create(self, request: EnvironmentFactoryRequest) -> Any:
            if request.operation is EnvironmentFactoryOperation.RECONNECT or self.break_all:
                return "not-an-environment-factory-result"
            return await super().create(request)

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db", schema_mode=SchemaMode.CREATE)
        try:
            # 1. Non-kept live record (after crash): must raise TypeError, not AttributeError.
            state_live = _KeptSandboxState()
            factory_live = _BrokenReconnectFactory(state_live, tmp_path / "live")
            await store.create(
                RunRequest(
                    agent_name="workflow",
                    session_id="run-invalid-live",
                    messages=[],
                    metadata={"cayu.workflow": "invalid-result-test"},
                ),
                identity=SessionIdentity(provider_name="cayu.workflow", model="scripted-model"),
            )
            child_live = await store.create(
                RunRequest(
                    agent_name="worker",
                    session_id="run-invalid-live.step-1",
                    parent_session_id="run-invalid-live",
                    messages=[],
                ),
                identity=SessionIdentity(provider_name="scripted", model="scripted-model"),
            )
            allocations = _make_allocations(store, factory_live)
            allocations.open_owner("run-invalid-live", attempt_id="attempt-1", fence=_noop_fence)
            wrapped = allocations.attachment_factory(
                factory_live, session=child_live, environment_name="sandbox"
            )
            assert wrapped is not None
            await wrapped.create(
                EnvironmentFactoryRequest(
                    session_id=child_live.id,
                    agent_name="worker",
                    environment_name="sandbox",
                )
            )
            with pytest.raises(TypeError, match="EnvironmentFactoryResult"):
                await _attempt_resume(
                    store, factory_live, "run-invalid-live", child_live, "attempt-2"
                )

            # 2. Kept-for-resume record: must also raise TypeError, not AttributeError.
            state_kept = _KeptSandboxState()
            factory_kept = _BrokenReconnectFactory(state_kept, tmp_path / "kept")
            _, child_kept = await _prepare_kept_allocation(store, factory_kept, "run-invalid-kept")
            factory_kept.break_all = True
            with pytest.raises(TypeError, match="EnvironmentFactoryResult"):
                await _attempt_resume(
                    store, factory_kept, "run-invalid-kept", child_kept, "attempt-2"
                )
        finally:
            await store.close()

    asyncio.run(scenario())
