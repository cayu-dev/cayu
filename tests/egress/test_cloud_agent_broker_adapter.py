"""Virtual egress in Cayu Cloud sandboxes whose connections Cloud hands to this process.

Cloud's API is the in-memory broker with ``agent_broker`` egress, and its sandbox proxy
and upstream entry are ``tests.egress.agent_broker_cloud``, both written from the
contract. The in-sandbox preflight needs Cloud's sandbox network, so it is replaced by
the sandbox side of the same check: a CONNECT through Cloud's proxy to the listener and
TLS that trusts only the session CA. Loopback stands in for the pod's address.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.core.test_environment_allocation_recovery import _create_session, _resolve
from tests.egress.agent_broker_cloud import (
    CA_PATH,
    ORIGIN_HOST,
    ORIGIN_PINNED_ADDRESS,
    AgentBrokerCloud,
    FakeOrigin,
    FakeUpstreamEntry,
    sandbox_request,
    upstream_credential,
)

import cayu.egress.agent_broker as agent_broker_module
import cayu.egress.cloud_agent_broker_adapter as adapter_module
from cayu.egress import (
    AgentBrokerUpstreamTransport,
    ApprovedEgressDestination,
    CloudAgentBrokerEgressAdapter,
    HttpEgressPolicy,
    HttpxUpstream,
    TransparentEgressBroker,
    UnsupportedEgressError,
    VirtualCredentialRegistry,
    VirtualEgressEnvironmentFactory,
    VirtualEgressRunnerRequest,
)
from cayu.environments import EnvironmentFactoryOperation
from cayu.sandbox_broker import (
    BrokeredSandboxRunner,
    SandboxAllocationFailedError,
    SandboxBrokerSettings,
)
from cayu.sessions import InMemorySessionStore

REQUEST = f"GET /sdk/index.json HTTP/1.1\r\nHost: {ORIGIN_HOST}\r\n\r\n".encode()
_real_non_public_ipv4 = agent_broker_module.non_public_ipv4


@pytest.fixture(autouse=True)
def _loopback_pod_and_sandbox_side_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(value: object) -> str:
        return "127.0.0.1" if value == "127.0.0.1" else _real_non_public_ipv4(value)

    async def preflight(runner: Any, request: Any, **_kwargs: Any) -> datetime:
        cloud: AgentBrokerCloud = _CLOUDS[-1]
        listener = cloud.listeners[runner.sandbox.id]
        connected, _answer = await sandbox_request(
            listener["host"],
            listener["port"],
            ca_pem=listener["ca_certificate"],
            token=listener["token"],
            upstream=cloud.upstream,
            request=b"HEAD / HTTP/1.1\r\nHost: "
            + request.egress_destinations[0].encode()
            + b"\r\n\r\n",
            destination=request.egress_destinations[0],
        )
        if not connected.startswith(b"HTTP/1.1 200 "):
            raise UnsupportedEgressError("the sandbox's CONNECT didn't reach the broker")
        return datetime.now(UTC)

    monkeypatch.setattr(agent_broker_module, "non_public_ipv4", check)
    monkeypatch.setattr(adapter_module, "run_enforcement_preflight", preflight)
    _CLOUDS.clear()


_CLOUDS: list[AgentBrokerCloud] = []


async def _resolve_origin(host: str, port: int) -> Sequence[str]:
    del host, port
    return (ORIGIN_PINNED_ADDRESS,)


def _policies() -> dict[str, HttpEgressPolicy]:
    return {
        "docs": HttpEgressPolicy(
            name="docs", allowed_hosts=[ORIGIN_HOST], allowed_endpoints=[("GET", "/sdk/index.json")]
        )
    }


def _upstream(origin: FakeOrigin) -> HttpxUpstream:
    return HttpxUpstream(
        transport=AgentBrokerUpstreamTransport(ssl_context=origin.trust()),
        destination_resolver=_resolve_origin,
    )


def _broker(upstream: Any) -> TransparentEgressBroker:
    return TransparentEgressBroker(
        registry=VirtualCredentialRegistry(),
        policies=_policies(),
        approved_destinations=[
            ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
        ],
        upstream=upstream,
    )


def _cloud(tmp_path: Path, entry: FakeUpstreamEntry) -> AgentBrokerCloud:
    cloud = AgentBrokerCloud(tmp_path, upstream=entry.url)
    cloud.egress_modes = {"none", "public_web", "agent_broker"}
    _CLOUDS.append(cloud)
    return cloud


def _adapter(cloud: AgentBrokerCloud, **options: Any) -> CloudAgentBrokerEgressAdapter:
    return CloudAgentBrokerEgressAdapter(
        client=cloud.client(), listener_host="127.0.0.1", ready_timeout_s=5, **options
    )


def _request(adapter: CloudAgentBrokerEgressAdapter, binding: Any) -> VirtualEgressRunnerRequest:
    return VirtualEgressRunnerRequest(
        name="agent-broker-test",
        runner_kind=adapter.runner_kind,
        image="coding-python",
        binding=binding,
        env_overlay={},
        ca_cert_host_path="/unused/ca.pem",
        guest_ca_path=binding.guest_ca_path,
        setup_commands=(),
        egress_destinations=(ORIGIN_HOST,),
        session_id="sess_1",
    )


def _claim(evidence: Any, capability: str) -> Any:
    [claim] = [claim for claim in evidence.claims if claim.capability == capability]
    return claim


def test_admits_the_sandbox_and_claims_brokered_egress_only_while_its_path_holds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)

    async def run() -> dict[str, Any]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _adapter(cloud)
            broker = _broker(_upstream(origin))
            declared = adapter.execution_capability_evidence()
            binding = await adapter.prepare(session_id="sess_1", grants=(), broker=broker)
            runner = await adapter.create_runner(_request(adapter, binding))
            [sandbox] = cloud.live()
            listener = cloud.listeners[sandbox.id]
            entry.credential = upstream_credential(listener["token"])
            admitted = adapter.execution_capability_evidence(runner)
            connected, answer = await sandbox_request(
                listener["host"],
                listener["port"],
                ca_pem=listener["ca_certificate"],
                token=listener["token"],
                upstream=entry.url,
                request=REQUEST,
            )
            texts = [repr(binding), repr(runner), repr(runner.sandbox), repr(adapter)]
            await binding.close()
            withdrawn = adapter.execution_capability_evidence(runner)
            with pytest.raises(ValueError):
                adapter.capability_evidence(runner)
            await runner.close()
            return {
                "declared": declared,
                "admitted": admitted,
                "withdrawn": withdrawn,
                "answer": answer,
                "connected": connected,
                "listener": listener,
                "binding": binding,
                "runner": runner,
                "cloud": cloud,
                "entry": entry,
                "texts": texts,
            }

    result = asyncio.run(run())

    binding, runner, cloud = result["binding"], result["runner"], result["cloud"]
    listener = result["listener"]
    # The create named this process's listener, a fresh token and the session CA.
    assert (listener["host"], listener["port"]) == ("127.0.0.1", binding.proxy_port)
    assert 32768 <= listener["port"] <= 60999
    assert len(listener["token"]) == 64
    assert listener["ca_certificate"].encode() == binding.ca_cert_pem
    assert binding.env == {} and binding.guest_ca_path == CA_PATH
    assert runner.sandbox.egress.mode == "agent_broker"
    assert runner.sandbox.egress.ca_path == CA_PATH
    assert cloud.probes == [True]
    # Before creation the claims are declarations; after admission they are live and
    # come from this broker's evidence, not the record, which carries no egress item.
    assert _claim(result["declared"], "brokered_egress").state == "declared"
    assert "egress_deny_by_default" not in runner.sandbox.guarantees.items
    for capability in ("brokered_egress", "deny_by_default_network"):
        assert _claim(result["admitted"], capability).state == "live_verified"
        assert _claim(result["withdrawn"], capability).state == "unsupported"
    assert _claim(result["admitted"], "real_credential_non_possession").state == "available"
    # The sandbox's request went out only through the session's upstream entry.
    assert result["connected"].startswith(b"HTTP/1.1 200 ")
    assert result["answer"].endswith(b"origin")
    assert result["entry"].connects == [ORIGIN_PINNED_ADDRESS]
    assert cloud.live() == []
    secrets = (listener["token"], upstream_credential(listener["token"]))
    for text in (*result["texts"], caplog.text):
        assert all(secret not in text for secret in secrets)
    # Only the create carried the token; nothing Runtime asked for afterwards did.
    carried = [
        request for request in cloud.requests if listener["token"].encode() in request.content
    ]
    assert [(request.method, request.url.path.endswith("/sandboxes")) for request in carried] == [
        ("POST", True)
    ]


@pytest.mark.parametrize(
    "upstream",
    [
        None,
        HttpxUpstream(),
        HttpxUpstream(transport=httpx.MockTransport(lambda request: httpx.Response(200))),
    ],
    ids=["broker-default", "direct-httpx", "other-transport"],
)
def test_prepare_refuses_an_upstream_that_could_leave_from_this_process(
    tmp_path: Path, upstream: Any
) -> None:
    async def run() -> None:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            adapter = _adapter(_cloud(tmp_path, entry))
            with pytest.raises(UnsupportedEgressError, match="AgentBrokerUpstreamTransport"):
                await adapter.prepare(session_id="sess_1", grants=(), broker=_broker(upstream))
            assert len(adapter._listeners) == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    "egress",
    [
        {"mode": "public_web"},
        {"mode": "agent_broker", "listener": {"host": "127.0.0.1", "port": 40000}},
        "other-ca",
        "other-path",
    ],
    ids=["other-mode", "other-listener", "other-ca", "other-path"],
)
def test_a_record_without_the_asked_egress_is_refused_and_destroyed(
    tmp_path: Path, egress: Any
) -> None:
    async def run() -> AgentBrokerCloud:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _adapter(cloud)
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            port = binding.proxy_port
            record = {
                "mode": "agent_broker",
                "listener": {"host": "127.0.0.1", "port": port},
                "ca_certificate_sha256": "sha256:" + "0" * 64,
                "ca_path": CA_PATH,
            }
            if egress == "other-path":
                import hashlib

                record["ca_certificate_sha256"] = (
                    "sha256:" + hashlib.sha256(binding.ca_cert_pem).hexdigest()
                )
                record["ca_path"] = "/tmp/ca.pem"
            cloud.record_egress = record if isinstance(egress, str) else egress
            with pytest.raises(UnsupportedEgressError, match="doesn't name"):
                await adapter.create_runner(_request(adapter, binding))
            await binding.close()
            return cloud

    cloud = asyncio.run(run())
    assert cloud.live() == []


@pytest.mark.parametrize("failure", ["never_probed", "probe_refused"])
def test_a_sandbox_whose_path_cloud_never_proved_is_refused_and_destroyed(
    tmp_path: Path, failure: str
) -> None:
    async def run() -> tuple[AgentBrokerCloud, BaseException]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _adapter(cloud)
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            if failure == "never_probed":
                cloud.probe_listener = False
            else:
                original = cloud._create

                def create(body: dict[str, Any], application: str) -> httpx.Response:
                    response = original(body, application)
                    # Cloud then holds some other token than the listener's.
                    cloud.listeners[response.json()["id"]]["token"] = "ef" * 32
                    return response

                cloud._create = create  # type: ignore[method-assign]
            with pytest.raises((UnsupportedEgressError, SandboxAllocationFailedError)) as caught:
                await adapter.create_runner(_request(adapter, binding))
            await binding.close()
            return cloud, caught.value

    cloud, error = asyncio.run(run())
    if failure == "never_probed":
        assert "never authenticated" in str(error)
    else:
        assert cloud.probes == [False]
        assert getattr(error, "code", None) == "egress_unavailable"
    assert all(sandbox.status in {"destroyed", "failed"} for sandbox in cloud.sandboxes.values())


def test_a_lost_sandbox_withdraws_brokered_egress(tmp_path: Path) -> None:
    async def run() -> Any:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _adapter(cloud)
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            runner = await adapter.create_runner(_request(adapter, binding))
            assert isinstance(runner, BrokeredSandboxRunner)
            await cloud.lose_worker(runner.sandbox.id)
            from cayu.runners import ExecCommand

            with pytest.raises(Exception, match="no longer ready"):
                await runner.exec(ExecCommand.process("true"))
            evidence = adapter.execution_capability_evidence(runner)
            await runner.close()
            await binding.close()
            return evidence

    evidence = asyncio.run(run())
    assert _claim(evidence, "brokered_egress").state == "unsupported"
    assert _claim(evidence, "brokered_egress").reason_code == "agent_broker_path_lost"


def test_create_runner_needs_its_own_runner_kind_and_prepared_listener(tmp_path: Path) -> None:
    async def run() -> AgentBrokerCloud:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _adapter(cloud)
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            request = _request(adapter, binding)
            other = VirtualEgressRunnerRequest(**{**request.__dict__, "runner_kind": "docker"})
            with pytest.raises(UnsupportedEgressError, match="runner kind"):
                await adapter.create_runner(other)
            await binding.close()
            with pytest.raises(UnsupportedEgressError, match="listener this adapter prepared"):
                await adapter.create_runner(request)
            return cloud

    assert asyncio.run(run()).sandboxes == {}


def test_the_virtual_egress_factory_composes_the_adapter_with_its_broker(tmp_path: Path) -> None:
    async def run() -> Any:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            factory = VirtualEgressEnvironmentFactory(
                policies=_policies(),
                approved_destinations=[
                    ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
                ],
                upstream=_upstream(origin),
                adapter=_adapter(cloud),
                image="coding-python",
            )
            store = InMemorySessionStore()
            session = await _create_session(store)
            resolution = await _resolve(
                store, session, factory, operation=EnvironmentFactoryOperation.CREATE
            )
            assert resolution.error is None, resolution.error
            [sandbox] = cloud.live()
            assert sandbox.body["egress"]["mode"] == "agent_broker"
            assert resolution.registered_environment is not None
            environment = resolution.registered_environment.environment
            assert environment.runner is not None
            managed = environment.runner
            # The managed runner names the sandbox, so it can be looked up later.
            assert managed.sandbox_id == sandbox.id
            assert managed.sandbox.id == sandbox.id
            assert managed.sandbox.egress.mode == "agent_broker"
            base = managed.execution_admission_candidate()
            assert _claim(base.evidence, "brokered_egress").state == "live_verified"
            # A probe of required executables after materialization reports the candidate
            # the adapter admitted, and its evidence keeps the adapter's claims.
            from cayu.environments.admission import ExecutionRequirements

            observer = managed.execution_admission_observer(
                ExecutionRequirements.trusted(required_executables=("python3",))
            )
            for probed in (observer.snapshot(), await observer.collect()):
                assert probed is not None and probed.candidate == base.candidate
                assert probed.candidate == "cloud-agent-broker"
                assert _claim(probed.evidence, "brokered_egress").state == "live_verified"
            await managed.close()
            return cloud

    cloud = asyncio.run(run())
    assert cloud.live() == []


def test_the_create_names_a_listener_only_as_the_contract_allows(tmp_path: Path) -> None:
    from cayu.sandbox_broker import SandboxAgentBrokerListener
    from cayu.sandbox_broker.client import SandboxEgress

    with _SessionCa() as ca:
        listener = SandboxAgentBrokerListener(
            host="10.20.0.7", port=41234, ca_certificate=ca, token="ab" * 32
        )
        assert "ab" * 32 not in repr(listener)
        assert listener.wire()["listener"] == {
            "host": "10.20.0.7",
            "port": 41234,
            "token": "ab" * 32,
        }
        for change in (
            {"host": "8.8.8.8"},
            {"host": "169.254.169.254"},
            {"port": 8080},
            {"token": "AB" * 32},
            {"token": "ab" * 16},
            {"ca_certificate": "not a certificate"},
        ):
            with pytest.raises(ValueError):
                SandboxAgentBrokerListener(
                    **{
                        "host": "10.20.0.7",
                        "port": 41234,
                        "ca_certificate": ca,
                        "token": "ab" * 32,
                        **change,
                    }
                )

        async def refused(**options: Any) -> None:
            cloud = AgentBrokerCloud(tmp_path, upstream="http://127.0.0.1:1")
            with pytest.raises(ValueError, match="agent_broker"):
                await cloud.client().create(
                    idempotency_key="k", image="coding-python", lease_seconds=900, **options
                )
            assert cloud.requests == []

        asyncio.run(refused(egress_mode="agent_broker"))
        asyncio.run(refused(egress_mode="public_web", agent_broker=listener))
        asyncio.run(
            refused(egress_mode="agent_broker", agent_broker=listener, egress_hosts=["pypi.org"])
        )
        asyncio.run(
            refused(
                egress_mode="agent_broker",
                agent_broker=listener,
                git_repositories=["github.com/example/app.git"],
            )
        )
    record = SandboxEgress.model_validate(
        {
            "mode": "agent_broker",
            "listener": {"host": "10.20.0.7", "port": 41234},
            "ca_certificate_sha256": "sha256:" + "0" * 64,
            "ca_path": CA_PATH,
        }
    )
    assert (record.listener_host, record.listener_port, record.ca_path) == (
        "10.20.0.7",
        41234,
        CA_PATH,
    )
    assert (
        SandboxEgress.model_validate({"mode": "agent_broker", "listener": "?"}).listener_host
        is None
    )


class _SessionCa:
    """A session CA's certificate, for building listeners without a server."""

    def __enter__(self) -> str:
        from cayu.egress.proxy_server import SessionCertificateAuthority

        self._authority = SessionCertificateAuthority()
        return self._authority.ca_cert_pem().decode()

    def __exit__(self, *_exc: object) -> None:
        self._authority.close()


def test_the_listener_takes_the_next_free_port_after_a_taken_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    taken = socket.socket()
    for port in range(45000, 46000):
        try:
            taken.bind(("127.0.0.1", port))
        except OSError:
            continue
        break
    taken.listen()
    monkeypatch.setattr(adapter_module.secrets, "randbelow", lambda _n: port - 32768)

    async def run() -> int | None:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            adapter = _adapter(_cloud(tmp_path, entry))
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            chosen = binding.proxy_port
            await binding.close()
            return chosen

    try:
        chosen = asyncio.run(run())
    finally:
        taken.close()
    assert chosen is not None and chosen > port


def test_a_full_port_range_is_refused_after_trying_every_port(tmp_path: Path) -> None:
    import errno

    attempts: list[int] = []

    class Taken:
        def __init__(self, broker: Any, *, port: int, **_options: Any) -> None:
            del broker
            attempts.append(port)

        async def start(self) -> int:
            raise OSError(errno.EADDRINUSE, "taken")

        async def close(self) -> None:
            return None

    async def run() -> None:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            adapter = _adapter(_cloud(tmp_path, entry), proxy_server_factory=Taken)
            with pytest.raises(UnsupportedEgressError, match="every port from 32768 to 60999"):
                await adapter.prepare(
                    session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
                )

    asyncio.run(run())
    assert sorted(attempts) == list(range(32768, 61000))


@pytest.mark.parametrize(
    ("tunnel_limit", "max_connections", "expected"),
    [
        (100, None, 100),
        # A limit under the default keeps the default: Cloud enforces it itself.
        (7, None, 64),
        # A limit past the proxy's thread ceiling is served up to the ceiling.
        (100_000, None, 512),
        # A Cayu Cloud that doesn't report the limit keeps the proxy's usual default.
        (None, None, 64),
        # A fixed cap is kept as given.
        (7, 5, 5),
    ],
    ids=["published", "under-default", "past-ceiling", "unpublished", "fixed"],
)
def test_the_listener_serves_as_many_connections_as_clouds_tunnel_limit(
    tmp_path: Path, tunnel_limit: int | None, max_connections: int | None, expected: int
) -> None:
    async def run() -> tuple[int, int, int | None]:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            cloud.tunnel_limit = tunnel_limit
            adapter = _adapter(cloud, max_connections=max_connections)
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            server = adapter._listeners[binding.certificate_authority]().server
            before_ready = server.connection_limit
            runner = await adapter.create_runner(_request(adapter, binding))
            admitted = server.connection_limit
            reported = runner.sandbox.egress.tunnel_limit
            await binding.close()
            await runner.close()
            return before_ready, admitted, reported

    before_ready, admitted, reported = asyncio.run(run())

    assert before_ready == (max_connections or 64)
    assert admitted == expected
    assert reported == tunnel_limit


def _owning_adapter(
    cloud: AgentBrokerCloud, monkeypatch: pytest.MonkeyPatch
) -> CloudAgentBrokerEgressAdapter:
    """An adapter that makes its own client, as one in an Agent on Cloud does."""

    monkeypatch.setattr(adapter_module.SandboxBrokerClient, "from_env", cloud.client)
    return CloudAgentBrokerEgressAdapter(listener_host="127.0.0.1", ready_timeout_s=5)


def test_an_owned_client_closes_with_the_last_of_the_sessions_that_share_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> AgentBrokerCloud:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            adapter = _owning_adapter(cloud, monkeypatch)

            async def open_session() -> tuple[Any, Any]:
                binding = await adapter.prepare(
                    session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
                )
                return await adapter.create_runner(_request(adapter, binding)), binding

            first_runner, first_binding = await open_session()
            second_runner, second_binding = await open_session()
            connections = adapter.client._client
            assert connections is not None

            await first_runner.close()
            await first_binding.close()
            # The other session still uses these connections.
            assert adapter.client._client is connections and not connections.is_closed

            # The binding can close before its sandbox is destroyed, as it does when a
            # destroy is retried; the client waits for both.
            await second_binding.close()
            assert not connections.is_closed
            await second_runner.close()
            assert connections.is_closed and adapter.client._client is None

            # A later session opens it again, and closes it again.
            runner, binding = await open_session()
            reopened = adapter.client._client
            assert reopened is not None and reopened is not connections
            await runner.close()
            assert not reopened.is_closed
            await binding.close()
            assert reopened.is_closed and adapter.client._client is None
            return cloud

    assert asyncio.run(run()).live() == []


@pytest.mark.parametrize("failure", ["create_refused", "never_proved", "rollback_failed"])
def test_an_owned_client_closes_after_a_creation_that_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    async def run() -> AgentBrokerCloud:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            cloud = _cloud(tmp_path, entry)
            if failure == "create_refused":
                cloud.refuse_create = (422, "egress_mode_unsupported")
            elif failure == "never_proved":
                cloud.probe_listener = False
            else:

                async def refused(*_args: Any, **_kwargs: Any) -> datetime:
                    cloud.fail_destroy = True  # The sandbox can't be destroyed either.
                    raise UnsupportedEgressError("the preflight failed")

                monkeypatch.setattr(adapter_module, "run_enforcement_preflight", refused)
            adapter = _owning_adapter(cloud, monkeypatch)
            factory = VirtualEgressEnvironmentFactory(
                policies=_policies(),
                approved_destinations=[
                    ApprovedEgressDestination(destination=ORIGIN_HOST, policy_name="docs")
                ],
                upstream=_upstream(origin),
                adapter=adapter,
                image="coding-python",
            )
            opened: list[httpx.AsyncClient] = []
            http = adapter.client._http

            def recorded() -> httpx.AsyncClient:
                opened.append(http())
                return opened[-1]

            monkeypatch.setattr(adapter.client, "_http", recorded)
            store = InMemorySessionStore()
            session = await _create_session(store)
            resolution = await _resolve(
                store, session, factory, operation=EnvironmentFactoryOperation.CREATE
            )
            assert resolution.error is not None
            assert opened and all(client.is_closed for client in opened)
            assert adapter.client._client is None
            return cloud

    # A sandbox that couldn't be destroyed is left to its lease.
    assert len(asyncio.run(run()).live()) == (1 if failure == "rollback_failed" else 0)


def test_a_session_that_ends_while_the_client_closes_closes_what_it_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Connections:
        closed = False

        async def aclose(self) -> None:
            await asyncio.sleep(0)
            self.closed = True

    class User:
        pass

    async def run() -> None:
        client = adapter_module.SandboxBrokerClient(
            SandboxBrokerSettings(
                api_url="https://cloud.example", application_id="app", token="fake-token"
            )
        )
        uses = adapter_module._ClientUses(client, owned=True)
        first, second = User(), User()
        opened = [Connections(), Connections()]
        uses.add(first)
        monkeypatch.setattr(client, "_client", opened[0])
        closing = asyncio.create_task(uses.release(first))
        await asyncio.sleep(0)
        assert client._client is None and not opened[0].closed

        uses.add(second)
        client._client = opened[1]  # type: ignore[assignment]
        await uses.release(second)
        await closing
        assert all(connections.closed for connections in opened)
        assert client._client is None

    asyncio.run(run())


def test_a_client_the_caller_passed_stays_open(tmp_path: Path) -> None:
    async def run() -> None:
        async with (
            FakeOrigin() as origin,
            FakeUpstreamEntry("127.0.0.1", "", origin) as entry,
        ):
            adapter = _adapter(_cloud(tmp_path, entry))
            binding = await adapter.prepare(
                session_id="sess_1", grants=(), broker=_broker(_upstream(origin))
            )
            runner = await adapter.create_runner(_request(adapter, binding))
            await runner.close()
            await binding.close()
            connections = adapter.client._client
            assert connections is not None and not connections.is_closed
            await adapter.client.aclose()
            assert connections.is_closed

    asyncio.run(run())
