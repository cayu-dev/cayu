"""Virtual egress for Cayu Cloud sandboxes whose connections Cloud hands to this process."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import secrets
import socket
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Literal

from cayu.egress import agent_broker as _agent_broker
from cayu.egress._remote_adapter import (
    DEFAULT_PROXY_SERVER_FACTORY,
    ProxyServerFactory,
    run_enforcement_preflight,
    run_setup_commands,
)
from cayu.egress.adapter import (
    EgressBinding,
    SandboxEgressAdapter,
    VirtualEgressRunnerRequest,
    _preflight_claim,
    validate_grant_scope,
)
from cayu.egress.broker import HttpxUpstream, TransparentEgressBroker
from cayu.egress.capabilities import EgressCapabilityClaim, EgressCapabilityEvidence
from cayu.egress.errors import UnsupportedEgressError
from cayu.egress.grants import VirtualCredentialGrant

# The same preflight bound as the Kubernetes sandbox adapter, whose preflight this runs.
from cayu.egress.kubernetes_sandbox_adapter import DEFAULT_PREFLIGHT_TIMEOUT_SECONDS
from cayu.egress.proxy_server import (
    DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS,
    MAX_EGRESS_PROXY_MAX_CONNECTIONS,
    SessionCertificateAuthority,
    validate_egress_proxy_max_connections,
)
from cayu.environments._cleanup_handoff import keep_cleanup_owners
from cayu.environments.admission import (
    EXECUTION_LIVE_EVIDENCE_MAX_TTL_SECONDS,
    ExecutionCapabilityClaim,
    ExecutionCapabilityEvidence,
)
from cayu.runners.base import ExecCommand, Runner
from cayu.sandbox_broker.client import (
    SandboxAgentBrokerListener,
    SandboxBrokerClient,
    SandboxProvenance,
    SandboxRecord,
    validate_lease_seconds,
)

# The brokered sandbox defaults: Cloud's default lease, and the wait Cloud's contract
# tells clients to allow for a create that doesn't queue.
from cayu.sandbox_broker.coding import DEFAULT_LEASE_SECONDS, DEFAULT_READY_TIMEOUT_SECONDS
from cayu.sandbox_broker.lease import SandboxLeaseKeeper
from cayu.sandbox_broker.runner import BrokeredSandboxRunner, sandbox_capability_claims

#: Where Cayu Cloud writes the CA an ``agent_broker`` sandbox trusts.
CLOUD_AGENT_BROKER_CA_PATH = "/var/lib/cayu-sandbox/home/.cayu/egress-ca.pem"
# The capabilities this adapter proves itself, never from Cloud's record.
_BROKER_CLAIMS: dict[str, Literal["denied", "reachable"]] = {
    "deny_by_default_network": "denied",
    "brokered_egress": "reachable",
}


@dataclass(eq=False)
class _Listener:
    server: Any
    host: str
    port: int
    token: str = field(repr=False)


@dataclass
class _Admitted:
    listener: _Listener
    preflight_observed_at: datetime


class _AgentBrokerSandboxRunner(BrokeredSandboxRunner):
    """A brokered sandbox runner whose admission candidate is the adapter's runner kind,
    so the evidence its probes report is the evidence the adapter admitted."""

    isolation = "cloud-agent-broker"

    def __init__(self, client: SandboxBrokerClient, *args: Any, uses: _ClientUses, **kwargs: Any):
        super().__init__(client, *args, **kwargs)
        self._client_uses = uses

    async def close(self) -> None:
        await super().close()
        await self._client_uses.release(self)


class _ClientUses:
    """The bindings and runners still using the broker client an adapter made.

    The client closes when the last of them does, so a session that ends or fails
    to start leaves no pooled connection open, and one that ends beside others
    doesn't close theirs. Users are held weakly: one dropped without closing
    doesn't keep the client open for the rest. A client closed this way opens
    again for the adapter's next session.
    """

    def __init__(self, client: SandboxBrokerClient, *, owned: bool) -> None:
        self._client = client
        self._owned = owned
        self._users: weakref.WeakSet[Any] = weakref.WeakSet()

    def add(self, user: Any) -> None:
        self._users.add(user)

    async def release(self, user: Any) -> None:
        if user not in self._users:
            return  # Released already, or never added.
        # Forgotten before the wait, so a session that starts and ends during it
        # sees that it is the last and closes the connections it opened.
        self._users.discard(user)
        if self._owned and not self._users:
            try:
                await self._client.aclose()
            except BaseException:
                self._users.add(user)  # Its next release tries again.
                raise


class CloudAgentBrokerEgressAdapter(SandboxEgressAdapter):
    """Run virtual-egress sessions in Cayu Cloud sandboxes with ``agent_broker`` egress.

    Each session gets its own listener in this process, on this pod's address and
    a random ephemeral port, with a fresh session CA and transport token. The
    sandbox is created with ``agent_broker`` egress naming that listener, so Cloud
    hands each of the sandbox's connections to it over TLS from the session CA,
    and the broker reaches destinations only through the upstream entry each
    connection names. The factory's broker must use
    ``HttpxUpstream(transport=AgentBrokerUpstreamTransport())``; any other
    upstream is refused before anything starts, since it could reach
    destinations from this process's own network.

    The sandbox is admitted only once it is ``ready`` with the listener, CA and
    CA path this adapter asked for, Cloud has authenticated to the listener at
    least once, and a preflight in the sandbox proves its traffic reaches the
    broker while direct and metadata egress are denied. ``brokered_egress`` and
    ``deny_by_default_network`` come from that evidence and this broker's
    policy, never from Cloud's record; they are withdrawn once the listener
    closes or the sandbox is lost. Every other execution capability follows
    the record's guarantees, as for any brokered sandbox.

    The listener serves the proxy's usual default number of connections at once,
    raised to Cloud's tunnel limit for the sandbox (``egress.tunnel_limit`` in the
    ready record) when that is higher, since each of the sandbox's tunnels reaches
    it as one connection and Cloud enforces the limit itself. It is never lowered
    below the default: a connection's slot here frees only after Cloud has freed
    its tunnel. A Cayu Cloud that doesn't publish the limit keeps the default.
    ``max_connections`` replaces all of this with a fixed cap.

    Creation isn't recoverable by another process, and there is no reconnect:
    the sandbox trusts only this process's session CA. A sandbox whose creating
    process stops reaches nothing from then on, is never renewed, and Cloud
    destroys it once its lease (``lease_seconds``) lapses.

    Without ``client`` the adapter makes one from the ``CAYU_CLOUD_*`` variables,
    shares it between its sessions, and closes it whenever the last open session's
    binding and sandbox have closed, a failed creation's included. A ``client``
    passed in belongs to the caller, who may share it with anything else: the
    adapter never closes it, so close it with ``aclose()`` when nothing uses it.
    """

    runner_kind = _AgentBrokerSandboxRunner.isolation
    process_external_allocation = False
    supports_reconnect = False
    supports_setup_files = True

    def __init__(
        self,
        *,
        client: SandboxBrokerClient | None = None,
        listener_host: str | None = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        ready_timeout_s: float = DEFAULT_READY_TIMEOUT_SECONDS,
        preflight_timeout_s: int = DEFAULT_PREFLIGHT_TIMEOUT_SECONDS,
        max_connections: int | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        proxy_server_factory: ProxyServerFactory = DEFAULT_PROXY_SERVER_FACTORY,
    ) -> None:
        if client is not None and not isinstance(client, SandboxBrokerClient):
            raise TypeError("client must be a SandboxBrokerClient or None.")
        if listener_host is not None:
            _agent_broker.non_public_ipv4(listener_host)
        if type(preflight_timeout_s) is not int or preflight_timeout_s <= 0:
            raise ValueError("preflight_timeout_s must be a positive integer.")
        if type(ready_timeout_s) not in {int, float} or not ready_timeout_s > 0:
            raise ValueError("ready_timeout_s must be a positive number.")
        self.client = SandboxBrokerClient.from_env() if client is None else client
        self._client_uses = _ClientUses(self.client, owned=client is None)
        self.listener_host = listener_host
        self.lease_seconds = validate_lease_seconds(lease_seconds)
        self.ready_timeout_s = float(ready_timeout_s)
        self.preflight_timeout_s = preflight_timeout_s
        self.max_connections = (
            None
            if max_connections is None
            else validate_egress_proxy_max_connections(max_connections, "max_connections")
        )
        self.loop = loop
        self.proxy_server_factory = proxy_server_factory
        # Each prepared listener, by the session CA its binding carries; the
        # binding owns the listener, so an entry goes with an unused binding.
        self._listeners: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[_Listener]] = (
            weakref.WeakKeyDictionary()
        )
        self._admitted: weakref.WeakKeyDictionary[Runner, _Admitted] = weakref.WeakKeyDictionary()

    async def prepare(
        self,
        *,
        session_id: str,
        grants: Sequence[VirtualCredentialGrant],
        broker: TransparentEgressBroker,
    ) -> EgressBinding:
        validate_grant_scope(session_id=session_id, grants=grants)
        upstream = getattr(broker, "_upstream", None)
        if type(upstream) is not HttpxUpstream or (
            type(upstream._transport) is not _agent_broker.AgentBrokerUpstreamTransport
        ):
            raise UnsupportedEgressError(
                "Cayu Cloud agent broker egress needs the factory's upstream to be "
                "HttpxUpstream(transport=AgentBrokerUpstreamTransport()), so every request "
                "goes through Cayu Cloud's upstream entry."
            )
        host = self.listener_host or await asyncio.to_thread(
            socket.gethostbyname, socket.gethostname()
        )
        try:
            host = _agent_broker.non_public_ipv4(host)
        except ValueError:
            raise UnsupportedEgressError(
                "Cayu Cloud agent broker egress needs this pod's non-public IPv4 address; "
                "pass listener_host when the host name doesn't resolve to it."
            ) from None
        token = secrets.token_hex(32)
        server = await self._start_listener(broker, host, token)
        listener = _Listener(server=server, host=host, port=server.port, token=token)

        async def teardown() -> None:
            # Revocation completes before the listener stops serving.
            await broker.revoke_authority_and_wait(tuple(g.presented_value for g in grants))
            await listener.server.close()
            await self._client_uses.release(listener)

        try:
            binding = EgressBinding(
                env={},
                ca_cert_pem=server.authority.ca_cert_pem(),
                runner_kind=self.runner_kind,
                guest_ca_path=CLOUD_AGENT_BROKER_CA_PATH,
                proxy_url=f"http://{host}:{listener.port}",
                proxy_port=listener.port,
                metadata={
                    "runner_kind": self.runner_kind,
                    "listener_host": host,
                    "listener_port": listener.port,
                    "guest_ca_path": CLOUD_AGENT_BROKER_CA_PATH,
                },
                teardown=teardown,
                certificate_authority=server.authority,
            )
            self._listeners[server.authority] = weakref.ref(listener)
            self._client_uses.add(listener)
        except BaseException:
            await server.close()
            raise
        return binding

    async def _start_listener(self, broker: TransparentEgressBroker, host: str, token: str) -> Any:
        """Start a listener on a free port of the ephemeral range, from a random one on.

        Taken ports are skipped in order, so every port of the range is tried at
        most once before the range counts as full.
        """

        ports = _agent_broker.AGENT_BROKER_LISTENER_PORTS
        loop = self.loop or asyncio.get_running_loop()
        # One session CA for every attempt; the listener that binds takes it over.
        authority = SessionCertificateAuthority()
        first = secrets.randbelow(len(ports))
        try:
            for offset in range(len(ports)):
                port = ports[(first + offset) % len(ports)]
                server = self.proxy_server_factory(
                    broker,
                    loop=loop,
                    host=host,
                    port=port,
                    # Room to follow Cloud's tunnel limit up to the proxy's ceiling;
                    # its worker threads start only as connections need them.
                    max_workers=self.max_connections or MAX_EGRESS_PROXY_MAX_CONNECTIONS,
                    transport_auth_token=token.encode("ascii"),
                    agent_broker_listener=True,
                    authority=authority,
                    owns_authority=False,
                )
                try:
                    await server.start()
                except OSError as error:
                    await server.close()
                    if error.errno == errno.EADDRINUSE:
                        continue
                    raise
                server.adopt_authority_ownership(authority)
                if self.max_connections is None:
                    # No one has the port before the create names it to Cloud.
                    server.limit_connections(DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS)
                return server
            raise UnsupportedEgressError(
                "Cayu Cloud agent broker egress found every port from "
                f"{ports.start} to {ports.stop - 1} taken on this pod; free one for its listener."
            )
        except BaseException:
            authority.close()
            raise

    async def create_runner(self, request: VirtualEgressRunnerRequest) -> Runner:
        if request.runner_kind != self.runner_kind:
            raise UnsupportedEgressError(
                f"Cayu Cloud agent broker adapter cannot create runner kind {request.runner_kind!r}."
            )
        reference = self._listeners.pop(request.binding.certificate_authority, None)
        listener = reference() if reference is not None else None
        if listener is None or not listener.server.is_serving:
            raise UnsupportedEgressError(
                "Cayu Cloud agent broker egress needs the listener this adapter prepared."
            )
        certificate = (request.binding.ca_cert_pem or b"").decode("ascii")
        record = await self.client.create(
            idempotency_key=f"cayu-agent-broker-{secrets.token_hex(16)}",
            image=request.image,
            egress_mode="agent_broker",
            agent_broker=SandboxAgentBrokerListener(
                host=listener.host,
                port=listener.port,
                ca_certificate=certificate,
                token=listener.token,
            ),
            lease_seconds=self.lease_seconds,
            provenance=SandboxProvenance(session_id=request.session_id)
            if request.session_id
            else None,
        )
        keeper: SandboxLeaseKeeper | None = None
        runner: _AgentBrokerSandboxRunner | None = None
        try:
            record = await self.client.wait_until_ready(record.id, timeout_s=self.ready_timeout_s)
            _verify_record(record, listener, certificate)
            tunnel_limit = record.egress.tunnel_limit
            if self.max_connections is None and tunnel_limit is not None:
                # Never below the default: a handler frees its slot only once it
                # returns, after Cloud has freed the tunnel, so a cap at a small
                # limit would refuse tunnels Cloud accepted, and Cloud enforces its
                # limit itself.
                listener.server.limit_connections(
                    max(
                        DEFAULT_EGRESS_PROXY_MAX_CONNECTIONS,
                        min(tunnel_limit, MAX_EGRESS_PROXY_MAX_CONNECTIONS),
                    )
                )
            if listener.server.authenticated_transports < 1:
                raise UnsupportedEgressError(
                    "Cayu Cloud never authenticated to the agent broker listener."
                )
            keeper = SandboxLeaseKeeper(
                self.client, record, lease_seconds=self.lease_seconds
            ).start()
            runner = _AgentBrokerSandboxRunner(
                self.client,
                record,
                lease_keeper=keeper,
                env_overlay=request.env_overlay,
                uses=self._client_uses,
            )
            await run_setup_commands(
                runner,
                request,
                shell=lambda command: ExecCommand.process("/bin/sh", "-c", command),
            )
            observed_at = await run_enforcement_preflight(
                runner,
                request,
                timeout_s=self.preflight_timeout_s,
                metadata_isolation_reason=(
                    "sandbox commands reached the link-local metadata endpoint"
                ),
                metadata_isolation_remediation=(
                    "use a Cayu Cloud install whose sandboxes reach only its sandbox proxy"
                ),
            )
        except BaseException as error:
            try:
                if runner is not None:
                    await runner.close()
                else:
                    if keeper is not None:
                        await keeper.stop()
                    await self.client.destroy(record.id)
            except Exception as cleanup_error:
                keep_cleanup_owners(cleanup_error, into=error)
            raise
        # Until here the binding keeps the client open, and no one else can close a
        # runner whose rollback failed.
        self._client_uses.add(runner)
        self._admitted[runner] = _Admitted(listener=listener, preflight_observed_at=observed_at)
        return runner

    def _live(self, runner: Runner) -> _Admitted | None:
        """The runner's evidence while its path holds: listener serving, sandbox not lost."""

        admitted = self._admitted.get(runner)
        if (
            admitted is None
            or not admitted.listener.server.is_serving
            or runner.lifecycle_state in {"closed", "poisoned"}
            or runner.loss_reason is not None
        ):
            return None
        return admitted

    def execution_admission_evidence_for(self, requirements):
        return self._execution_admission_executable_declaration(requirements)

    def execution_capability_evidence(
        self,
        runner: Runner | None = None,
    ) -> ExecutionCapabilityEvidence:
        if runner is not None and not isinstance(runner, _AgentBrokerSandboxRunner):
            raise TypeError("Cayu Cloud agent broker adapter received a different runner type.")
        record = None if runner is None else runner.sandbox
        claims = [
            claim
            for claim in sandbox_capability_claims(
                None if record is None else record.guarantees,
                egress_mode="agent_broker",
                declared=record is None,
            )
            if claim.capability not in _BROKER_CLAIMS
        ]
        admitted = None if runner is None else self._live(runner)
        for capability, observation in _BROKER_CLAIMS.items():
            if runner is None:
                claims.append(ExecutionCapabilityClaim.declared(capability))
            elif admitted is None:
                claims.append(
                    ExecutionCapabilityClaim.unsupported(
                        capability,
                        reason_code="agent_broker_path_lost",
                        remediation_code="select_brokered_egress",
                    )
                )
            else:
                observed_at = admitted.preflight_observed_at
                claims.append(
                    _preflight_claim(
                        capability,
                        observation=observation,
                        runner_ready=True,
                        observed_at=observed_at,
                        valid_until=_valid_until(observed_at),
                    )
                )
        return ExecutionCapabilityEvidence(subject=self.runner_kind, claims=tuple(claims))

    def capability_evidence(self, runner: Runner) -> EgressCapabilityEvidence:
        if not isinstance(runner, _AgentBrokerSandboxRunner):
            raise TypeError("Cayu Cloud agent broker adapter received a different runner type.")
        if self._live(runner) is None:
            raise ValueError("The sandbox's agent broker path isn't proven or no longer holds.")
        return EgressCapabilityEvidence(
            adapter=self.runner_kind,
            claims=tuple(
                EgressCapabilityClaim(
                    capability=capability,
                    state="verified",
                    proof_source="agent_preflight",
                    observation=observation,
                )
                for capability, observation in (
                    ("proxy_reachability", "reachable"),
                    ("direct_public_egress", "denied"),
                    ("metadata_isolation", "denied"),
                )
            ),
        )


def _valid_until(observed_at: datetime) -> datetime:
    return observed_at + timedelta(seconds=EXECUTION_LIVE_EVIDENCE_MAX_TTL_SECONDS)


def _verify_record(record: SandboxRecord, listener: _Listener, certificate: str) -> None:
    """Refuse a ready sandbox whose egress isn't the agent broker egress asked for."""

    egress = record.egress
    expected = "sha256:" + hashlib.sha256(certificate.encode("ascii")).hexdigest()
    if (
        egress.mode != "agent_broker"
        or (egress.listener_host, egress.listener_port) != (listener.host, listener.port)
        or egress.ca_certificate_sha256 != expected
        or egress.ca_path != CLOUD_AGENT_BROKER_CA_PATH
    ):
        raise UnsupportedEgressError(
            "Cayu Cloud's sandbox record doesn't name the agent broker egress it was asked for."
        )


__all__ = ["CLOUD_AGENT_BROKER_CA_PATH", "CloudAgentBrokerEgressAdapter"]
