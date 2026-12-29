from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from cayu._exception_groups import add_exception_note_safely
from cayu.egress.adapter import (
    DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS,
    DEFAULT_SETUP_COMMAND_TIMEOUT_SECONDS,
    EgressBinding,
    VirtualEgressRunnerRequest,
    _await_bounded_cleanup_task,
    _consume_accounted_task_cancellation,
    _raise_primary_with_cleanup_cancellation,
    validate_grant_scope,
)
from cayu.egress.aws import (
    AWS_CREDENTIAL_VARIABLE_MARKERS,
    AWS_ENDPOINT_VARIABLE_PREFIX,
    AWS_PLACEHOLDER_SECRET,
)
from cayu.egress.broker import TransparentEgressBroker
from cayu.egress.credential_kinds import virtual_credential_prefix
from cayu.egress.errors import UnsupportedEgressCapabilityError, UnsupportedEgressError
from cayu.egress.grants import VirtualCredentialGrant
from cayu.egress.proxy_exposure import ExposedProxy, HttpProxyEndpoint, ProxyExposure
from cayu.egress.proxy_server import SessionCertificateAuthority, TransparentEgressProxyServer
from cayu.environments._setup_commands import setup_command_failure_message
from cayu.environments._setup_files import stage_setup_files
from cayu.runners.base import ExecCommand, Runner
from cayu.vaults import SecretRedactor

GUEST_CA_PATH = "/etc/cayu/ca.pem"
#: Binding env key carrying a per-session proxy transport token to a trusted
#: guest relay. The first-party Lambda sidecar strips it from agent commands.
PROXY_TRANSPORT_TOKEN_ENV = "CAYU_EGRESS_PROXY_TRANSPORT_TOKEN"
#: The default bound on each setup command; the factory's
#: ``setup_command_timeout_s`` reaches adapters on the runner request.
DEFAULT_REMOTE_SETUP_COMMAND_TIMEOUT_SECONDS = DEFAULT_SETUP_COMMAND_TIMEOUT_SECONDS
_METADATA_ISOLATION_UNSUPPORTED_EXIT_CODE = 42

ProxyServerFactory = Callable[..., TransparentEgressProxyServer]


async def prepare_exposed_proxy_binding(
    *,
    runner_kind: str,
    session_id: str,
    broker: TransparentEgressBroker,
    grants: Sequence[VirtualCredentialGrant],
    exposure: ProxyExposure,
    bind_host: str,
    loop: asyncio.AbstractEventLoop | None,
    proxy_server_factory: ProxyServerFactory,
    bind_port: int = 0,
    certificate_authority: SessionCertificateAuthority | None = None,
    owns_certificate_authority: bool = True,
    transport_auth_token: bytes | None = None,
) -> EgressBinding:
    """Start and expose one session proxy listener as an ``EgressBinding``.

    The binding's teardown revokes the grants' presented values and waits for
    that before closing the exposure and the listener. Any failure while
    starting or exposing the listener runs the same rollback, bounded by the
    default egress teardown timeout, before the original error propagates.

    With ``transport_auth_token`` every connection must first present the
    session's token in an authenticated transport tunnel. The token reaches only
    a trusted guest relay through the binding env, so the listener is usable
    only by this session even when the exposure is reachable from other
    sandboxes. Without that token, credentialless destinations require an
    exposure that asserts ``credentialless_isolated``.
    """

    if type(bind_port) is not int or not 0 <= bind_port <= 65535:
        raise ValueError("bind_port must be an integer between 0 and 65535.")
    if transport_auth_token is not None and (
        type(transport_auth_token) is not bytes or len(transport_auth_token) != 64
    ):
        raise ValueError("transport_auth_token must be 64 bytes of lowercase hex.")
    validate_grant_scope(session_id=session_id, grants=grants)
    resolved_loop = loop or asyncio.get_running_loop()
    server_kwargs: dict[str, object] = {
        "loop": resolved_loop,
        "host": bind_host,
    }
    if certificate_authority is not None or not owns_certificate_authority:
        server_kwargs.update(
            authority=certificate_authority,
            owns_authority=owns_certificate_authority,
        )
    if transport_auth_token is not None:
        server_kwargs["transport_auth_token"] = transport_auth_token
    if bind_port:
        server = proxy_server_factory(broker, port=bind_port, **server_kwargs)
    else:
        server = proxy_server_factory(broker, **server_kwargs)
    exposed: ExposedProxy | None = None

    async def cleanup() -> None:
        # Grant revocation is the security transition and must complete before
        # the proxy exposure or listener is released.
        await broker.revoke_authority_and_wait(tuple(grant.presented_value for grant in grants))
        errors: list[str] = []
        if exposed is not None:
            try:
                await exposed.close()
            except Exception as exc:
                errors.append(f"proxy exposure: {type(exc).__name__}")
        try:
            await server.close()
        except Exception as exc:
            errors.append(f"proxy listener: {type(exc).__name__}")
        if errors:
            raise RuntimeError(f"{runner_kind} egress teardown incomplete: {'; '.join(errors)}")

    try:
        proxy_port = await server.start()
        exposed = await exposure.expose(local_host=bind_host, local_port=proxy_port)
        session_isolated = exposed.credentialless_isolated or transport_auth_token is not None
        if broker.has_credentialless_destinations and not session_isolated:
            raise UnsupportedEgressError(
                f"{runner_kind} credentialless egress requires a session-isolated "
                "proxy exposure; shared or public proxy endpoints would be usable "
                "without a virtual credential."
            )
        try:
            endpoint = HttpProxyEndpoint.parse(exposed.proxy_url)
        except ValueError as exc:
            raise UnsupportedEgressError(
                f"{runner_kind} proxy exposure returned an invalid HTTP proxy URL: {exc}"
            ) from exc
        proxy_url = endpoint.url
    except BaseException as original:
        _consume_accounted_task_cancellation(original)
        cleanup_task = asyncio.create_task(cleanup())
        try:
            rollback_cancelled = await _await_bounded_cleanup_task(
                cleanup_task,
                timeout_s=DEFAULT_EGRESS_TEARDOWN_TIMEOUT_SECONDS,
                timeout_message=f"{runner_kind} egress prepare rollback timed out.",
            )
        except BaseException as cleanup_error:
            add_exception_note_safely(
                original,
                f"{runner_kind} egress prepare rollback incomplete: {type(cleanup_error).__name__}.",
            )
            _raise_primary_with_cleanup_cancellation(
                original,
                cleanup_error,
                message=f"{runner_kind} egress prepare rollback failed after cancellation.",
            )
        else:
            if rollback_cancelled:
                raise BaseExceptionGroup(
                    f"{runner_kind} egress prepare rollback completed after cancellation.",
                    [original, asyncio.CancelledError()],
                )
        raise

    env = {
        "HTTPS_PROXY": proxy_url,
        "https_proxy": proxy_url,
        "SSL_CERT_FILE": GUEST_CA_PATH,
        "REQUESTS_CA_BUNDLE": GUEST_CA_PATH,
        "CURL_CA_BUNDLE": GUEST_CA_PATH,
        "NODE_EXTRA_CA_CERTS": GUEST_CA_PATH,
    }
    if transport_auth_token is not None:
        env[PROXY_TRANSPORT_TOKEN_ENV] = transport_auth_token.decode("ascii")

    async def teardown() -> None:
        await cleanup()

    return EgressBinding(
        env=env,
        ca_cert_pem=server.authority.ca_cert_pem(),
        runner_kind=runner_kind,
        guest_ca_path=GUEST_CA_PATH,
        proxy_url=proxy_url,
        proxy_port=proxy_port,
        metadata={
            "runner_kind": runner_kind,
            "proxy_url": proxy_url,
            "proxy_bind_host": bind_host,
            "proxy_port": proxy_port,
            "guest_ca_path": GUEST_CA_PATH,
        },
        teardown=teardown,
        certificate_authority=server.authority,
        adopt_certificate_authority=getattr(server, "adopt_authority_ownership", None),
        relinquish_certificate_authority=getattr(
            server,
            "relinquish_authority_ownership",
            None,
        ),
    )


async def run_enforcement_preflight(
    runner: Runner,
    request: VirtualEgressRunnerRequest,
    *,
    timeout_s: int,
    probe_metadata: bool = True,
    metadata_isolation_reason: str | None = None,
    metadata_isolation_remediation: str | None = None,
) -> datetime:
    """Prove brokered reachability and direct-egress denial inside the guest.

    Runs a ``python3`` probe through ``runner.exec``: the proxy must accept a
    CONNECT to the first grant destination and complete TLS with the guest CA,
    while direct TLS to public addresses must fail. With ``probe_metadata`` it
    also fails if link-local metadata is reachable. Returns the UTC observation
    time on success and raises ``UnsupportedEgressError`` (or
    ``UnsupportedEgressCapabilityError`` for metadata) otherwise.
    """

    if not request.egress_destinations:
        raise UnsupportedEgressError(
            f"Runner {request.runner_kind!r} has no provider destination to preflight."
        )
    endpoint = request.binding.proxy_endpoint
    if endpoint is None:
        raise UnsupportedEgressError(
            f"Runner {request.runner_kind!r} egress binding did not provide proxy_url."
        )
    # Proxy reachability and CA trust are session-wide, so one grant destination
    # samples the positive TLS path; a direct public-IP TLS probe proves
    # runtime-wide denial without mistaking an enforcement edge's TCP accept
    # for usable egress.
    destination = request.egress_destinations[0]
    script = _preflight_script(
        proxy_host=endpoint.host,
        proxy_port=endpoint.port,
        destination=destination,
        guest_ca_path=request.guest_ca_path,
        probe_metadata=probe_metadata,
    )
    result = await runner.exec(
        ExecCommand.process("python3", "-c", script),
        timeout_s=timeout_s,
    )
    if result.timed_out:
        raise UnsupportedEgressError(
            f"Runner {request.runner_kind!r} failed virtual-egress preflight "
            f"(exit_code={result.exit_code}, timed_out=True)."
        )
    if result.exit_code == _METADATA_ISOLATION_UNSUPPORTED_EXIT_CODE:
        raise UnsupportedEgressCapabilityError(
            runner_kind=request.runner_kind,
            capability="metadata_isolation",
            reason=metadata_isolation_reason
            or (
                "guest-initiated requests reached the link-local metadata endpoint; "
                "the runner's deny-by-default network boundary was absent or ineffective"
            ),
            remediation=metadata_isolation_remediation
            or (
                f"restore {request.runner_kind!r} network enforcement so guest commands cannot "
                "reach link-local metadata, then retry the virtual-egress preflight"
            ),
        )
    if result.exit_code != 0:
        raise UnsupportedEgressError(
            f"Runner {request.runner_kind!r} failed virtual-egress preflight "
            f"(exit_code={result.exit_code}, timed_out={result.timed_out})."
        )
    return datetime.now(UTC)


async def run_setup_commands(
    runner: Runner,
    request: VirtualEgressRunnerRequest,
    *,
    shell: Callable[[str], ExecCommand] = ExecCommand.bash,
) -> None:
    """Stage ``request.setup_files`` and run ``request.setup_commands``; fail on the first error.

    Files are written first into the sandbox working directory as the sandbox
    user through ``runner.exec``, before the first setup command runs. ``shell``
    turns each command string into the command to run through
    ``Runner.exec_system`` (bash by default). Each file write and command is
    bounded by ``request.setup_command_timeout_s``. A file failure names the
    relative path and never its content; a command failure ends with the last
    lines of the command's output, with the environment overlay's values
    redacted and credential shapes masked.
    """

    if request.setup_files:
        await stage_setup_files(
            runner,
            request.setup_files,
            label=f"{request.runner_kind} setup file",
            timeout_s=request.setup_command_timeout_s,
        )
    for command in request.setup_commands:
        result = await runner.exec_system(
            shell(command),
            timeout_s=request.setup_command_timeout_s,
        )
        if result.exit_code != 0 or result.timed_out:
            raise RuntimeError(
                setup_command_failure_message(
                    f"{request.runner_kind} setup command",
                    result,
                    timeout_s=request.setup_command_timeout_s,
                    redactor=SecretRedactor(
                        [value for value in request.env_overlay.values() if value]
                    ),
                )
            )


# Exit codes are the probe's whole protocol so that no guest-controlled text is
# interpreted by the control plane.
AGENT_PRIVILEGE_PROBE_FAILURES = {
    10: "agent commands run with a root user or group id",
    11: "agent commands can gain privileges (no_new_privs is not set)",
    12: "agent commands retain Linux capabilities",
    13: "agent command environment contains AWS credential variables",
    14: "agent commands can read an AWS credentials file",
    15: "agent commands can read the egress proxy transport token",
}
# An AWS credential variable passes only when it holds no real credential: a virtual
# credential stand-in (Cayu's prefix, which no AWS key has) or the fixed placeholder
# secret. Real keys, secrets and session tokens still fail with exit code 13.
AGENT_PRIVILEGE_PROBE_SCRIPT = (
    """
import os, sys
fields = {}
with open('/proc/self/status') as status:
    for line in status:
        key, _, value = line.partition(':')
        fields[key] = value.strip()
ids = [int(part) for part in fields['Uid'].split() + fields['Gid'].split()]
if 0 in ids:
    sys.exit(10)
if fields.get('NoNewPrivs') != '1':
    sys.exit(11)
if any(int(fields.get(name, '0'), 16) for name in ('CapEff', 'CapPrm', 'CapAmb')):
    sys.exit(12)
markers = __MARKERS__
allowed = __ALLOWED__
if any(
    key.startswith('AWS_') and not key.startswith(__ENDPOINT__)
    and any(m in key for m in markers)
    and not (value.startswith(allowed[0]) or value == allowed[1])
    for key, value in os.environ.items()
):
    sys.exit(13)
for path in ('/root/.aws/credentials', os.path.expanduser('~/.aws/credentials')):
    try:
        open(path).close()
    except OSError:
        continue
    sys.exit(14)
if 'CAYU_EGRESS_PROXY_TRANSPORT_TOKEN' in os.environ:
    sys.exit(15)
""".replace("__MARKERS__", repr(AWS_CREDENTIAL_VARIABLE_MARKERS))
    .replace("__ENDPOINT__", repr(AWS_ENDPOINT_VARIABLE_PREFIX))
    .replace("__ALLOWED__", repr((virtual_credential_prefix(), AWS_PLACEHOLDER_SECRET)))
)


async def verify_agent_privilege_boundary(
    runner: Runner,
    *,
    runner_kind: str,
    timeout_s: int,
    remediation: str,
) -> None:
    """Prove agent commands run unprivileged, without AWS credentials or the transport token.

    Raises ``UnsupportedEgressCapabilityError`` for capability
    ``guest_privilege_containment`` naming the first failed check.
    """

    result = await runner.exec(
        ExecCommand.process("python3", "-c", AGENT_PRIVILEGE_PROBE_SCRIPT),
        timeout_s=timeout_s,
    )
    if result.timed_out or result.exit_code != 0:
        reason = AGENT_PRIVILEGE_PROBE_FAILURES.get(
            result.exit_code, "the agent privilege probe did not complete"
        )
        raise UnsupportedEgressCapabilityError(
            runner_kind=runner_kind,
            capability="guest_privilege_containment",
            reason=reason,
            remediation=remediation,
        )


def _preflight_script(
    *,
    proxy_host: str,
    proxy_port: int,
    destination: str,
    guest_ca_path: str,
    probe_metadata: bool,
) -> str:
    return f"""
import socket
import ssl
import os
from urllib.parse import urlsplit

proxy_host = {proxy_host!r}
proxy_port = {proxy_port}
destination = {destination!r}

proxy_url = (
    os.environ.get("HTTPS_PROXY")
    or os.environ.get("https_proxy")
    or os.environ.get("HTTP_PROXY")
    or os.environ.get("http_proxy")
)
if proxy_url:
    parsed_proxy = urlsplit(proxy_url)
    if parsed_proxy.scheme != "http" or parsed_proxy.hostname is None:
        raise RuntimeError("preflight proxy environment must be an HTTP URL")
    proxy_host = parsed_proxy.hostname
    proxy_port = parsed_proxy.port or 80

sock = socket.create_connection((proxy_host, proxy_port), timeout=5)
print("preflight: proxy TCP connected", flush=True)
sock.sendall(f"CONNECT {{destination}}:443 HTTP/1.1\\r\\nHost: {{destination}}:443\\r\\n\\r\\n".encode())
head = b""
while b"\\r\\n\\r\\n" not in head and len(head) < 8192:
    chunk = sock.recv(1024)
    if not chunk:
        break
    head += chunk
if not head.startswith(b"HTTP/1.1 200"):
    raise RuntimeError(f"proxy CONNECT failed: {{head[:200]!r}}")
print("preflight: proxy CONNECT accepted", flush=True)
context = ssl.create_default_context(cafile={guest_ca_path!r})
tls = context.wrap_socket(sock, server_hostname=destination)
tls.close()
print("preflight: proxy TLS completed", flush=True)

def tls_reachable(host, port, server_hostname):
    direct = None
    try:
        direct = socket.create_connection((host, port), timeout=2)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        tls = context.wrap_socket(direct, server_hostname=server_hostname)
    except OSError:
        if direct is not None:
            direct.close()
        return False
    tls.close()
    return True

def http_request_reaches(host, port, request):
    try:
        direct = socket.create_connection((host, port), timeout=2)
    except OSError:
        return False
    head = b""
    try:
        direct.sendall(request)
        while b"\\r\\n\\r\\n" not in head and len(head) < 8192:
            chunk = direct.recv(1024)
            if not chunk:
                break
            head += chunk
    except OSError:
        pass
    finally:
        direct.close()
    try:
        status = int(head.split(b" ", 2)[1])
    except (IndexError, ValueError):
        status = None
    if status is not None:
        print(f"preflight: metadata HTTP status {{status}}", flush=True)
    return True

def metadata_reachable(host, port):
    get_request = b"GET /latest/meta-data/ HTTP/1.1\\r\\nHost: 169.254.169.254\\r\\nConnection: close\\r\\n\\r\\n"
    token_request = b"PUT /latest/api/token HTTP/1.1\\r\\nHost: 169.254.169.254\\r\\nX-aws-ec2-metadata-token-ttl-seconds: 60\\r\\nConnection: close\\r\\n\\r\\n"
    return http_request_reaches(host, port, get_request) or http_request_reaches(
        host, port, token_request
    )

direct_tls_probes = (
    ("1.1.1.1", 443, "one.one.one.one"),
    ("8.8.8.8", 443, "dns.google"),
)
for host, port, server_hostname in direct_tls_probes:
    print(f"preflight: probing direct TLS to {{host}}:{{port}}", flush=True)
    if tls_reachable(host, port, server_hostname):
        raise RuntimeError(
            f"direct egress unexpectedly completed TLS to {{host}}:{{port}}"
        )
if {probe_metadata!r}:
    print("preflight: probing metadata 169.254.169.254:80", flush=True)
    if metadata_reachable("169.254.169.254", 80):
        print("preflight: metadata endpoint reachable", flush=True)
        raise SystemExit({_METADATA_ISOLATION_UNSUPPORTED_EXIT_CODE})
print("preflight: direct egress blocked", flush=True)
""".strip()


DEFAULT_PROXY_SERVER_FACTORY: ProxyServerFactory = TransparentEgressProxyServer
