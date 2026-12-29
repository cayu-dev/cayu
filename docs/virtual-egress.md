# Virtual Egress Credentials

A credential-brokering path for isolated runners. An app (for example a FastAPI
app using Stripe) is configured with a **virtual credential** that looks normal
to the app, while a trusted **egress broker outside the runner** swaps in the
real vault secret on the way to the provider. The runner never receives the real
secret — not in env, files, `/proc`, logs, or on the wire. Isolation strength
still comes from the explicitly selected runner: ordinary Docker containers are
not a secure sandbox boundary.

Choose the backend using the [canonical execution path and host table](execution-capabilities.md#choose-a-sandbox-and-restrict-network-access): Docker locally.
An Agent hosted on Cayu Cloud uses a Cloud sandbox with
[agent broker egress](#cayu-cloud-sandboxes-with-agent-broker-egress), and
Lambda MicroVM is the option in your own AWS account
([runner support](#runner-support)).

## Why not just `secret_env`?

`secret_env` (mode `raw_env`) resolves a vault secret and injects the **raw
value** into the runner workload process environment. Redaction scrubs logs,
but the secret is still *present* in the workload and the agent can read it.
That is a convenience mode, not a security boundary.

## Credential modes

| Mode | Secret readable by agent? | Use for |
| --- | --- | --- |
| `raw_env` | Yes | Trusted local/dev environments. The existing `secret_env`. |
| `trusted_tool` | No | Host-side bounded actions (send one email, create one invoice). |
| `virtual_egress` | No | Normal apps under development that need provider SDKs to work unchanged. |

See `cayu.egress.CredentialMode`. `raw_env` remains fully supported and
backward-compatible; it is simply labeled as *raw secret injection*.

## Security invariant

Stronger than redaction — the property is **non-possession**:

- Vault secret → trusted broker code only.
- Runner workload env → virtual credential only.
- Runner workload network → in an enforced adapter, cannot reach the
  credentialed provider except through the broker.
- **Fail closed:** the virtual-egress environment factory refuses any runner
  family without a registered enforcing adapter (`UnsupportedEgressError`)
  rather than downgrading to raw injection.

## How it works

```
Docker container                 Host (trusted)
  |  HTTPS to https://api.stripe.com
  |  Authorization: Bearer sk_test_cayu_vc_...
  v
Internal Docker network (no internet route)
  |  only reachable egress is the sidecar
  v
Egress sidecar  --->  TransparentEgressProxyServer (per-session CA, TLS MITM)
                        |  TransparentEgressBroker.handle_request:
                        |   1. look up virtual credential (registry)
                        |   2. authorize (HttpEgressPolicy) — DENY happens here,
                        |      before any vault resolve
                        |   3. resolve SecretRef from vault (broker code only)
                        |   4. swap Authorization -> real secret
                        |   5. forward upstream, scrub response
                        v
                      api.stripe.com
```

The host proxy applies fixed resource bounds before expensive or long-lived
work. At most 16 client connections are dispatched by default (the internal
hard ceiling is 64); excess connections receive a fixed `503` response and are
never queued in the worker executor. Each request head is limited to 64 KiB,
with 8 KiB request/header lines, at most 100 headers, and a ten-second absolute
head deadline. Request bodies are buffered for credential substitution and
limited to 128 MiB with a 300-second absolute read window, which fits package
uploads and git pushes. A forwarded request waits for the broker's upstream
deadline plus 30 seconds. The same stop-aware polling bounds transport authentication, TLS
handshake, chunk framing, response writes, and proxy shutdown.

CONNECT is admitted in two stages. The normalized HTTPS destination must first
match a currently active virtual-credential grant or credentialless approved
destination before Cayu sends success or generates a leaf certificate. The
broker retains that coarse admission through leaf generation and the CONNECT
success write. Revocation cancels and drains those admissions before returning,
so queued certificate work cannot outlive its authority. The normal credential,
method, path, query, body, and policy checks still run after TLS termination and
remain the only forwarding authority. Leaf generation is serialized with a
bounded wait; the per-session cache retains at most 128 contexts for 15 minutes,
evicts least-recently-used entries, and removes leaf key/certificate files
immediately after loading them. Built-in upstream reads
stop at their configured response ceiling while bytes arrive and enforce an
absolute total deadline across resolution, dispatch, and streaming. Public
upstream extensions receive the same byte/time limits through a side-effect-free
prepared operation and must provide positive cancellation settlement. At most
16 upstream operations are active by default (hard ceiling 64); excess work is
rejected before dispatch, and cancellation-opaque work remains draining and
capacity-counted until it actually finishes. Credential resolution is likewise
limited to 16 active operations per broker. Teardown cancels every reserved but
undispatched resolution before awaiting any dispatched resolver; disconnected
callers cannot release that capacity until cancellation-opaque resolver work
actually finishes.
Teardown first revokes new
credentialed and credentialless admission, then settles dispatched upstream
operations and credential resolutions, and only afterward waits for their
request leases to drain. The
built-in HTTPX path replaces `Accept-Encoding` with `identity` and decodes a
single supported coding from an origin that compresses anyway, within the same
response byte limit (see below). Its default DNS
lookup runs in an owned helper process, so expiry terminates and reaps the
resolver before returning the timeout. Application-injected HTTPX transports
or destination resolvers carry no inferred cancellation authority and remain
capacity-counted until natural completion. Responses are buffered so the broker
can scrub credentials before the guest sees them (event streams are scrubbed
chunk by chunk instead; see [Streamed responses](#streamed-responses)). The
broker rejects any returned response above its configured limit:
`TransparentEgressBroker(upstream_max_response_bytes=...)` defaults to 256 MiB
and accepts up to the 2 GiB hard ceiling, and
`upstream_total_timeout_s` (default and maximum one hour) bounds each
upstream request including its body. The default HTTPX upstream takes both
values from the broker; a supplied `HttpxUpstream` keeps its own ceilings, and
the smaller limit applies. A broker runs at most `max_active_upstream_operations`
upstream requests at once (default 64, at most 512); one more is refused with
503 `upstream_capacity_exhausted` rather than queued. `VirtualEgressEnvironmentFactory`
and `SandboxCodingEnvironmentFactory` accept all three and pass them to every
session broker they create. The Docker adapter's proxy serves at most
`DockerEgressAdapter(proxy_max_connections=...)` guest connections at once
(default 64, at most 512) and refuses one more; each open connection holds a
proxy worker thread.

Buffered responses also draw on an `EgressResponseBufferBudget` (default 1 GiB,
at most 64 GiB), which bounds the bytes held at once. A broker built directly
gets its own budget (`response_buffer_budget_bytes=`) or shares one passed as
`response_buffer_budget=`. `VirtualEgressEnvironmentFactory` creates one budget
and shares it across every session broker it creates; pass the same
`response_buffer_budget=` to several factories to bound them together. A budget
must hold at least one largest response, so it cannot be smaller than the
upstream or browser response limit. A reservation covers the decoded body, any
retained encoded input, and the next bounded decode step (at most 1 MiB ahead),
and is taken before that memory is allocated. Secret scrubbing reserves any
growth of the body before building the expanded copy (the brief overlap of the
two copies is not counted), and the reservation then settles to the body
actually handed on. Through the proxy server it lasts
until the body has been written to the guest or dropped; through
`handle_request` it ends when that call returns. A request that would exceed the
budget is refused with 503 `upstream_capacity_exhausted` instead of growing host
memory. Custom upstreams receive the reservation as
`EgressUpstreamLimits.response_buffer` and call `reserve_to(total_bytes)` before
holding more (it is thread-safe); the broker also reserves whatever body a
custom upstream returns.

Response scrubbing projects each body
replacement before allocating it and rejects redaction that would expand the
body beyond the same ceiling. It replaces every byte form in which the broker
may have sent the credential: its UTF-8 bytes and, for a credential with
non-ASCII characters, its Latin-1 bytes, which is how the built-in upstream
sends header values. Streamed bodies and response headers are scrubbed for the
same forms. Redaction can only find a credential in identity bytes, so every
credentialed upstream request asks for identity content encoding, and a custom
upstream response to a credentialed request whose body still carries a
non-identity `Content-Encoding` is refused with 502 `unsupported_content`
rather than forwarded unscrubbed. The built-in upstream decodes such bodies
before scrubbing, as described below. Proxy
diagnostics use fixed codes and never reflect request targets, headers, or
values. Chromium's opaque
`ERR_TUNNEL_CONNECTION_FAILED` signal is reported as `fetch_failed`; only an
observed broker response can distinguish policy denial from capacity or proxy
failure.

The HTTPX upstream preserves repeated `Set-Cookie` fields in wire order through
broker scrubbing and proxy delivery; they are never comma-joined (including
cookies with an `Expires` date containing a comma). Custom upstreams use
`CapturedResponse.set_cookie_headers`, an ordered sequence of at most 64 HTTP
field values totalling at most 64 KiB. Resolved workload secrets are scrubbed
from these values just like other response headers. Invalid or oversized values
in this sequence fail closed. A single `Set-Cookie` entry in `headers` remains supported
and precedes the separate sequence if both are supplied.

In the explicitly selected Docker topology shown above, direct egress is blocked
by construction: the container joins an `--internal`
Docker network with no route to the internet, so the only reachable egress is a
dual-homed sidecar that forwards to the in-process broker. The network is
created with `com.docker.network.bridge.inhibit_ipv4=true` and without IPv6, so
the Docker host has no address on it and the container cannot reach host
services through a gateway address. With `workload_restrictions`, the adapter
also verifies that from the container's network namespace before it returns
the runner. This network control does not turn the container into a secure
sandbox boundary.

### Streamed responses

Server-sent events (`text/event-stream`) and newline-delimited JSON
(`application/x-ndjson`) responses are forwarded through the proxy server as
they arrive instead of being buffered, so a long streamed model call keeps
delivering events to the guest and does not hit the client's idle deadline.
The request goes through the same credential, policy and authority checks
before dispatch; a denied request never reaches the upstream. The response head
gets the same header and `Set-Cookie` checks and scrubbing as a buffered
response, and any response those checks would refuse, or any encoded,
`HEAD`, `204`, `205` or `304` response, is buffered instead so it keeps its
specific denial. Each chunk is scrubbed before it is forwarded; only bytes that
could begin a secret split across two chunks are held back until the next chunk
shows whether they do. The response byte limit applies to the bytes received
and to the bytes forwarded, and at most 256 KiB of scrubbed bytes wait for a
slow client before the broker pauses reading, so a streamed response holds only
that window against the buffer budget. The reservation lasts until the proxy has
taken every queued chunk, even after the upstream has finished. The total upstream deadline still
bounds the whole stream.

The proxy writes a streamed body with chunked transfer encoding (HTTP/1.1
requests only; HTTP/1.0 requests stay buffered). When the byte limit or buffer
budget is exceeded, authority is revoked, or the upstream fails part-way, the
proxy closes the connection without the terminal chunk, so the client reports
an incomplete body rather than accepting a truncated one. The broker records
one decision per streamed request after the body ends: allowed when it
completed, or a denial with the usual error code (`oversized_response`,
`timeout`, `upstream_capacity_exhausted`, `client_disconnected` and so on) when
it stopped. A stream cancelled part-way, because the client disconnected or the
proxy shut down or timed out, is recorded as a denial with `client_disconnected`,
`proxy_shutting_down` or `proxy_broker_timeout`. A client that disconnects cancels the upstream call; an upstream
that cannot be cancelled stops at its next chunk.
Calls to `handle_request` itself always return a buffered response.

A custom upstream can stream through the same seam: when
`EgressUpstreamLimits.response_stream` is set, it offers the response head to
`EgressResponseStream.start`, and if that returns `True` it passes each body
chunk to `write` and returns the head with an empty body. Upstreams that ignore
`response_stream` keep the buffered behavior.

## API shape

Most apps use the root-level setup API: `CredentialMode`, `HttpEgressPolicy`,
`ApprovedEgressDestination`, `VirtualCredentialSpec`, and
`VirtualEgressEnvironmentFactory`.

Execution suitability is a separate public contract. Configure
`ExecutionRequirements.trusted()` for an explicitly trusted container or
`ExecutionRequirements.untrusted()` for model-authored code when registering
the agent workload. The selected environment factory and final runner must
provide matching `ExecutionCapabilityEvidence`; Cayu evaluates it before
resource creation, before committing a directly returned runner's reconnect
identity, and again after workspace binding immediately before exposing the
live environment.
Docker's adapter explicitly reports secure isolation as unsupported, so
`ExecutionRequirements.untrusted()` cannot be used to relabel Docker virtual
egress as a sandbox. E2B, Lambda microVM, and third-party
integrations must each publish their own capability evidence rather than being
trusted because of their provider name.

Evidence strictness can vary by required capability. For example, keep the
untrusted preset's `available` default while requiring the deny-by-default
network preflight to remain live and fresh:

```python
from cayu.environments import ExecutionEvidenceOverride, ExecutionRequirements

execution_requirements = ExecutionRequirements.untrusted(
    evidence_overrides=(
        ExecutionEvidenceOverride(
            capability="deny_by_default_network",
            minimum_evidence="live_verified",
        ),
    )
)
```

Lower-level extension points live under `cayu.egress` and `cayu.egress.runtime`:
custom `EgressPolicy` implementations, `SandboxEgressAdapter` registrations,
proxy exposure adapters, and the broker/proxy contracts used by adapters. Each
egress adapter also creates its matching runner, so enforcement cannot be
prepared and then accidentally discarded by an unrelated runner factory. Keep
provider-specific business authorization in the app, provider-scoped
credentials, or a custom policy.
Supported credential shapes are closed for now: `stripe_bearer`,
`opaque_bearer`, `opaque_token`, `opaque_x_api_key`, `opaque_x_goog_api_key`
and `aws_sigv4` ([AWS request signing](#aws-request-signing)).
`opaque_token` carries an opaque secret as `Authorization: token …`; see the
[GitHub CLI recipe](recipes/github-cli-virtual-egress.md) for the executable
proof and its compatibility boundary. `opaque_x_api_key` and
`opaque_x_goog_api_key` carry the whole key in an `x-api-key` or
`x-goog-api-key` header, as Anthropic's and Google's Gemini APIs take it: the
workload's SDK sends the virtual value there and the broker forwards the real
key in the same header.

A credential kind sees the whole outbound request, not only its headers: after
the policy check it may refuse a request shape before the vault is called (400
`unsupported_credential_use`), and once the secret is resolved it gets the
request as it will be sent, with the broker's final `Host` and
`Accept-Encoding: identity`, and the broker's clock, and returns the complete
headers and every value to scrub from the response. A vault failure answers 502
`credential_resolution_failed`, and a failure to apply the resolved value 502
`credential_application_failed`, so a workload can tell them from a policy
denial. See [runtime contracts](runtime-contracts.md) for the exact order.

Install the TLS/Docker pieces with the optional extra:

```
pip install 'cayu[egress]'   # Docker; adds cryptography
# For Lambda MicroVM, include the AWS SDK too:
# pip install 'cayu[aws,egress]'
```

### Trusting a broker CA for Cayu provider calls

When the Cayu model-provider client itself runs behind a TLS-intercepting
virtual-egress broker, the trusted runtime can set
`CAYU_PROVIDER_CA_BUNDLE=/path/to/session-ca.pem`. Cayu's built-in HTTP
provider transports then augment their normal certifi roots with that PEM
bundle. The setting is read when the shared provider client is created, and an
unreadable or invalid bundle fails closed instead of disabling verification.

This is a trusted deployment input, not an agent-controlled provider option.
Give an isolated workload a read-only per-run CA file, set the variable from
the orchestrator, and continue enforcing destination and credential policy in
the broker. Cayu deliberately does not infer this provider-specific trust from
generic `SSL_CERT_FILE` or `REQUESTS_CA_BUNDLE` variables.

## Runtime integration (CayuApp)

`virtual_egress` is a first-class, session-lifecycle-managed mode via
`VirtualEgressEnvironmentFactory` (`cayu.egress.runtime`). Register it as an
environment factory; per session it mints grants, stands up the broker plus the
explicitly selected enforced runner, and tears everything down at session end
(the workspace binding's
`finalize` hook — which the runtime already calls — revokes grants, removes the
network/sidecar, and stops the proxy).

Credential `env_name` values must be unique. Duplicate names are rejected at
factory construction so the sandbox cannot receive one virtual value while the
broker minted several ambiguous grants.

A credential's `destinations` are the exact hosts it may be presented to, one
or more: an API spread across hosts (per service or per region) takes one
credential for all of them. The broker admits CONNECT and requests to any of
them, and the durable authority records one binding per host. There is no
suffix or wildcard form, because a provider's shared domain can include hosts
that its other customers control.

Credential destinations and policy hosts are bare hostnames, not URL or
authority strings. Cayu canonicalizes case and a trailing DNS dot consistently
across configuration, capture, policy, DNS, TLS SNI, and the HTTP `Host` header.
Schemes, user information, paths, queries, fragments, embedded ports, IP
literals, whitespace, and invalid DNS labels are rejected before any vault
secret is resolved. Use the explicit upstream route mapping when a logical
credential hostname must reach a private service origin.

`allowed_endpoints` admits exact `(method, path)` pairs. When an API's paths
carry identifiers, or a package index serves one path per file, name
`(method, prefix)` pairs in `allowed_path_prefixes` instead: each admits the
prefix and every path beneath it on a path-segment boundary, so `("GET",
"/v1/items")` admits `/v1/items/42` but not `/v1/itemsx`, and `("GET", "/")`
admits every path for that method. A path admitted by a prefix must be
unambiguous: no `.` or `..` segment, `;`, `//`, `\` or double encoding, plain
or percent-encoded, and its percent-decoded form must stay beneath the prefix
and outside every denied prefix. Matching is case-sensitive, as it is for
`denied_prefixes`. `denied_prefixes` win over both lists, and a policy needs at
least one endpoint or prefix. The egress authority records each prefix as a
prefix operation, so swapping an exact path for a prefix that covers it compares
as wider, and the reverse as narrower.

```python
from cayu import AgentSpec, CayuApp
from cayu.environments import EnvironmentSpec, ExecutionRequirements
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.egress import HttpEgressPolicy, VirtualCredentialSpec, VirtualEgressEnvironmentFactory
from cayu.vaults import SecretRef, StaticVault
from cayu.egress import VIRTUAL_EGRESS_EVENT_TYPES

app = CayuApp()
vault = StaticVault({"stripe_test_key": "sk_test_..."})
egress_identity = ExecutionProfileBehaviorIdentity(
    name="acme:billing-virtual-egress",
    behavior_version="1",
    implementation_version="2026.08.18.1",
)
factory = VirtualEgressEnvironmentFactory(
    resolver=vault,                              # resolves the real SecretRef, broker-side only
    policies={"stripe-example": HttpEgressPolicy(
        name="stripe-example",
        allowed_hosts=["api.stripe.com"],
        allowed_endpoints=[("POST", "/v1/customers")],
    )},
    credentials=[VirtualCredentialSpec(
        env_name="STRIPE_SECRET_KEY",
        secret=SecretRef(name="stripe_test_key"),
        destinations=["api.stripe.com"],
        policy_name="stripe-example",
    )],
    runner_kind="docker",                      # explicit trusted container selection
    image="cayu-egress-fastapi-stripe:demo",     # FastAPI + Python HTTP client
    event_emitter=app.scoped_event_emitter(
        event_types=VIRTUAL_EGRESS_EVENT_TYPES,
    ),                                          # stream only virtual-egress audit events
    execution_profile_identity=egress_identity,
)
app.register_environment_factory(
    EnvironmentSpec(name="billing", execution_profile_identity=egress_identity),
    factory,
    default=True,
)
app.register_agent(
    AgentSpec(name="billing-agent", model="claude-sonnet-4-6"),
    execution_requirements=ExecutionRequirements.trusted(),
)
```

Sessions on that environment run in the explicitly selected Docker container
with `STRIPE_SECRET_KEY` set to the virtual credential; the real key is swapped
in only by the broker.
The shared execution-profile declaration makes the configured factory and the
environment contract comparable across workers without fingerprinting credentials.
Advance its versions whenever adapter, policy, workspace, runner, or egress
behavior changes; omit it to keep an opaque configuration process-local.
Grant revocation is enforced against in-flight broker requests: teardown marks
the grant revoked, waits for active request leases to drain, and the broker
re-checks liveness after vault resolution before forwarding upstream.

### Fixed environment variables

A sandbox gets the adapter's own variables (its proxy and CA settings) and one
variable per virtual credential. When a tool also needs a companion setting (a
region, a placeholder secret its SDK insists on before it will send a request,
a switch that turns off a metadata lookup), pass it in `environment`:

```python
factory = VirtualEgressEnvironmentFactory(
    ...,
    environment={"EXAMPLE_REGION": "eu-west-1", "EXAMPLE_METADATA_DISABLED": "true"},
)
```

The variables are set in every sandbox the factory creates, after the
adapter's and before the credentials', and are kept across authority renewal
and cutover. They are plain configuration, never secrets: the broker never
swaps them, and the factory refuses a value in the virtual credential
namespace or an AWS key, secret or session token (any `AWS_*` credential
variable other than `AWS_SANDBOX_ENVIRONMENT`'s placeholder secret). A name
that is also a credential's `env_name` is refused when the factory is built; a name the adapter's binding sets is refused when
the sandbox is prepared, before a runner is created.
`SandboxCodingEnvironmentFactory` takes the same `environment`.

### AWS request signing

An unmodified AWS SDK in a sandbox can call AWS with an `aws_sigv4` credential.
The sandbox's `AWS_ACCESS_KEY_ID` is the virtual stand-in and its secret a
placeholder, so the SDK signs every request with values that are worth nothing;
the broker recognizes the stand-in in the `AWS4-HMAC-SHA256` header's
`Credential=`, discards the SDK's signature and signs the request as it will be
sent with the real credential, at the broker's clock:

```python
from cayu.egress import AWS_SANDBOX_ENVIRONMENT, HttpEgressPolicy, VirtualCredentialSpec

hosts = ["ce.us-east-1.amazonaws.com", "ec2.us-east-1.amazonaws.com"]
factory = VirtualEgressEnvironmentFactory(
    ...,
    resolver=vault,
    policies={"aws-read": HttpEgressPolicy(
        name="aws-read",
        allowed_hosts=hosts,
        allowed_path_prefixes=[("GET", "/"), ("HEAD", "/"), ("POST", "/")],
    )},
    credentials=[VirtualCredentialSpec(
        env_name="AWS_ACCESS_KEY_ID",
        secret=SecretRef(name="aws-reader"),
        destinations=hosts,
        policy_name="aws-read",
        credential_kind="aws_sigv4",
    )],
    environment={**AWS_SANDBOX_ENVIRONMENT, "AWS_DEFAULT_REGION": "us-east-1"},
)
```

- The resolved value is JSON, `{"access_key_id": ..., "secret_access_key": ...,
  "session_token": ...}` (`session_token` optional). Use a resolver that returns
  the current role session in this form, or a vault holding a static key.
- One credential covers every host in `destinations`. The region and service are
  the ones the SDK put in its credential scope: they only pick the signing key,
  AWS checks them against the endpoint, and the grant has already admitted the host.
- The broker always hashes the body it sends, so it never sends `UNSIGNED-PAYLOAD`;
  it signs the headers the SDK signed, every `x-amz-*` header, `Content-Type` and
  `Content-MD5`, never `Accept-Encoding`, and adds `X-Amz-Security-Token` itself.
- The key id, secret and token are scrubbed from every response, since AWS error
  bodies can echo them.
- Refused with 400 `unsupported_credential_use` before the vault is called: SigV4A
  (`AWS4-ECDSA-P256-SHA256`), streaming payloads (`STREAMING-*` content hashes,
  `aws-chunked`), a malformed credential scope, a request signed in both its header
  and its query, a signed header that is not ASCII, and presigned URLs whose
  `X-Amz-Credential` is a stand-in (a presigned URL that worked would carry a real
  signature wherever it is handed).
- The policy decides hosts and methods; the IAM role behind the credential decides
  which operations succeed. The broker scrubs only the values it signed with, so a
  response that carries other credentials reaches the workload intact. Leave out
  of the role, and of the policy's hosts where you can, every operation that returns
  one: STS calls that issue credentials (`GetSessionToken` needs no permission with
  an IAM user's own key, so don't grant STS to a static key), and reads of secrets,
  parameters, environment variables or user data.

`AWS_SANDBOX_ENVIRONMENT` sets the placeholder secret,
`AWS_EC2_METADATA_DISABLED=true`, and `AWS_REQUEST_CHECKSUM_CALCULATION=when_required`,
so the SDK sends an S3 upload as one payload instead of `aws-chunked` with trailing
checksums, which the broker can't re-sign. The agent privilege probe treats an `AWS_*`
credential variable as a credential unless it holds a virtual stand-in or that
placeholder, so a sandbox with an `aws_sigv4` credential passes it, and a real
key, secret or session token still fails it.

`aws_endpoint_hosts(services, regions, *, s3_buckets=())` (`cayu[aws]`) builds the
host list from the AWS SDK's own endpoint rules instead of a table you keep:
`services` are boto3 client names, each bucket in `s3_buckets` adds its
virtual-hosted name, and an endpoint override configured on the machine is
ignored. If the sandbox's SDK resolves a host the list lacks, the broker denies it
with "Destination not bound to grant.", so the mismatch shows.

One egress authority holds at most 256 bindings: one per destination of each
credential and one per approved destination. Credentials that differ only in their
`env_name` share theirs. A broad service list over many regions
can need more. The factory then raises `EgressBindingLimitError`, a `ValueError`
whose `needed`, `credential_bindings`, `approved_destination_bindings` and `limit` say
how far over it is; drop destinations, or split them between environments.

Each request's `egress.request.authorized` or `egress.request.denied` event also
names the AWS service and region from the credential scope (`aws_service`,
`aws_region`) and, where the request names one, the operation (`aws_operation`:
`X-Amz-Target`'s part after the last `.`, or a form body's `Action`; REST requests
have none, their method and path say it), so an application can count and price
its AWS requests from its own event stream.

### Credentialless approved destinations for coding agents

An approved destination can use the same enforced egress network without a
secret. This is useful when a coding agent needs one public documentation page,
source archive, or package-registry endpoint but must not receive general
internet access. `ApprovedEgressDestination` is structurally separate from
`VirtualCredentialSpec`: it has no `SecretRef`, mints no virtual value, adds no
guest environment variable, and never calls a resolver.

This complete environment registration permits exactly one Python documentation
request and denies other hosts, paths, methods, ports, direct IPs, and metadata
access through the same adapter boundary:

```python
import asyncio

from cayu.egress import ApprovedEgressDestination, HttpEgressPolicy, VirtualEgressEnvironmentFactory
from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import EnvironmentSpec
from cayu.tools import ExecCommandTool
from cayu.providers import OpenAIProvider

app = CayuApp()
factory = VirtualEgressEnvironmentFactory(
    policies={
        "python-asyncio-doc": HttpEgressPolicy(
            name="python-asyncio-doc",
            allowed_hosts=["docs.python.org"],
            allowed_endpoints=[("GET", "/3/library/asyncio.html")],
        )
    },
    approved_destinations=[
        ApprovedEgressDestination(
            destination="docs.python.org",
            policy_name="python-asyncio-doc",
            protocol="https",
            port=443,
        )
    ],
    credentials=[],
    runner_kind="docker",  # explicit trusted container selection
    # No resolver is required because this environment has no credentialed route.
    image="python:3.13",
)
app.register_environment_factory(
    EnvironmentSpec(name="coding-sandbox"),
    factory,
    default=True,
)
app.register_provider(OpenAIProvider(), default=True)  # reads OPENAI_API_KEY
app.register_agent(
    AgentSpec(
        name="builder",
        model="gpt-5.4-mini",
        system_prompt="Use the shell tool to inspect approved public documentation.",
    ),
    tools=[ExecCommandTool()],
)


async def main() -> None:
    request = RunRequest(
        agent_name="builder",
        session_id="bounded-docs-demo",
        messages=[
            Message.text(
                "user",
                "Use python3 and urllib.request to fetch "
                "https://docs.python.org/3/library/asyncio.html, then show that "
                "https://example.com is denied.",
            )
        ],
    )
    async for event in app.run(request):
        print(event.type, event.payload)


asyncio.run(main())
```

Cayu v1 intentionally supports only broker-terminated HTTPS on port 443 for
credentialless declarations. A redirect response is returned to the guest
client normally; if the client follows it, the resulting request passes through
the broker again and the target must have its own declaration and policy. Cayu
does not infer or auto-approve mirrors, CDNs, package dependencies, or other
transitive hosts. Caller-provided headers, including `Authorization`, are
forwarded unchanged on a credentialless route; Cayu neither invents nor rewrites
authentication there.

Before the default upstream opens a socket, Cayu resolves the approved hostname
once, rejects every non-global, loopback, link-local, multicast, reserved, or
unspecified result, and connects to one validated address while preserving the
original HTTP `Host` and TLS SNI names. This pins the authorization decision to
the connection target and prevents DNS rebinding to private networks or cloud
metadata. Application-owned `HttpxUpstream(routes=...)` mappings are an explicit
trusted-control-plane override for private service origins; they still reject
loopback, link-local/metadata, multicast, reserved, and unspecified addresses.
The default upstream requests identity content encoding, retains at most 256 MiB
of response data within a 600-second total deadline, and rejects larger
responses. Applications that construct `HttpxUpstream` explicitly can select a
lower limit or raise it as far as the hard 2 GiB ceiling; the broker applies the
smaller of its own and the upstream's limits. Browser traffic keeps a separate
64 MiB default (`browser_max_response_bytes`). Some origins, such as the Internet Archive, return a
stored coding regardless of that request. When the response carries exactly
one `Content-Encoding` of `gzip` (or `x-gzip`), `deflate`, `br`, or `zstd`,
the upstream reads the raw body and decodes it while streaming. Both the bytes
received and the decoded bytes count against the same response limit, and
every decoder call is capped at one byte more than the remaining allowance, so
a decompression bomb fails with the ordinary oversized-response error before
its expansion is buffered. Brotli emits whole output blocks, so its discarded
overshoot is bounded by one block of under 32 KiB. The returned response
contains the decoded body without `Content-Encoding`, and the proxy writes a
`Content-Length` equal to the decoded length. `gzip`, `x-gzip`, and `deflate`
(zlib-wrapped or raw) are always available; `br` requires the optional
`brotli>=1.2.1` package and `zstd` requires Python 3.14's `compression.zstd`,
because only those decoders can cap their output per call. An unknown,
stacked, or unavailable coding is still rejected with `unsupported_content`
before the body is read, and a malformed or truncated encoded body fails with
`fetch_failed`.

Zstandard history windows are capped separately at the response limit rounded
up to a power of two (with a 1 KiB minimum), including every concatenated frame.
Frames requiring a larger window fail with `oversized_response` before that window
is allocated. Codec bookkeeping is separate from the decoded-byte allowance.
Deflate may retain received bytes, bounded by the same response limit, while
trying the zlib-wrapped interpretation; if that interpretation fails, it
discards its output and replays the input through the bounded raw decoder.

An application-owned `HttpxUpstream(destination_resolver=...)` callable can
refuse a host as a deliberate policy decision by raising
`EgressDestinationDeniedError(reason)` from `cayu.egress`:

```python
from cayu.egress import EgressDestinationDeniedError, HttpxUpstream

async def resolve(host: str, port: int) -> list[str]:
    if host in EXCLUDED_HOSTS:
        raise EgressDestinationDeniedError("Benchmark answer sources are excluded.")
    return await resolve_public(host, port)

upstream = HttpxUpstream(destination_resolver=resolve)
```

The broker answers `403` with `error_code="destination_denied"`, puts the reason
in the denial body and the `egress.request.denied` audit event, and never
contacts the upstream. Clients can therefore treat the refusal as final instead
of retrying it. The reason must not contain secrets; Cayu normalizes it to
printable single-line text of at most 200 characters. A resolver `OSError` keeps
the `502` `dns_failure` response, and other resolver exceptions remain `502`
upstream failures.

Credentialed and credentialless declarations can be combined in one factory.
The adapter receives the union of their hostnames for enforcement preflight,
while only `VirtualCredentialSpec` entries create guest credential values. A
factory with neither kind is rejected before adapter allocation, so an empty
configuration opens no proxy or network capability.

### JavaScript-rendered `web_fetch` in an admitted runner

The stable `web_fetch` input and result contract can use a browser without
starting Chromium in the Cayu server process. Build the versioned worker image
in [`examples/browser_fetch`](../examples/browser_fetch/README.md), select it in
a virtual-egress environment, and opt the tool into
`BrowserWebFetchAdapter`. The adapter sends a bounded, versioned JSON request to
the environment's admitted runner. Playwright, Chromium, its temporary profile,
and its per-invocation trust database exist only inside that runner.
Ordinary pages return compact readable text. Links, tables, forms, navigation
landmarks, and interactive labels—including controls in open shadow
roots—select a bounded accessibility snapshot so their relationships are not
flattened away. Trusted model-facing metadata and the structured result both
identify the selected representation and truncation state.
Before extraction, the worker freezes page-authored JavaScript and reads the
stable document through a browser-owned isolated world, so page-defined getters
and prototype overrides cannot bypass the node ceiling or change the evidence
while it is being captured. The worker aggregates at most 32 admitted frame
documents in stable tree order, labels every frame section with its URL, and
applies the configured DOM/content limits as page-wide totals rather than
per-frame allowances. Frame topology or navigation changing during inspection
fails closed. Chromium-ignored frame subtrees remain inside frame, network, and
DOM-node limits but are excluded from representation selection and output.

```python
from cayu.egress import ApprovedEgressDestination, BrowserEgressPolicy, VirtualEgressEnvironmentFactory
from cayu import AgentSpec, CayuApp
from cayu.tools import BrowserWebFetchAdapter, ScreenshotPageTool, WebFetchTool
from cayu.environments import EnvironmentSpec, ExecutionRequirements
from cayu.artifacts import S3ArtifactStore
from cayu.egress.docker_adapter import DockerEgressAdapter

browser_hosts = ("docs.example.com", "static.example.com")
factory = VirtualEgressEnvironmentFactory(
    policies={
        "product-docs": BrowserEgressPolicy(
            name="product-docs",
            allowed_hosts=browser_hosts,
            allowed_path_prefixes=["/guides", "/assets"],
            denied_prefixes=["/guides/internal"],
        )
    },
    approved_destinations=[
        ApprovedEgressDestination(
            destination=host,
            policy_name="product-docs",
        )
        for host in browser_hosts
    ],
    credentials=[],
    adapter=DockerEgressAdapter(
        seccomp_profile="/absolute/path/to/browser_fetch/seccomp_profile.json",
    ),
    image="cayu-browser-fetch:19-playwright-1.62.0",
    artifact_store=S3ArtifactStore("production-artifacts"),
)

app = CayuApp()
app.register_environment_factory(
    EnvironmentSpec(name="browser-docs"),
    factory,
    default=True,
)
app.register_agent(
    AgentSpec(name="docs-agent", model="gpt-5.4-mini"),
    tools=[
        WebFetchTool(adapter=BrowserWebFetchAdapter()),
        ScreenshotPageTool(),
    ],
    execution_requirements=ExecutionRequirements.trusted(),
)
```

`BrowserEgressPolicy` permits only body-free `GET` and `HEAD` requests. Denied
prefixes take precedence over allowed prefixes, and prefix matching observes
path-segment boundaries after one strict percent-decoding pass. Policy prefixes
use decoded canonical paths; malformed escapes, residual escapes, repeated path
separators, backslashes, semicolon path parameters, controls, and dot segments
fail closed. Every document,
redirect, script, stylesheet, image, and font host must be declared by the
application; the browser never derives new authority from page content. Broker
denials are returned through a
reserved internal header which upstream responses cannot spoof. Browser-policy
upstream requests ask for identity content encoding. The built-in upstream
decodes a single supported coding within the browser byte limit, as described
above, so the guest never receives encoded bytes; a custom upstream response
that still carries a non-identity `Content-Encoding` is rejected.

The worker requires matching protocol, worker, and Playwright versions; a
non-root guest; Chromium's sandbox; the managed HTTPS proxy and session CA; and
current runner evidence for deny-by-default networking, brokered egress,
confirmed cancellation, and confirmed cleanup. Missing or stale evidence fails
before dispatch. There is no host-HTTP or host-Playwright fallback. Response
bytes, selected content, frame documents, aggregate composed-DOM nodes,
accessibility-tree depth, requests, redirects, command output, and elapsed time
all have independent limits. The worker owns exactly one page; an unexpected
popup or other secondary page fails the operation instead of creating an
unmetered network surface. `ScreenshotPageTool` adds application-owned viewport,
full-page dimension, pixel, and PNG-byte ceilings on the same path. It requires
the factory's `artifact_store`, stores only a session-scoped PNG, and returns a
provider-neutral image attachment without placing worker base64 in model-facing
text or structured output.

Each temporary browser profile has a separate cleanup guardian before page
execution begins. The guardian receives no application environment or
credentials, waits on a parent-owned pipe, and deletes only the worker-owned
profile when the invocation releases it or the worker exits. Normal completion
waits for that deletion within a reserved part of the same request deadline. A
blocked deletion has its own guardian deadline; the worker also sends the
guardian `SIGKILL` and makes a bounded reap attempt without blocking the event
loop. Any deletion or reap that cannot settle returns `cleanup_failed` instead
of claiming that the temporary profile was removed. Managed Docker runners use
Docker's minimal init as PID 1 so a guardian orphaned by a worker crash is
reaped after cleanup instead of accumulating as a zombie. Other admitted
runners that advertise confirmed cleanup must provide an equivalent reaper or
supervisor contract.

Docker is useful for the executable network-boundary proof and trusted
development, but its adapter deliberately does not claim untrusted-code
isolation. A production deployment that treats fetched pages as hostile should
select an admitted sandbox runner which supplies the same image and worker
protocol with the stronger isolation evidence its application requires.

Credentialless authorization also requires a session-isolated broker transport.
Docker provides this automatically: its dual-homed sidecar listens only on the
random per-session internal network, and authenticates every sidecar-to-broker
connection through a private host-mounted credential file. That transport
credential is never mounted or injected into the container. A host/LAN peer
cannot use the broker listener, and an unrelated container on Docker's shared
bridge cannot use the sidecar.

Lambda MicroVM provides it in `metadata_isolation="required"` mode. Every
MicroVM behind an egress connector can reach the proxy's private address, so
each session's listener requires a per-session transport token in an
authenticated tunnel before any request. The token travels to the MicroVM's
root sidecar in the command environment; the sidecar removes it from agent
commands and its relay presents it on every connection it forwards. Another
MicroVM on the same connector, or an agent without the relay, cannot use the
listener. In `unverified` mode there is no such relay and credentialless routes
fail closed.

There is no default runtime path. Every factory must receive an explicit
`adapter` or `runner_kind`; a registry-backed selection must name a registered
adapter. Omitted and unsupported selections fail before grants, proxies,
runners, or workspaces are created. `runner_kind="docker"` selects ordinary
Docker container execution and is intended for trusted development, CI,
conformance, and packaging. It is never an implicit fallback for untrusted code.
E2B integrations use registered `SandboxEgressAdapter`
implementations that both prepare the proxy and create the matching network-restricted runner. Remote/raw
proxy exposures have an additional credentialless requirement described below.

### Managed runner and workspace composition

Pass `workspace_factory` when tools need files inside the enforced runner. The
factory receives the lifecycle-managed public `Runner`, not the raw provider
runner, and may return a `Workspace` synchronously or asynchronously. When
`workspace_factory` is set and `inner_binding` is omitted,
`VirtualEgressEnvironmentFactory` uses `NativeBinding`: workspace and command
operations target the same sandbox, and the runtime exposes both through
`ToolContext`. Cayu verifies that a native workspace is bound to the managed
runner it supplied. To attach a durable workspace outside the sandbox instead,
pass an explicit non-native `inner_binding` (for example `SyncBinding`) that
defines how the two resources compose.

Provider-native workspaces request a narrow typed capability from the managed
runner. That capability exposes only native filesystem operations and stable
sandbox identity; it has no `close()` method and cannot bypass environment
finalization. Runner-backed workspaces retain the managed runner privately and
prove their binding by identity without publishing a runner accessor. Finalization
first fences new managed command dispatch, revokes grants, and drains commands
that were admitted before the fence. The exact binding owner then finalizes the
workspace while its runner-backed target remains readable, after which Cayu
closes the provider runner, proxy/network, and session CA. A failed sync retains
that readable target, its baseline, and its exact owner so a retry can converge
partial copies or deletions before teardown. A managed runner accepts only one
active stateful workspace binding; a second or overlapping admission fails
before the inner binding can mutate a target.
For a copy binding that retains target ownership, adapter finalization must
return positive evidence that provider-side workspace mutations are quiescent.
A detached but still-running sandbox does not satisfy that contract; Cayu
escalates it to a stop/removal before releasing the copy binding's exact owner.
Managed commands already dispatched through the lifecycle runner are included
because the authoritative sync waits for them to return and, when a provider
reports deferred command cleanup, for the runner's positive settlement proof.
Missing or uncertain proof retains the exact owner and requires explicit
operator verification before execution is reopened. Cancellation during that
drain is republished only after the admitted work settles. Control-plane
commands used by synchronization bypass the workload fence but remain under
the same settlement accounting. If command cleanup already terminated the
sandbox and made the target unreadable, Cayu retires the unusable generation
after provider quiescence while preserving the sync failure. Independently
detached guest processes are outside dispatch accounting; applications must
not start such processes when their later filesystem effects must be durable.
Before workspace binding, applications may close the managed runner directly.
Once a stateful copy binding is active, they must finalize the environment
binding (the normal `CayuApp` lifecycle); direct runner close waits only for
that binding-owned synchronization and cannot replace it. Applications must
not retain or close a raw provider runner.

The managed runner names the sandbox behind it, so an application can record which one
ran a command: `runner.sandbox_id` is the backend's id for it, and for a Cayu Cloud
sandbox `runner.sandbox` is Cloud's record (`SandboxRecord`), as last read. A backend
without one raises `AttributeError`; a Docker container has `runner.name` instead.

### Governed authority changes between invocations

An egress policy is now a versioned execution-profile component, not just a
factory construction detail. The component is immutable and secret-free. It
records the generation, trusted source and scope, policy version, bounded
host/method/path semantics, credential *kind* and binding identity, runner kind,
and adapter cutover strategy. It never records a virtual credential, resolved
secret, proxy bearer token, CA private key, or provider payload.

This separates a request from authority. Agent output may propose that later
work needs another destination or operation, but it cannot authorize that
change. Cayu compares the current and candidate components as:

- `unchanged`: the effective permissions are the same, even if the generation advances;
- `narrower`: the candidate removes permissions;
- `wider`: the candidate adds a destination or operation;
- `incomparable`: neither permission set contains the other, or semantic
  comparison is unavailable; or
- `refused`: trusted application policy rejected the proposal.

Built-in HTTP and browser policies provide the bounded semantic projection used
for comparison. A custom or unversioned policy is explicitly comparison-unavailable;
it does not receive a strong semantic fingerprint. Wider and incomparable changes
require an attributable `ExecutionProfileAuthorityDecision.AUTHORIZED` from trusted
application policy. Tightening may be configured to proceed automatically, but it
still uses the normal profile-adoption decision and produces durable evidence.

The logical agent must be parked at an invocation boundary before installation.
The transition store rejects a `running` or `interrupting` session, and the managed
runner rejects active or uncertain command settlement, binding work, cleanup, or
finalization. Existing execution-profile admission continues to reject adoption
while invocation-owned effects, credential leases, hooks, verifiers, or cleanup
remain active. No new exec is admitted while the cutover runs.

The durable lifecycle is `authorized -> installing -> active`, with `refused` and
`ambiguous` terminal/needs-attention outcomes. Every revision is compare-and-set,
owner-fenced, replay-safe, and atomically published with its causal runtime events.
The current record lives at `cayu:egress_authority_transition` in the session
checkpoint, so the same contract works with in-memory, SQLite, and Postgres stores.
The events are `egress.authority.requested`, `.authorized`, `.installing`,
`.activated`, `.refused`, and `.ambiguous`; their projection includes only bounded
from/to identities, comparison, actor and policy identity, monotonic revision,
adapter strategy, environment fingerprint, and the final receipt.

Each adapter declares one strategy:

| Adapter | Governed authority change |
| --- | --- |
| Docker | `fresh_authority_path`: terminate detached guest work, pause the exact container, stage a fresh internal network/broker/sidecar, revoke and drain the old broker, disconnect and close the old path (including established sockets), update the runtime-owned exec overlay, verify positive and negative enforcement, and unpause the same container. |
| E2B | `fresh_authority_path`: deny all network access, terminate guest-owned processes, stage a fresh Cayu exposure/broker, revoke and close the old path, apply the new proxy-only `update_network` policy, and verify the same sandbox. Cayu requires E2B 2.45.1 or newer stable 2.x. |
| Missing/custom declaration | `unsupported`: refuse before changing the active generation. |

Neither Docker nor E2B claims that the provider invalidates established
connections in place. Safety comes from rotating the complete Cayu-owned route,
revoking its grants, closing every accepted proxy socket, and fencing guest work.
Docker keeps the exact container ID; E2B keeps the exact sandbox ID. Both receipts
claim workspace continuity only after rechecking that exact backend identity.
Ordinary Docker remains a trusted-development/conformance substrate, not an
untrusted-code sandbox.

Applications provide an `EgressAuthorityAdoptionHandler` that owns the retained
environment, stable transition identity, and private worker token. `CayuApp.resume()`
passes that handler the exact runtime-sealed profile decision after policy approval
and before invocation admission. The handler persists the authorization and asks the
*target* factory to install its configuration on the retained environment:

```python
from cayu.egress import EgressAuthorityAdoptionHandler, authorized_egress_authority_transition, egress_authority_owner_fingerprint

class BillingEgressAdoption(EgressAuthorityAdoptionHandler):
    async def adopt(
        self,
        decision,
        *,
        coordinator,
        expected_environment_fingerprint,
        factory_result,
    ):
        authorized = authorized_egress_authority_transition(
            decision=decision,
            transition_id=stable_transition_id,
            environment_name="billing",
            owner_fingerprint=egress_authority_owner_fingerprint(private_worker_token),
            source_environment_fingerprint=expected_environment_fingerprint,
        )
        return await target_factory.adopt_authority(
            factory_result=factory_result,
            authorized=authorized,
            coordinator=coordinator,
            owner_token=private_worker_token,
            agent_name="billing-agent",
        )


app = CayuApp(
    session_store=session_store,
    execution_profile_policy=profile_policy,
    egress_authority_adoption_handler=BillingEgressAdoption(),
)
```

The same handler instance must be registered before the source invocation ends and on
the later adopting app. Cayu parks the exact quiescent factory result with that handler;
the handler must use the `factory_result` and coordinator supplied to that exact call
and return the target factory's single-use adoption result, containing both the exact
activation record and the still-owned parked factory result. The runtime
claims that owner only after durable invocation admission and uses it directly; it does
not invoke the environment factory a second time. An exact-profile resume also claims
that same parked owner instead of creating a replacement. Before reopening execution,
Cayu mints fresh grants, re-enables credentialed and credentialless broker authority,
and requires adapter readback of the unchanged allocation and enforcement path. If the
process or handler owner is lost, profile adoption fails closed before invocation admission; a
durable transition record never reconstructs a live process-local allocation handle.
Schema-valid records or environment
objects assembled by application code are not backend proof. The profile
decision must be the runtime-owned result returned by profile-adoption
policy evaluation; an identically shaped caller-constructed decision is not
installation authority. After the handler returns, `resume()` reloads the exact durable
transition and refuses profile admission unless it is `active`, backend-verified, and
bound to the session, environment, and from/to authority tuple. After the invocation
factory resolves, but before binding or model/tool work, Cayu also requires that the
resolved managed runner carries that same session, environment, target authority, and
backend allocation fingerprint, and repeats the adapter-owned allocation readback. A
fresh or substituted environment is rejected even when it has the same runner kind or
target policy. `adopt_authority` transfers the fresh binding, broker revoker, audit
bridge, and secret redactor into the existing managed runner before reopening exec. A failure
before the irreversible boundary records `refused` and leaves the old generation
authoritative. Once revocation/old-path retirement begins, any unproven outcome
records `ambiguous`, leaves the environment fenced, and raises
`EgressAuthorityCutoverNeedsAttention`. Recovery may commit `active` only from the
exact receipt for the expected from/to generations and backend/environment
fingerprint; it never guesses. Replaying the handler through the target factory
performs that backend readback for durable `installing`, `ambiguous`, and `active`
records before admission. Backend mutation and durable acknowledgement are owned by
bounded settlement tasks: caller cancellation is redelivered only after classification,
and a completed late settlement is harvested by the next reconciliation attempt as well
as by finalization. Cleanup can still finalize an ambiguous environment, but
ordinary agent work cannot resume until exact reconciliation succeeds or an operator
durably refuses the transition. Every invocation admission also atomically compares
its profile with the durable transition revision, so an interrupted or concurrent
cutover cannot be bypassed by an ordinary resume under another generation.

Parking does not change what is copied back: the session's own outcome decides. With
`sync_back="on_success"`, a completed session's edits reach the source workspace before
its sandbox is parked, and those of a failed or interrupted session do not.

Parked allocations remain owned until an exact resume claims them or an explicit cleanup
settles provider deletion. `CayuApp.drain_environment_cleanups()` drains them during
application shutdown, while `discard_parked_egress_allocations(session_id)` handles
session abandonment. A cleanup timeout retains the exact owner for a later retry; it
does not silently forget a potentially billable allocation. Both calls leave a sandbox
alone while its session's environment is still being finalized, for example while files
are copied back, and discard it once that has parked it.

If such a finalization failed, the session's environment waits for a retry and keeps the
sandbox. Each call retries it once and then discards what the retry parked. The result
says what is left:

| Sandbox of the session | `discard_parked_egress_allocations(session_id)` | `drain_environment_cleanups()` |
| --- | --- | --- |
| None, or it was discarded | `True` | `True` |
| Its turn still runs and will park it | `False` at once | not counted |
| Its finalization or discard outlasts `timeout_s` | `False` | `False` |
| Its save failed again | `False` | `False` |
| Kept for a retry by another application with the same handler | `False`, without a retry | not counted; drain that application |

If the save of a custom binding that doesn't have to save fails, Cayu reports it in
`environment.binding.finalize_failed`. If the binding then releases the workspace, the
save isn't retried, and the sandbox, if it was parked, is available for adoption. If its
`abandon()` returns `False`, cleanup keeps the binding and finalizes it again.

A save that a binding must make is never given up, so `False` repeats until a retry succeeds. Restore what
the save needs, for example the source workspace, and call again. A custom binding that
must save can fail after its sandbox was parked. That sandbox is discarded, but the call
keeps returning `False` while the binding's save fails. `delete_session()` uses the same
check for the sessions that its closure has claimed, and raises `ValueError` while one
is left. A child that it detaches keeps its sandbox.

### Durable reconnect

`VirtualEgressEnvironmentFactory` returns a versioned, JSON-safe reconnect
envelope for adapters that can securely reattach a sandbox. `CayuApp` writes
that envelope to the session checkpoint and passes it back to a newly
constructed factory on resume or recovery; applications should not persist a
live runner, broker, or adapter object themselves.

The envelope never contains real or virtual credential values, proxy bearer
authority, or CA private material. The factory validates version, runner kind,
session, environment, exact adapter-owned identity allowlists, and common
replayable-authority field-name variants before attaching. Custom adapters that
declare reconnect support are trusted extension code and must reject every
identity field they do not own; the runtime's generic scan is defense in
depth, not a substitute for that allowlist. Missing sandboxes and ownership or
port conflicts have typed, actionable errors. Parent checkpoint metadata copied
into a fork is recognized as parent-owned and ignored so the child creates a
new isolated sandbox; other cross-session metadata is rejected.

Reconnect support is explicit by adapter:

| Adapter | Virtual-egress reconnect |
| --- | --- |
| Lambda MicroVM | Supported for the same MicroVM: allowlisted non-secret identity, resume when suspended, never replaces an ended MicroVM, fresh grants/broker/CA, full preflight plus an agent privilege probe. A sidecar owner claim (protocol 3 and later) fences stale owners across processes: their commands are cancelled and rejected, and a lifecycle lease stops them from suspending or terminating the successor's MicroVM; an unconfirmable owner mutates nothing. |
| Docker | Opt-in local POSIX ownership directory, exact container/network identity, fresh proxy/CA, repeated preflight; see below. Default configuration remains unsupported. |
| E2B | Generic reconnect is unsupported; crash-safe creation/recovery instead uses the durable exact-sandbox handoff described below. |

Reconnect capability is distinct from crash-safe creation. Lambda
MicroVM binds each allocation intent to an idempotent `RunMicrovm` client token
and recovers or reaps only that token's MicroVM inside a pinned replay window
(see `docs/runtime-contracts.md`). E2B implements durable exact-sandbox create-or-lookup, while Docker
creation remains available because it is process-local rather than a remote
allocation boundary. Custom adapters must set `process_external_allocation`
explicitly; leaving the classification undeclared also fails new creation before
adapter preparation.

Unsupported adapters never interpret reconnect metadata as a request to create
a replacement sandbox. Their initial factory result contains a versioned
`"capability": "unsupported"` marker and a non-secret reason instead of a fake
runner identity. If that checkpoint later returns on resume, the factory raises
`UnsupportedEgressReconnectError` before preparing an adapter or creating a
runner. Catch it in trusted application code if an explicit
Git/artifact/memory reconstruction flow is appropriate; do not label that
rebuild as a reconnect.

### Docker retained-allocation reconnect

Enable reconnect explicitly on every worker using the same **private host-local**
state directory and the same factory execution-profile declaration:

```python
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.egress.docker_adapter import DockerEgressAdapter

adapter = DockerEgressAdapter(
    reconnect_state_dir="/var/lib/cayu/docker-ownership",
    reconnect_timeout_s=20,
)
# Pass adapter and this application-owned version to VirtualEgressEnvironmentFactory.
profile = ExecutionProfileBehaviorIdentity(
    name="application-browser", behavior_version="1", implementation_version="1"
)
```

Use a directory owned by the worker user, mode `0700`, on a filesystem supporting
POSIX `flock`, atomic rename and `fsync`. Never mount it into a guest; overlapping
workspace mounts are rejected. All participating workers must share that directory
and user on one host. Docker Desktop on macOS and a local Linux Docker daemon with
a Unix socket are the supported host compositions. SSH/TCP Docker contexts,
Windows workers, network filesystems, and cross-host ownership are unsupported.
The adapter validates the effective Docker context before opening authority.

The versioned factory metadata contains the exact 64-character container and
network IDs, scope, allocation token, image and configuration digests. Names are
checked against those IDs, never treated as replacement authority. The private
journal contains no grants, bearer credentials or CA private keys. A public CA
file is updated in place under a read-only guest bind mount; private CA keys stay
in the current proxy process. Preserve both factory metadata and the ownership
directory. Changing the runner image, setup, security profile, workspace mount,
sidecar image identity or application execution profile requires explicit new
allocation/adoption instead of claiming continuity.

The existing managed runner's `interrupted` finalization freezes surviving guest
processes and retains the allocation. This includes the Runtime human-input pause
boundary. A fresh worker obtains a nonblocking exclusive OS lock, validates the
exact allocation, freezes existing guest work, removes only the owned old sidecar,
and creates a fresh proxy, sidecar transport credential, grant registry and CA.
The guest endpoint keeps its allocation-local network alias. Old proxy credentials
and grants cannot authenticate to the new authority. Brokered TLS and direct-network
denial preflights run before final execution admission; surviving processes resume
only when admitted work first executes. A second worker fails with
`ownership_conflict`; closed/stale runner handles cannot dispatch or clean up.
A colocated control server is supported when every worker also supplies the same
`control_server_container_id` (the full 64-character ID of the surviving application
container). Its exact ID is part of the configuration fingerprint and private
ownership journal. The claim owns only that container's attachment to this
allocation's exact internal network; Runtime never stops or removes the application
container. Attachment reuse requires matching network/container endpoint IDs and
the allocation-local `cayu-control` alias. Foreign members or alias conflicts fail
closed. Detachment and removal use the same exclusive claim and Docker mutation
settlement fence as allocation recovery. Separate allocations sharing the server
retain independent network attachments.

The [runnable protected viewer/reconnect composition](../examples/browser_view_reconnect/README.md)
uses the existing Developer dashboard, view-only policy, SQLite, protected human-review
references and real TLS/WSS. Worker restart keeps the original browser/page;
reopening a view requires fresh authorization and observation. The native guest
settles the old channel before acknowledging a newer invocation's control epoch.
Takeover history, sensitive entry and uncertain manual input remain fenced and
require explicit exact-allocation closure; reconnect cannot clear those fences.
The UI clears disconnected frames and expires an unresponsive live view within
five seconds. Browser actions also invalidate page authority; rediscover and
reauthorize the updated page rather than treating an old view ticket as current.

Hot egress-policy authority adoption remains unsupported; reconnect uses the
existing exact execution profile. Application-container replacement and cross-host
failover require explicit disposal/rebuild, not name-based attachment.

`DockerEgressReconnectError` (exported from `cayu.egress`, a subclass of
`EgressReconnectError`) carries a bounded `code`: `allocation_absent`,
`identity_mismatch`, `configuration_mismatch`, `ownership_conflict`,
`ownership_uncertain`, `daemon_unavailable`, `fencing_failed`, `state_unavailable`,
`unsupported_host`, `preflight_failed`, `listener_conflict`,
`control_server_unavailable`, `control_server_alias_conflict`, or `disposed`.
A missing/replaced control server requires restoring that exact container or
explicit disposal/rebuild. Alias conflicts require deployment-owner reconciliation;
Runtime does not detach foreign endpoints. Confirmed absence is distinguished from daemon
lookup failure. Reconnect never creates a replacement main container.

Ordinary resume of a **completed** session may start a fresh allocation after
execution-profile admission. The same applies to a failed invocation with no
pending recovery boundary, including a previous resume that failed on `disposed`. Runtime asks the factory to prove disposal of the
exact saved allocation; Docker requires its locked private journal to match the
saved identity and be positively `disposed`, without a pending mutation. Only
then does Runtime atomically retire reconnect metadata and its matching receipt,
fenced to the admitted session generation. This also handles metadata left by
older Runtime versions. Runtime/browser upgrades still require explicit profile
adoption; disposal proof does not authorize a profile change.

The fresh allocation receives a separate browser accounting generation. Existing
browser sessions, refs, and operation receipts remain bound to their original
allocation and cannot be replayed against the replacement. Start the new browser
with a new `navigate` operation. Live pauses and recovery retain strict
exact-allocation reconnect; missing, uncertain, conflicting, or pending-disposal
journals never authorize a replacement. Custom factory wrappers should forward
`is_allocation_disposed(request)` when wrapping a factory that supports this
read-only positive attestation hook; its default is `False`.

Terminal finalization records `disposal_pending` before exact-ID removal. A later
attempt completes already-authorized disposal rather than reviving it. Teardown
revokes/drains authority and removes the owned sidecar/network, retaining failures
for retry. A timeout/cancellation after daemon mutation dispatch keeps the claim
and a durable uncertainty marker. A later worker pauses the exact container and
reports `ownership_uncertain`; it does not pretend an unsettled command succeeded.
Such allocations require operator reconciliation of outstanding daemon work and
exact-ID disposal. Do not delete permanent lock files or edit a journal to bypass
uncertainty. The journal's `creating`, `recovering`, `retained`, `disposal_pending`,
`disposed` and `ownership_uncertain` states describe control-plane settlement;
they are not permission to attach through `docker exec` outside the factory.

The pinned browser workload v11 refreshes its NSS trust database after CA rotation,
invalidates page refs and advances control epochs before new operations. Existing
Runtime browser receipts recover terminal observations without replaying a mutation.
An application tool round with incomplete dynamic secret scope can still be
archived by Runtime instead of republished, even when a browser receipt exists;
reconnect does not override that publication fence or authorize resubmission.
A fresh observation is required before subsequent actions. Supported fidelity is
the **same surviving browser process and page identities**, including their live
state while that process survives. It does not promise open sockets, in-flight
downloads, arbitrary JavaScript heap snapshots, or profile restoration after process
loss. Missing/ambiguous browser evidence yields `allocation_lost`,
`outcome_ambiguous`, or `restoration_required` according to the browser contract.
DockerRunner/coding-allocation recovery alone does not establish virtual-egress or
browser continuity. Explicit application rebuild creates a new allocation; browser
profile restore imports selected profile data into a new browser.

Real-Docker acceptance (requires the pinned v11 image built from
`examples/browser_fetch/Dockerfile`):

```bash
CAYU_RUN_DOCKER_RECONNECT=1 PYTHONPATH=src:. \
  python -m pytest -q tests/egress/test_docker_reconnect_e2e.py
```

Completed-turn resume qualification additionally requires `cayu-view-reconnect:local`
(from `examples/browser_view_reconnect/Dockerfile`) and browser v12. The upgrade
lane uses a read-only source checkout of `1eed25e` and browser v11, then resumes
with the current Runtime and browser v12 in the same surviving application container:

```bash
CAYU_RUN_DOCKER_RECONNECT=1 \
CAYU_DOCKER_COMPLETED_RESUME_OLD_SOURCE=/path/to/old-runtime-checkout \
PYTHONPATH=src:. python -m pytest -q tests/egress/test_docker_completed_resume_e2e.py
```

The fixtures use a synthetic upstream and a workspace sentinel. The application
human-pause test uses SQLite sessions; separate worker deaths before/after a
browser mutation use the existing durable-operation compare-and-set/receipt
interface. They count submissions, verify a retained synthetic session cookie,
and check fresh TLS and old-credential/direct-egress denial,
and verifies exact allocation cleanup. Skipped real-Docker tests are not evidence
of host qualification.

### E2B

E2B sandboxes run in E2B's cloud, so they cannot reach a loopback listener in
the Cayu process. `E2BEgressAdapter` therefore requires a `ProxyExposure` that
opens a raw TCP tunnel or private route to the local CONNECT proxy and returns
an `ExposedProxy`. The advertised endpoint must be a dedicated IPv4 literal; E2B's
hostname-aware filtering inspects the tunneled `CONNECT` destination, so a
hostname allowlist cannot act as a transparent raw proxy relay. The adapter
fails closed on hostname and IPv6 exposures and permits only the IPv4 endpoint.

The E2B adapter uses a durable handoff id as provider metadata and implements
create-or-lookup recovery for that exact sandbox. A worker that loses the
creation acknowledgement reconnects only when one sandbox matches the durable
handoff, then replays protected bootstrap content-bound: missing assets are
installed, exact root-owned assets are accepted, and any type, mode, owner, or
content mismatch fails closed. Preservation detaches the local runner while
keeping the provider sandbox fenced for exact recovery; discard and terminal
cleanup kill it.

Process-local same-allocation resume is supported while the application still
owns the parked factory result. Parking revokes the invocation's grants and
routes; resume mints fresh grants and verifies the unchanged sandbox and proxy
path before reopening execution. Application/server cleanup drains abandoned
parked allocations. A fresh process uses the durable create-or-lookup path,
not the process-local parked handle.

```python
from cayu.workspaces import E2BWorkspace
from cayu.egress import EgressAdapterRegistry
from cayu.egress.e2b_adapter import E2BEgressAdapter
from cayu.egress.proxy_exposure import ExposedProxy, ProxyExposure

# Application-owned adapter that exposes the supplied local host/port through
# a raw TCP tunnel and returns an IPv4-literal endpoint such as
# ExposedProxy(proxy_url="http://203.0.113.10:8443"). For credentialless
# destinations the endpoint must be session-exclusive, and the exposure must
# return ExposedProxy(..., credentialless_isolated=True).
tunnel = MyE2BProxyExposure()

registry = EgressAdapterRegistry()
registry.register(E2BEgressAdapter(exposure=tunnel))

factory = VirtualEgressEnvironmentFactory(
    resolver=vault,
    policies=policies,
    credentials=credentials,
    runner_kind="e2b",
    adapter_registry=registry,
    image="base",  # E2B template name or id
    workspace_factory=E2BWorkspace,
)
```

Install with `pip install 'cayu[egress,e2b]'`. A normal HTTP reverse proxy is
not sufficient: the endpoint must preserve raw HTTP CONNECT and tunneled TLS
bytes. The adapter refuses to start without an exposure implementation. For a
credentialless or mixed session, a default/shared/public exposure is also
refused: `credentialless_isolated=True` is an explicit contract that only the
intended sandbox and Cayu's trusted host can reach that endpoint. Setting it on
a shared tunnel does not create isolation; the application-owned exposure must
enforce the claim with a per-session private route or equivalent boundary.

E2B exposes Firecracker MMDS at `169.254.169.254` inside the guest even when
external internet access is denied. The adapter uses the same public
`E2BRunner.create_hardened(...)` contract as offline E2B consumers: before
handoff it installs a root firewall reject for that address, removes the default
user from administrator groups, makes `sudo`/`su` root-only, and installs the
session CA as a protected root-owned file. Before virtual-egress callbacks run,
a fresh guest process must prove the common non-root, metadata, and
protected-file boundary. Virtual-egress preflight then proves the proxy/TLS
route, direct public TLS denial, MMDS GET, and token acquisition before any
configured setup command runs. The preflight retains its configured timeout,
and each setup command retains the factory's `setup_command_timeout_s` (300
seconds by default); the adapter adds all of those allowances to the bounded
handoff deadline.

Trusted control planes that need an additional root-owned verification input
may pass `protected_bootstrap=async_callback` to `E2BEgressAdapter`. The callback
receives the same typed `E2BGuestProvisioner` used for the session CA, runs
before guest setup, and is covered by the same one-way handoff and rollback
contract. It can install protected files or directories but cannot execute
arbitrary root commands. Failure aborts handoff and triggers exact sandbox
cleanup; the adapter never returns a runner before those assets are sealed and
verified.

Cayu repeats the common guest and protected-file verification before publishing
the runner. All later commands and native workspace operations are pinned to
that same verified guest user, regardless of the template's configured default.
Missing hardening tools, retained guest privilege, a writable CA, or any
preflight failure closes the sandbox. This security mode intentionally removes
guest privilege escalation; bake other privileged setup into the E2B template
or use the typed protected-file/directory bootstrap contract rather than
relying on `setup_commands` plus sudo.

Both adapters run a per-session preflight before returning the environment. It
must reach the proxy, complete TLS using the session CA, fail a raw public-IP
socket, and fail a cloud-metadata socket. Any failure closes the sandbox,
revokes grants, tears down the proxy/exposure, and aborts environment creation.
Proxy environment variables alone are not a security boundary: without the
runtime-native deny policy, a process can ignore them and open a direct socket.

For a session with multiple grants, the positive proxy/TLS check samples the
first configured destination; it does not connect to every provider during
boot. Proxy reachability and CA trust are session-wide. The runtime-native
deny-all policy permits only the proxy endpoint, while raw public-IP and metadata
probes verify the general direct-egress boundary without relying on guest DNS.
Provider-specific authorization is still enforced for every request by its
grant and `EgressPolicy`.

## Audit events

With `event_emitter` wired, the session event stream carries secret-free
telemetry events (payloads never contain the real value): `credential.mode.selected`
and `egress.grant.minted` at start, `egress.request.authorized` /
`egress.request.denied` per outbound request, and `egress.grant.revoked` at
teardown. Request events include `authorization_kind`, which is
`virtual_credential`, `credentialless`, or `transport`; `transport` identifies
a CONNECT refusal before HTTP credential or path authority exists, and it and
credentialless records have a null `grant_id`.
They are emitted best-effort from the proxy path and can lag
or reorder around terminal session events; the enforcement decision itself is
still synchronous inside the broker. Payloads carry grant id, destination,
method, path, policy name, and decision/status, plus `request_bytes` (the request
body's length) and, for a virtual credential, `credential` (the grant's secret
name, never its value). A request whose response was handed on carries
`response_bytes`, the scrubbed body's length as the workload received it; for a
streamed response it is counted to the stream's end, where the event is recorded.
An `aws_sigv4` request adds `aws_service`, `aws_region` and, where it names one,
`aws_operation`. Each field is left out where it has no value.
The grant events carry the grant's `destinations`, sorted.

To read a command's requests right after it returns, wait for their events first:

```python
result = await runner.exec(command)
await runner.egress_events_settled()  # then read the session's events
```

With `event_emitter` wired, each request the broker handled is recorded before its
response reaches the sandbox, so the events then include every such request whose
response the command received in full. Two kinds are not covered. A request still in
flight isn't waited for: a background process's, or a streamed response the command
stopped reading before its end. And a request the proxy refuses itself, before the
broker, has no event: plain HTTP, for example, or a port other than 443. The call
raises `EgressError` when an event could not be emitted, because the session's events
then lack it. Every runner has the method; one without virtual egress has nothing to
wait for.

## Scope: what virtual egress does and does not cover

Virtual egress governs the **runner workload credential** — the value the
workload can read from its env/files/`/proc`. Two adjacent things are
deliberately *out of scope*:

- **Model-provider credentials.** Keys or refreshable tokens used by Cayu's
  trusted `ModelProvider` path are a separate, non-delegable authority domain.
  Provider registration never mints a virtual workload credential or adds the
  provider value to a grant. Applications must configure workload authority
  explicitly even when both domains ultimately refer to the same external
  service.

- **MCP server secrets.** `McpServerSpec.secret_env`/`secret_headers` are
  resolved **host-side** — injected into the MCP *server* subprocess or the host
  HTTP client that talks to a remote MCP server — and are **never** placed in the
  runner workload. They are the `trusted_tool` (host-side) boundary, so they do
  not weaken the workload non-possession guarantee and are not gated by
  `credential_mode`.
- **The broker proxy listener.** `DockerEgressAdapter` binds the in-process proxy
  to the narrowest interface the sidecar can still reach — loopback on Docker
  Desktop, the Docker default-bridge gateway on Linux. If neither can be
  determined, allocation fails with `egress_proxy_host_unresolved`. Configure a
  working daemon bridge and matching `--host-gateway-ip`, or pass `proxy_host=`
  to choose an explicitly reachable bind address. An explicit bind address does
  not create a route for a daemon started with `--bridge=none`.
  Before returning an environment, the sidecar makes one authenticated CONNECT
  to the broker, bounded to five seconds inside the container and ten seconds
  for the Docker command. Failure rolls back allocation with
  `egress_sidecar_unreachable`, including the network, gateway, bind address,
  and safely projected Docker diagnostics. This checks the broker transport;
  upstream availability is evaluated separately for each request.
  Every connection must first complete a sidecar-only authenticated outer
  CONNECT, so the listener is not a credentialless generic proxy even when it is
  host- or LAN-reachable. The sidecar's guest-facing listener binds only its
  random per-session internal-network address. The transport credential is
  mounted into that sidecar alone and never enters guest env, files, events,
  evidence, artifacts, or persisted binding metadata.
  Transport failures emit `egress.request.denied` with
  `authorization_kind="transport"` and an `error_code` of
  `egress_sidecar_unreachable`, `proxy_broker_failed`, or `proxy_broker_timeout`.
  These records omit request data and exception text. Broker request denials
  also include their response error code, such as `dns_failure` or `timeout`,
  in the `X-Cayu-Egress-Error` header, the JSON body's `error.code`, and the
  audit record, so exported evidence can distinguish upstream failures.
  Upstream transport failures without a more specific code keep status 502 and
  are classified from the exception types only (never messages) as
  `upstream_connect_failed`, `upstream_connection_reset`,
  `upstream_tls_failed`, `upstream_protocol_error`, `upstream_read_timeout`,
  or the fallback `upstream_failed`. `upstream_read_timeout` applies only to a
  read timeout that reaches this generic path, such as one raised directly by
  a custom upstream; the default `HttpxUpstream` still reports its bounded
  timeouts as 504 `timeout`.
  Browser tools continue to report these broker codes as their stable
  `fetch_failed` result.

## Credential modes on runners

`LocalRunner`/`DockerRunner` take `credential_mode` (default
`raw_env`) and `allow_raw_secret_env` (default `True`, backward-compatible). This
runner-level mode gates raw injection only: raw `secret_env` is refused when
`credential_mode` is any non-agent-readable mode (`trusted_tool` or
`virtual_egress`) or when `allow_raw_secret_env=False`. It does not by itself prove
network enforcement. Full virtual-egress enforcement is provided by
`VirtualEgressEnvironmentFactory` plus a registered `SandboxEgressAdapter`.

## Example: FastAPI + Stripe

The FastAPI app and agent see ordinary Stripe configuration. The app makes a
normal HTTPS request to Stripe with the key from `STRIPE_SECRET_KEY`:

```
STRIPE_SECRET_KEY=sk_test_cayu_vc_7f3b4a...

stripe_request = urllib.request.Request(
    "https://api.stripe.com/v1/customers",
    data=urllib.parse.urlencode({"email": user.email}).encode(),
    headers={
        "Authorization": "Bearer " + os.environ["STRIPE_SECRET_KEY"],
        "Content-Type": "application/x-www-form-urlencoded",
    },
    method="POST",
)
urllib.request.urlopen(stripe_request, timeout=25)
```

The app makes a normal HTTPS call to `https://api.stripe.com`. Because the
Docker container is on the enforced egress network with the session CA trusted,
Python's standard HTTP client follows the proxy/CA environment automatically.
The broker captures the call, authorizes it, swaps in the real key, and returns
Stripe's response. The agent can print `STRIPE_SECRET_KEY`, grep the filesystem,
and read `/proc` — it only ever finds the virtual value.

Run the end-to-end example:

```
python examples/fastapi_stripe_virtual_egress.py
```

It starts the FastAPI service inside the explicitly selected Docker container,
calls `/customers`, shows the real key was injected only upstream, verifies
direct egress is blocked, and finalizes the factory-managed environment.

### SDK caveat — env-transparent vs. pinning clients

How much (if any) SDK config is needed depends on whether the client honors the
standard env knobs:

- **Env-transparent clients — zero app-specific config.** curl and Python
  `requests`/`urllib` honor `HTTPS_PROXY` and the mounted CA
  (`SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE`), so they work unchanged with this
  adapter.
- **Pinned or proxy-ignoring clients need adapter work.** If a provider SDK ships
  its own trust store or ignores standard proxy env, it should not be the
  headline demo for this adapter. Without a transparent/native egress hook, such
  clients fail closed rather than bypassing the broker.

A test-mode-only guard is on by default: the broker refuses to inject a real
`stripe_bearer` key that is not a test key (`sk_test_`/`rk_test_`); pass
`require_test_mode_credentials=False` to allow live keys.

Virtual egress does not attempt to infer provider business semantics from
request bodies or opaque provider ids. A provider-owned plan or price id is just
provider-owned state unless the broker calls back into that provider with a real
credential. Use provider-scoped credentials, application authorization, or a
custom `EgressPolicy` when you need business-level limits such as spend caps.

## Runner support

| Runner | Status |
| --- | --- |
| `docker` | Egress enforced (per-session internal network + sidecar-only broker authentication + TLS MITM), including credentialless routes; opt-in local reconnect. Container isolation is not a secure sandbox boundary. |
| `e2b` | Enforced with a dedicated E2B-reachable, IPv4-literal raw TCP proxy exposure and fail-closed preflight. Credentialless routes additionally require `credentialless_isolated=True`; durable exact-sandbox create/recovery and process-local parked resume are supported. |
| `lambda-microvm` | Enforced in the integrated image: a VPC connector limits destinations, while a dedicated agent network namespace has no default route and can reach only a narrow relay to the Cayu proxy. In `metadata_isolation="required"` mode that relay authenticates each connection with a per-session transport token, which admits credentialless routes (including the browser); crash-safe client-token creation, recovery, and reaping; same-MicroVM factory reconnect with fresh authority. |
| `kubernetes-sandbox` | Enforced by the host: `KubernetesSandboxEgressAdapter` creates each sandbox pod through the host's `KubernetesSandboxAllocator`, its sidecar relays agent egress with a per-session transport token held outside the agent container, the listener serves only the pod's IP, and a preflight proves brokered reachability and denied direct and metadata egress. The pod network boundary (a NetworkPolicy) and the sandboxing runtime are the host's. Crash-safe creation by deterministic pod name and reaping in any pod phase; a pod whose creating worker stopped is deleted rather than recovered; no reconnect. |
| `cloud-agent-broker` | Enforced by this process's broker behind Cayu Cloud's sandbox proxy: `CloudAgentBrokerEgressAdapter` creates a Cloud sandbox with `agent_broker` egress naming a per-session listener in this process, Cloud hands every connection of the sandbox to it over TLS from the session CA with a per-session token, and the broker reaches destinations only through the upstream entry Cloud names on each connection. A preflight proves the path and denied direct and metadata egress. Not recoverable by another process; no reconnect. |
| `local` | Unsupported by the virtual-egress factory. Direct runner construction may still set `credential_mode` for raw-secret checks, but that is not an egress boundary. |

Notes on the Docker adapter:
- Failed Docker setup commands include the operation (for example, `network create`
  or `network connect`), exit code, and a sanitized stderr excerpt in the exception
  and retained environment/session failure events. Reconnect setup uses the same
  diagnostic format and preserves its existing failure classification. Only known
  literal Docker diagnostic phrases are retained; names, paths, URLs, credentials,
  and unrecognized text become `[REDACTED]`. Empty stderr is `[unavailable]`.
  The excerpt is limited to 1,024 UTF-8 bytes with `...[truncated]` when the output
  limit or the 65,536-character input scan limit is reached. An unfamiliar daemon
  message may therefore be entirely redacted. These diagnostics report the failed
  operation; they do not establish the underlying infrastructure root cause.
- The broker proxy binds a host-reachable interface so the sidecar can reach it via
  `host.docker.internal` on both Docker Desktop and native Linux. A private
  sidecar-only outer CONNECT authenticates that hop independently of provider or
  credentialless request authorization.
- The sidecar discovers the interface without the default route and binds its
  guest-facing listener only there. Other containers on Docker's shared default
  bridge cannot turn the sidecar into a credentialless proxy.
- The default sidecar image is `DEFAULT_SIDECAR_IMAGE` in
  `cayu.egress.docker_adapter`, an `alpine/socat` image pinned by digest. Docker
  pulls it on first use, so pull it ahead of time on hosts without registry
  access, or pass a mirrored copy as `sidecar_image=`.
- A custom `sidecar_image=` must provide `/bin/sh`, `ip`, `awk`, `sleep`,
  `timeout`, and a `socat` build with `PROXY` plus `proxyauthfile` support, as
  the default image does. Startup checks that the authenticated listener
  reached its ready state and fails closed when the image is incompatible. The
  hardened guest's host isolation probe also runs from this image; if it lacks
  `timeout`, `socat` or `awk`, the runner is refused with
  `egress_probe_tool_missing` naming the tool.
- The runner is refused with `egress_host_reachable` only when the probe finds
  a way to the host: an answer from a host address, a routed path or an IPv6
  address. A probe that ends without a verdict (no output, unexpected output,
  a timeout, or a connect or route-table check it could not decide) is refused
  with `egress_host_isolation_unverified` instead. That error names the reason
  and carries the probe's exit code and its last stderr lines, masked like the
  setup diagnostics above. A probe that prints nothing runs once more in a new
  container before the runner is refused.
- `setup_commands` run on the enforced network with the egress overlay applied, so they are
  subject to the **same egress policy** as the app. Bake tools that need arbitrary hosts into the
  image rather than installing them from `setup_commands` under `virtual_egress`.
- `setup_files` (`Mapping[str, bytes | Path]`) on `VirtualEgressEnvironmentFactory` stages files
  relative to the sandbox's working directory after the sandbox and its network are up and before
  the first setup command runs, as the user the sandbox runs as, through the runner's own exec
  path. Staged files stay in the sandbox afterwards and the egress policy does not change, which
  lets a sandbox whose policy denies package indexes install pre-downloaded, hash-locked wheels in
  `setup_commands`. Absolute or escaping paths, missing host files, combining `setup_files` with
  `host_workspace_path` or `host_workspace_path_factory`, and adapters whose `supports_setup_files`
  attribute is false are refused at factory construction. If any write fails, the sandbox is
  removed and creation fails with an error naming the relative path, never the file content.
  Reconnecting to a sandbox that already completed setup writes nothing again, and each staged
  file's normalized relative path and SHA-256 digest participate in reconnect setup matching and the
  factory's profile identity (omitting `setup_files` leaves both unchanged).

The Lambda MicroVM adapter uses `VpcTaskProxyExposure` to advertise the trusted
Fargate task's private IPv4 address. Startup proves the proxy and session CA work
and that direct public-IP connections fail. Its default
`metadata_isolation="required"` mode also probes the link-local metadata path. A
reachable path raises `UnsupportedEgressCapabilityError` with capability
`metadata_isolation` after trusted setup commands and before agent execution.
Running the probe last ensures setup cannot invalidate the boundary after it
was verified. Its structured remediation identifies the enforceable-topology
and explicit-unverified paths.
A successful required probe produces a typed claim in the versioned
`cayu.egress_capabilities.v1` projection stored in factory environment and
result metadata. Configured mode is stored separately under
`egress_configuration`; it is never treated as observed proof. Adapters without
runtime claims emit an explicit unclaimed envelope rather than an ambiguous
empty dictionary. Version 1 proof sources, observations, reasons, and
remediations use documented closed vocabularies so configuration tokens and
secret-shaped values cannot be smuggled into evidence fields.
The closed vocabularies are defined by `EgressCapabilityClaim`; capability and
adapter identity remain bounded extensible tokens that reject common
secret-shaped forms. An envelope may carry up to 64 claims, and each claim may
carry up to 16 uniquely named adapter-specific boolean or JSON-safe integer
facts. Arbitrary string detail values and free-form text are not evidence.

The integrated image leaves the root sidecar in AWS's managed guest network but
runs every ordinary command in a dedicated `cayu-agent` network namespace. That
namespace has only a point-to-point veth and no default route, so link-local
metadata, the guest's managed network, and public destinations are unreachable.
A root-owned TCP relay bound to the veth gateway forwards only to the enforced
private Cayu proxy, and an interface-scoped INPUT rule rejects attempts to reach
the sidecar's port 8080 through that gateway. Agent commands also run as UID
1000 through `setpriv`, with no effective, inheritable, ambient, or bounding
capabilities. Sidecar replies and authenticated lifecycle commands remain in
the trusted root profile, so managed ingress and EFS/S3 Files mounts continue
to work. The explicit `metadata_isolation="unverified"` opt-out remains for
custom or legacy images without that process boundary; it skips the metadata
probe, records an `unverified` claim with bounded reason/remediation codes, and
can never produce a verified claim. Execution-role scope remains defense in
depth, not a substitute for the network proof.

Interrupt finalization revokes the grant, syncs/unmounts the workspace, then
suspends the MicroVM. Terminal outcomes terminate it. Durable reconnect metadata
includes the owning session id for trusted application-specific recovery. The
lower-level runner adapter can
reattach a known MicroVM for trusted application-specific flows, but the
virtual-egress factory reports reconnect as unsupported because Cayu does not
yet have a durable external claim that prevents two orchestrators from
simultaneously reconfiguring the same MicroVM. Applications must choose an
explicit rebuild or trusted recovery flow instead of treating that attach as a
secure virtual-egress reconnect.

For sandboxes that run as pods in the same Kubernetes cluster as Cayu,
`PodNetworkProxyExposure(pod_ip)` advertises the proxy at the Cayu pod's own IP.
It accepts any IPv4 unicast address outside the public internet, including
`100.64.0.0/10`, which GKE and AKS may use for pods, and refuses public,
loopback, link-local, multicast, unspecified and reserved addresses. Once the
sandbox's address is known, `TransparentEgressProxyServer.restrict_peer(address)`
closes every new connection from any other source before a byte is read, and
interrupts connections already accepted from elsewhere. Pod IPs are reused, so the restriction is defence
in depth beside the per-session transport token, never a replacement for it.

`KubernetesSandboxEgressAdapter` runs each sandbox as a pod in the same cluster.
Cayu ships no Kubernetes client: the host implements
`cayu.runners.KubernetesSandboxAllocator` (`create`, `observe` and `delete` of
one pod) with its own client and pod shape, a supervisor container running the
sidecar in Kubernetes mode beside the agent container, and the adapter calls it:

```python
from cayu.egress import (
    KubernetesSandboxEgressAdapter,
    PodNetworkProxyExposure,
    VirtualEgressEnvironmentFactory,
)

adapter = KubernetesSandboxEgressAdapter(
    allocator=my_pod_allocator,                   # the host's KubernetesSandboxAllocator
    exposure=PodNetworkProxyExposure(os.environ["POD_IP"]),
    namespace="sandboxes",
    untrusted_isolation=True,                     # only when pods run under gVisor or similar
)
factory = VirtualEgressEnvironmentFactory(..., adapter=adapter, image=agent_image)
```

- Creation is crash-safe: before the first pod call the adapter pins the
  namespace, a pod name derived from the allocation id (a 53-character DNS
  label) and the image in the durable allocation intent. Only the dispatching
  worker calls `create`; a pod that already has that name is admitted only when
  it records the same allocation id.
- `create` receives the session CA (public) and its path, to mount read-only in
  the agent container: the sandbox has no trusted lane to install it later.
  Because the pod trusts only its creating worker's CA, a pod is never
  recovered: a worker that finds the intent dispatched by a worker that stopped
  deletes that pod without running anything in it and fails the environment
  with "Kubernetes sandbox pods are not recovered after their creating worker
  stops". The intent stays pending until incomplete-session recovery reaps it;
  only then can the environment create a new pod.
- Every deletion (finalization, a failed admission, recovery and cleanup of an
  abandoned intent) calls `delete` with the allocation id. The allocator checks
  that the pod records it in any phase, so a pod that is pending, failed or
  terminating is deleted and a pod of another allocation is never deleted, and
  deletes with the UID it read as a precondition. Cleanup returns only once
  `delete` confirms the allocation's pod is gone, and never needs `observe`.
- The sidecar must advertise `egress_relay`; one that does not is refused and
  its pod deleted. Its supervisor container keeps the transport token, and
  agent commands reach the proxy only through its loopback relay.
- Once the sidecar answers, the listener is restricted to the pod's IP, setup
  commands run with `/bin/sh` as the agent (the image may lack bash), and the
  preflight proves the proxy and session CA work, that direct public and
  link-local metadata connections fail, and that agent commands run
  unprivileged without the transport token. These probes run `python3` from the
  default command `PATH`, so the agent image needs one there. The allocation's `identity` (for
  example the containers' image digests) and the pod UID are re-read for
  admission evidence and fail closed when the pod is replaced.
- The host owns the network boundary: a NetworkPolicy that lets the sandbox
  pods reach only the Cayu pod's listener ports and nothing else (no DNS), and
  a runtime class such as gVisor for untrusted code. Finalization deletes the
  pod; reconnect is not supported.

### Cayu Cloud sandboxes with agent broker egress

An Agent hosted on Cayu Cloud can't run sandbox pods of its own, but a Cloud
sandbox with `agent_broker` egress puts this process's broker in its network
path. The sandbox still reaches only its own session in Cloud's sandbox proxy.
Cloud hands each connection the sandbox opens to a listener the Agent runs, and
the broker, which terminates the sandbox's TLS and applies its policy to every
request, sends whatever it forwards through that session's upstream entry,
where Cloud vets the destination by address as it does for `public_web`. So
the sandbox's traffic passes this broker's rules first and reaches only public
addresses on port 443.

```python
from cayu.egress import (
    AgentBrokerUpstreamTransport,
    CloudAgentBrokerEgressAdapter,
    HttpxUpstream,
    VirtualEgressEnvironmentFactory,
)

factory = VirtualEgressEnvironmentFactory(
    ...,  # policies, credentials or approved destinations, as for any runner
    upstream=HttpxUpstream(transport=AgentBrokerUpstreamTransport()),
    adapter=CloudAgentBrokerEgressAdapter(),
    image="coding-python",  # a Cloud catalog image
)
```

The adapter reads the `CAYU_CLOUD_*` variables, as `SandboxBrokerClient.from_env()`
does, and shares one client between its sessions. It closes that client whenever
the last open session's sandbox and listener have closed, after a failed creation
too, and the next session opens it again. A client you pass
(`CloudAgentBrokerEgressAdapter(client=...)`) stays yours: the adapter never closes
it, so you can share it, and you close it with `await client.aclose()`.

The install must offer the mode; a sandbox create answers 422
`egress_mode_unsupported` otherwise. For each session the adapter:

- starts a listener on this pod's IPv4 address (`listener_host`, or the address
  the pod's host name resolves to) on a port from 32768 to 60999, the range the
  contract opens: from a random one on, skipping taken ports, and failing only when
  the whole range is taken. Each gets a fresh session CA and a fresh 32-byte
  transport token;
- creates the sandbox with `egress` `agent_broker` naming that address, port and
  token and the CA's public certificate. Cloud keeps the token only while the
  sandbox lives and never returns it; nothing Cloud holds enters the sandbox.
  Cloud writes the CA into the sandbox and points each command's trust settings
  (`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE` and the like) and `HTTPS_PROXY` at it, so
  the binding adds no environment of its own;
- admits the sandbox only when it is `ready` with exactly the listener, CA digest
  and CA path asked for, Cloud has authenticated to the listener at least once
  (Cloud probes it before the sandbox is ready), and a preflight in the sandbox
  proves its CONNECT reaches the broker and completes TLS with the session CA
  while direct public and link-local metadata connections fail. The preflight
  runs `python3`, so the image needs one.

A connection to the listener must complete TLS first: the listener presents a
certificate for `cayu-agent-broker.invalid` from the session CA, which only this
process holds, so it proves itself to Cloud before anything else is sent. Cloud
then sends the transport preamble
(`CONNECT cayu-transport.invalid:443` with `Proxy-Authorization: Basic
base64("cayu:" + token)`) and `Cayu-Upstream-Proxy: http://<address>:<port>`,
the session's upstream entry, which must be a non-public IPv4 address. Until both
pass the listener reads nothing more and answers nothing: a handshake or preamble
over the proxy's usual time and size limits for a TLS handshake and a request
head, a wrong token, a missing or malformed upstream or a repeated header closes
the connection. So does a connection over the listener's connection limit, which
covers connections before and after authentication, as on the other listeners.
The limit is the proxy's usual default. Once the sandbox is ready it is raised to
the sandbox's tunnel limit as Cloud reports it (`egress.tunnel_limit`,
`SandboxEgress.tunnel_limit`) when that is higher, up to the proxy's ceiling of
512, since each of the sandbox's tunnels reaches the listener as one connection
and Cloud enforces the limit itself. It is never lowered below the default: a
connection's slot on the listener frees only once its handler returns, after
Cloud has freed the tunnel. A Cayu Cloud that doesn't report the limit keeps the
default; `CloudAgentBrokerEgressAdapter(max_connections=...)` sets a fixed limit
instead. Each such close is logged as
a warning from `cayu.egress.proxy_server` that names the limit or check, so a
legitimate connection that was refused can be told apart; nothing the peer sent is
logged. The token is compared in constant time, and each sandbox's listener has
its own CA and token. After authentication every wait has the proxy's usual
bounds, and a refusal answers with its reason in `X-Cayu-Egress-Error`. The sandbox's own CONNECT then runs inside that TLS as on any
listener: 200, or 403 `destination_denied`. A connection that ends after the
preamble (Cloud's probe) is not an error.

`AgentBrokerUpstreamTransport` sends each forwarded request through the upstream
entry of the connection it came in on, which changes when another Cloud broker
takes the sandbox over: a CONNECT to the address the broker pinned, from the
listener's address, with `Proxy-Authorization: Basic base64("cayu:" +
hex(HMAC-SHA256(key=token, message="cayu-agent-broker-upstream")))`, then TLS for
the request's server name. The derived credential means what the Agent sends
Cloud in the clear is never what Cloud proves itself with. The transport reads no
proxy settings from the environment, never retries or connects directly, and
follows no redirect; a request that didn't come in on such a connection fails,
the entry's 403 is a `destination_denied` refusal and any other answer a 502
`upstream_entry_refused`, each with the entry's status and reason code (its
`Cayu-Refusal-Reason` header, also on `AgentBrokerEntryRefusedError.code`) in its
reason, or its reason phrase when it names none: a connection over the tunnel
limit, or a Cayu Cloud that predates the codes, whose reason is then only in the
sandbox's `sandbox_egress_refused` log lines. The exchange has no bound of its
own beyond the upstream's total deadline and HTTPX's per-step timeouts. Routes to private origins (`HttpxUpstream(routes=...)`)
can't work through the entry, which reaches only public addresses. A factory whose
upstream is anything else is refused before a listener starts, since that
upstream could reach destinations from the Agent's own network.

The adapter's `brokered_egress` and `deny_by_default_network` claims come from
that evidence and this broker's policy, never from the sandbox record, which
carries no `egress_deny_by_default` for this mode. They are withdrawn
(`agent_broker_path_lost`) once the listener closes or the sandbox is lost, for
example destroyed with `worker_lost`, and there is no other path to fall back
to: while the listener is down the sandbox reaches nothing. Every other
execution capability follows the record's guarantees, as for any brokered
sandbox. The sandbox trusts only this process's CA, so it can't be recovered by
another process or reconnected; one whose creating process stops is never
renewed, reaches nothing, and Cloud destroys it once its lease lapses
(`lease_seconds`, 900 by default). The adapter proves no workload, so a
sandboxed browser (`WebBridge.sandboxed_browser`), which also needs the pinned
browser workload, still refuses these environments.

The executor in the agent container uses only the standard library, so the
agent container can run the application's own image with the executor copied in
by an init container; see `examples/aws/lambda_microvm_sidecar/README.md`.

`examples/aws/lambda_microvm_agent` composes this adapter with an EFS access
point (default), an opt-in S3 Files access point, S3 artifacts, Secrets Manager,
a private Fargate receiver, and an exact host/method/path egress policy.

## Verification

`tests/egress/` proves non-possession rather than redaction:

- Shared deterministic conformance: one registration contract describes the
  Docker and E2B adapter factories, runner kinds, bounded
  destinations, live prerequisites, capability proof classes, teardown bounds,
  and proof sources. It proves fail-closed resolution, runner/binding pairing,
  grant scoping, cancellation-safe retryable cleanup, revocation-before-release,
  and that seeded downgrade/cleanup/pairing/revocation defects are detected.
- Unit tests (no Docker): modes, registry, HTTP policy deny-before-resolve,
  broker pipeline (no secret in any event/response/exception), fail-closed
  adapters, and the in-process TLS interception + credential-swap harness.
- Adversarial E2E (`tests/egress/test_docker_egress_e2e.py`, gated on a running
  Docker daemon): real containers assert that `env`/`/proc/self/environ` show only
  the virtual value, a secret-blind recursive Bloom scan finds no real secret,
  the allowed call succeeds through the session CA with the real key swapped
  only upstream, direct public-IP and metadata egress are blocked, and the
  credential is rejected after the session closes. Its credentialless lane also
  proves that a direct host-broker client lacks the sidecar credential and an
  unrelated default-bridge container cannot reach the sidecar listener. This runs in the existing
  uncredentialed Docker live CI job and as `docker-live-virtual-egress` in the
  nightly registry. `tests/egress/test_authority_cutover_docker_e2e.py` also
  proves same-container/workspace generation rotation, old grant/destination
  denial, target permission, and termination of a TLS connection opened before
  the cutover.
- E2B E2E (manual/nightly): set `E2B_API_KEY`,
  `CAYU_E2B_PROXY_EXPOSURE_COMMAND` (a raw TCP tunnel command template using
  `{host}` and `{port}`), `CAYU_E2B_PROXY_URL`, and
  `CAYU_RUN_E2B_EGRESS_E2E=1`, then run
  `uv run python scripts/nightly_verification.py --check e2b-live-virtual-egress --strict`.
  The same-sandbox authority-cutover case additionally requires a distinct
  `CAYU_E2B_PROXY_EXPOSURE_COMMAND_NEXT` and `CAYU_E2B_PROXY_URL_NEXT` so the
  target Cayu route can be staged before the old exposure is retired. The flag
  is an explicit credential and spend authorization; the test never runs from
  ambient `E2B_API_KEY` alone.
- Lambda MicroVM metadata boundary (manual/nightly): deploy the integrated AWS
  example, set `CAYU_AWS_METADATA_ISOLATION_LIVE=1`,
  `CAYU_AWS_METADATA_ISOLATION_STACK`, and an AWS region, then run
  `uv run python scripts/nightly_verification.py --check aws-lambda-microvm-metadata-isolation-live`.
  The check verifies required-mode proxy success, public-egress and metadata
  denial, process/filesystem/credential inspection, vault-canary and
  AWS-credential non-possession, revocation, credential-free workspace
  sync/release, and cleanup. Its structured adapter evidence must report
  the exact versioned `cayu.aws_lambda_microvm_metadata_isolation.v1` schema,
  including the deployed execution role, UID/GID and capability boundary,
  `no_new_privs`, route-less namespace, and sidecar-port denial. The guest
  returns keyed candidate fingerprints; only the trusted control task compares
  them with vault/server/database values.

The deterministic adapter, runner, preflight-failure, and teardown tests run in
normal CI. Live results emit typed bounded evidence with adapter, scenario,
status, proof source, safe reason/observation tokens, bounded duration, and
cleanup outcome; the records never contain secrets, headers, provider response
bodies, or command output. E2B
E2Es are intentionally opt-in because they need
cloud credentials or external tunnel infrastructure. The
nightly registry reports them as `skipped` when an opt-in flag, runtime, API key,
or E2B tunnel input is absent; a successful real-runtime run reports `verified`.

The complete managed close path—grant drain, runner stop, adapter binding
release, and audit drain—is cancellation-safe and bounded by
`teardown_timeout_s` (15 seconds by default). Grant scope is validated before
resources are allocated, and revocation completes before adapter resources are
released. A timeout or resource-release failure leaves the binding open and
reports a bounded, secret-free error; calling `close()` again resumes or retries
the same cleanup tasks. Only a completed teardown is marked closed. Prepare and
factory rollback use the same deadline and annotate the original failure with
safe cleanup-phase/type evidence if rollback remains incomplete.

### Credentialless public-web research

Applications may explicitly admit public HTTPS research without enumerating future
hosts. Keep this environment separate from credentialed integrations:

```python
from cayu.egress import PublicWebEgressPolicy, VirtualEgressEnvironmentFactory
from cayu.runners import PINNED_BROWSER_SESSION_WORKLOAD

research = VirtualEgressEnvironmentFactory(
    policies={"research-v1": PublicWebEgressPolicy(name="research-v1")},
    public_web_policy="research-v1",
    runner_kind="docker",
    image=PINNED_BROWSER_SESSION_WORKLOAD.image,
)
```

`public_web_policy` is application configuration. A model URL only requests a
destination. Every navigation, redirect, popup and subresource still passes through
the enforcing adapter and broker. Existing applications retain concrete-destination,
deny-by-default behavior. Browser popup admission remains an additional independent
restriction; public research does not implicitly enable popups.

The interactive browser retains readable pages when the broker denies a background
request, such as a telemetry POST. The denied request remains blocked and appears in
the configured egress audit stream; this does not authorize additional methods or destinations.
Denied navigation (including frame navigation and redirects) still fails. Resource
and response-byte limits continue to apply to all responses.

This mode permits only bodyless GET/HEAD over HTTPS port 443, using canonical FQDNs.
IP literals and ambiguous authorities are rejected. Before each upstream connection,
the owned resolver validates **every** returned address as public, and the transport
connects to that checked address while retaining the original TLS hostname. Redirects
are not followed by the upstream client: their subsequent browser requests undergo
the same checks. Private, loopback, link-local and metadata addresses, including DNS
rebinding to them, fail before an upstream connection. Browser request/redirect,
response-byte, operation and lifetime limits and broker concurrency/time limits
continue to apply.

Public research cannot be combined with credentials, a secret resolver or approved
integration destinations. Origin request headers (including authorization, cookies,
referer and custom headers) are replaced with fixed public-research headers before
forwarding; no credential resolution occurs. Do not place workload secrets in a
research workspace or application-authored URLs. Routing/transport overrides and
alternate upstream implementations are refused in this mode. The optional resolver
is trusted application infrastructure and its answers still undergo public-IP checks.

The durable egress authority records `kind="public_web"` with no concrete bindings.
Its policy name, authority generation and policy version participate in the stable
fingerprint. Reconnect requires that exact authority; policy changes require the
existing governed authority replacement path. Comparisons with changed research
policies are conservative (`incomparable`), never inferred narrowing. Each concrete
request decision uses the ordinary egress audit stream, including denial and upstream
failure. Revocation drains in-flight work and closes new CONNECT/request admission;
renewal reopens only the same authority. No discovered-host grants are cached or
restored as independent permission. A reserved `.invalid` hostname is used solely
for the adapter's local CONNECT/TLS preflight; no upstream request resolves it.

Qualification without external websites:

```sh
CAYU_RUN_PUBLIC_WEB_ACCEPTANCE=1 uv run pytest tests/egress/test_public_web_docker.py
```

### Credentialless open internet for isolated sandboxes

Some workloads, such as a coding sandbox that installs packages from public
registries and clones from GitHub, need the public internet rather than a host
list, and hold nothing worth exfiltrating. Admit that explicitly with
`OpenInternetEgressPolicy` and `open_internet_policy`:

```python
from cayu.egress import (
    VIRTUAL_EGRESS_EVENT_TYPES,
    OpenInternetEgressPolicy,
    VirtualEgressEnvironmentFactory,
)

builder = VirtualEgressEnvironmentFactory(
    policies={"internet-v1": OpenInternetEgressPolicy(name="internet-v1")},
    open_internet_policy="internet-v1",
    adapter=adapter,
    event_emitter=app.scoped_event_emitter(event_types=VIRTUAL_EGRESS_EVENT_TYPES),
)
```

`SandboxCodingEnvironmentFactory` takes the same two arguments and requires
`event_emitter` with them.

It shares the public-research admission rules above and differs only in what a
request may do:

- Any canonical FQDN over HTTPS port 443 is admitted, with every method. The
  workload's headers and body are forwarded unchanged (no fixed replacement
  headers), so `pip`, `npm`, `git` over HTTPS and API clients work.
- No credential exists in the environment: it cannot be combined with
  credentials, a secret resolver, approved destinations, public research or any
  other policy, and no request enters credential resolution.
- IP literals, other ports, plain HTTP and ambiguous authorities are refused.
  Every resolved address must be public; private, loopback, link-local and
  metadata answers (including DNS rebinding) fail before an upstream
  connection, and the transport connects to the checked address with the
  original TLS hostname. Routing/transport overrides and alternate upstreams
  are refused. Redirects are not followed upstream.
- Every request produces an ordinary `egress.request.authorized` or
  `egress.request.denied` event with `authorization_kind="credentialless"`
  and the policy name. Response-size, concurrency and time limits apply as
  usual (256 MiB per response by default).

The durable egress authority records `kind="open_internet"` with no concrete
bindings. Reconnect, renewal, revocation and comparison behave as for public
research: the policy name, generation and policy version are part of the
fingerprint, reconnect requires that exact authority, and any change is
`incomparable`.

The fixture uses the real broker and pinned browser. Test-owned synthetic DNS answers
exercise production IP validation before routing admitted public addresses to a local
fixture server. No production route override is enabled.
