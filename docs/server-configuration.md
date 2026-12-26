# Server configuration

Cayu separates a server deployment's descriptive identity from its security
and lifecycle policy. `ServerConfig` is the fully resolved, validated contract
consumed by `create_server()`; it does not read environment variables or know
which secret manager an application uses.

Configured projects can apply the same contract through `cayu serve`; see
[project server](project-server.md) for its fail-closed
authentication, startup-recovery, and single-process boundaries.

## Programmatic configuration

Authentication is required unless open access is selected deliberately:

```python
from cayu.server import BasicAuth, ServerConfig, create_server

auth = BasicAuth(username="operator", password=resolved_password)
config = ServerConfig.protected(
    auth,
    deployment_name="production-eu",
)
server = create_server(cayu_app, config=config)
```

Basic-authentication realms are emitted in `WWW-Authenticate`. They must use
visible ASCII characters; embedded quotes and backslashes are escaped as HTTP
quoted-string content.

For JWT bearer tokens from an OpenID Connect provider (Cognito, Auth0, Okta,
Entra ID, Google, Workday, and others), use the built-in `OidcBearerAuth`
from the `cayu[oidc]` extra. See
[Verify OIDC bearer tokens](project-server.md#verify-oidc-bearer-tokens) for
provider values and caching behavior:

```python
from cayu.server import OidcBearerAuth, ServerConfig

auth = OidcBearerAuth(
    issuer="https://login.microsoftonline.com/<tenant-id>/v2.0",
    audience="<api-client-id>",
    required_scopes=["Cayu.Operate"],
)
config = ServerConfig.protected(auth, deployment_name="production-eu")
```

It verifies bearer tokens that clients already hold; browser sign-in flows are
not provided.

For a token you issued to a machine yourself, `BearerTokenAuth` checks it against its stored
SHA-256 digest. Put it on your own routes; as the server's auth it is a full operator login. See
[Check a bearer token you issued](project-server.md#check-a-bearer-token-you-issued).

Session-cookie, gateway, or other custom authentication keeps using the
callable dependency contract:

```python
from cayu.server import AuthenticatedAccess, ServerConfig

config = ServerConfig(
    deployment_name="preprod-eu",
    access=AuthenticatedAccess(dependency=require_operator),
)
```

An application may resolve `require_operator` or its credentials through KMS,
Vault, Kubernetes, a cloud secret manager, or any other source before building
the configuration. Cayu core does not add dependencies on those providers.

For trusted local development, the convenience profile makes every relaxed
choice visible:

```python
server = create_server(
    cayu_app,
    config=ServerConfig.local_development(),
)
```

It selects `OpenAccess`, enables generated documentation, and allows the local
Vite origin. `deployment_name="development"` alone does none of those things.

## Browser operator transport

Browser operator control requires both an application policy and authenticated
server configuration. With an already configured application policy, auth
dependency and dedicated signing key, the wiring is:

```python
from cayu.tools import BrowserControlConfig, BrowserOperatorPurpose
from cayu import CayuApp
from cayu.server import BrowserControlServerConfig, ServerConfig, create_server

cayu_app = CayuApp(
    browser_control=BrowserControlConfig(
        policy=application_browser_policy,
        guest_endpoint="wss://control.example/api/browser-control/guest",
        purpose=BrowserOperatorPurpose(
            code="manual_login", expected_origins=("https://accounts.example",)
        ),
    ),
)
# Register the application's providers, agents and admitted browser environment.
server = create_server(
    cayu_app,
    config=ServerConfig.protected(
        require_operator,
        browser_control=BrowserControlServerConfig(
            operator_origin="https://control.example",
            signing_key=browser_control_signing_key,
        ),
    ),
)
```

`application_browser_policy`, `require_operator`, and
`browser_control_signing_key` are application-supplied values, not built-in
allow-all defaults. The signing key is a dedicated 32-byte secret. Obtain it
through the application's secret configuration; do not put it in a URL or
dashboard configuration. Policy requirements and handoff steps are described in
[browser sessions](browser-session.md#private-operator-view-and-login-handoff).

`purpose` declares the application's intervention code and nonempty, sorted,
unique set of canonical HTTPS expected origins. It is copied into the exact
browser-control allocation identity; changing it cannot authorize an existing
allocation under the new declaration. The dashboard displays this declaration
separately from observed page locations. It neither grants destination access nor
proves that the current page matches an expected origin or that login succeeded.

The example uses the default `/api` mount. Adapt the guest endpoint when changing
that mount. `operator_origin` is one exact HTTPS origin, with no trailing slash,
path, query or credentials. The guest endpoint must use WSS, be reachable from
the admitted browser environment, and present a certificate trusted by that
environment. There is no plaintext or disabled-certificate-verification fallback.
The protected server and guest need the private WebSocket transport dependency.

### Colocated Docker control server

An internal-only Docker browser network cannot reach an ordinary host WSS
listener directly. For a containerized Cayu application, configure its Docker
egress adapter with `control_server_container_id=<full 64-character container ID>`.
The ID must identify the container running that application and its in-process
egress broker, not a proxy or a second independent Cayu application. Container
names and shortened IDs are rejected.

For each allocation, the adapter attaches that exact container to the new private
network with the alias `cayu-control`. Configure the guest endpoint as
`wss://cayu-control:<TLS-port>/api/browser-control/guest`. The broker sidecar uses
the same alias; the application broker listens on container interfaces without
publishing its port to the host. The control server is application-owned: binding
cleanup detaches its network endpoint but does not stop or delete the server.
Cancellation during attachment waits for the command outcome before rollback;
unconfirmed detachment leaves binding cleanup retryable. Combine this with
`reconnect_state_dir` to retain allocations across worker restart inside that exact
surviving application container. The [combined runnable composition](../examples/browser_view_reconnect/README.md)
uses SQLite, protected human review and the existing view-only Developer dashboard.
The reconnect claim binds and fences this exact attachment; container replacement
is an explicit rebuild boundary, never a same-name reconnect.

If preparation fails before returning a binding, the adapter retains the exact
rollback owner. Keep the adapter alive and call
`await adapter.drain_preparation_cleanup()` during application cleanup; retry if
it raises. Subsequent preparation also drains these owners before allocating
more resources. A timeout retains the running cleanup task rather than starting
overlapping teardown, and successful late completion retires the owner.

Deployment prerequisites:

- Provision a certificate for `cayu-control` whose issuing CA is trusted by the
  guest. For a private CA, install its public root in the guest's trust store;
  do not disable TLS verification or copy the server private key into the guest.
- Run the protected HTTPS/WSS listener on a container-reachable interface. Publish
  only the intended protected operator port, bound to host loopback for local use.
  Do not publish the broker port or enable packet forwarding/general proxying.
- The application container needs its normal Docker management access. Never
  give the browser container the Docker socket or control-server filesystem.
- Docker bind-mount sources are resolved by the Docker daemon, not inside the
  application container. Provide a private, writable shared staging directory
  mounted at the same absolute path on host and application, and set `TMPDIR`
  there so the existing broker authorization and CA mounts resolve correctly.
  Apply the same path discipline to workspace and seccomp configuration files.

The default adapter configuration still uses the host broker topology. This
option changes control-plane reachability, not approved browser destinations,
credential grants, or browser-control permissions.

Forward WebSocket upgrades and the exact HTTPS/WSS scheme through any trusted
reverse proxy. Do not enable capture of authorization headers, WebSocket
subprotocols or frame/input bodies in proxies, tracing or access diagnostics.
Guest bootstrap credentials and single-use operator transport tickets belong to
the private transport, not query parameters or ordinary API payload logging.

Guest channels, bootstrap capabilities and operator tickets have in-process
owners. Route the application's browser traffic to its owning server process;
an arbitrary load-balanced worker cannot reconstruct these transient owners from
the session store. Restart does not replay input or automatically restore control.
Open-access server configuration cannot enable this surface. A configured API
alone also does not authorize viewing: every browser action still requires an
explicit application policy decision for its exact authority.

## Independent policy groups

`ServerConfig` owns these explicit axes:

- `access`: required `AuthenticatedAccess` or deliberate `OpenAccess`;
- `api`: whether the control-plane API is exposed and its mount path;
- `dashboard`: availability, path, directory, runtime data, and an optional
  access override (otherwise it inherits the server access policy);
- `evaluation_promotion`: an optional authenticated, stateless policy for
  reviewing and exporting captured sessions as portable eval cases;
- `evals`: optional authenticated runtime wiring for one trusted corpus target,
  one durable eval store, and the embedded fenced execution coordinator;
- `docs`: generated OpenAPI, Swagger UI, and ReDoc exposure;
- `cors`: allowed origins, methods, headers, and credential behavior; and
- `lifecycle`: replay timeout, session follow-stream heartbeat and concurrency
  caps, startup recovery, inactivity fencing, durable side-effect recovery, and
  shutdown drain limits; and
- `request_timing`: optional per-request cost recording and development
  warnings (see [request timing](#request-timing)).

The packaged dashboard uses the configured local control-plane API, so an
enabled dashboard requires an enabled API. Disable both when exposing neither
surface. Server construction fails clearly when the dashboard is enabled but
its configured or packaged asset directory is unavailable or lacks an
`index.html` entrypoint. Blank directory values are rejected rather than being
interpreted as the process working directory. When generated documentation is
enabled, its reserved routes cannot also be used as the dashboard mount. CORS
credentials cannot be combined with wildcard origins, methods, or headers.
Mount paths are decoded ASGI paths: use literal path characters rather than
percent-encoded octets. Dot segments, repeated separators, backslashes, and
control characters are rejected during configuration resolution.

`AuthenticatedAccess` guards state-bearing control-plane routes and the
dashboard; the health route remains open for load balancers. Generated docs
are a separate public FastAPI surface and are not wrapped in the access
dependency, so enable `DocsConfig` only on a boundary where that exposure is
intentional.

When `lifecycle.startup_recovery_statuses` is configured, `create_server(...)`
processes one bounded incomplete-session recovery page before readiness. A
returned recovery cursor is continued after readiness by a managed background
task using the same statuses and inactivity cutoff; the task is cancelled and
awaited at shutdown. This keeps startup latency bounded without dropping older
durable recovery candidates.

The same API access policy guards `/api/contract` and
`/api/system/diagnostics`. The latter is a bounded, probe-free snapshot of
runtime-owned deployment configuration and registrations; it is not a
readiness endpoint or infrastructure monitor. Keep load balancer liveness
checks on `/api/health`.

## Deployment kind

System diagnostics report an explicit `deployment.kind`: `local`, `cloud`, or
`embedded`. This is startup metadata, not an access policy or infrastructure
probe. A deployment name, sign-in setting, Cloud credentials, or environment
name does not establish its kind.

`ServerConfig` (including `local_development()` and `protected()`) defaults to
`local`. Pass `deployment_kind="cloud"` when constructing a Cloud server;
`ServerSettings` also accepts `CAYU_SERVER_DEPLOYMENT_KIND=cloud`. Direct
`mount_cayu()` and `create_agent_service()` calls default to `embedded` when
there is no explicit kind or project startup declaration. Their optional
`deployment_kind` argument supplies that declaration for custom hosts.

`cayu serve` puts an explicit `--deployment-kind` value in its framework-owned
`ProjectControlPlaneContext`; omitting the flag leaves that declaration absent.
The standalone server defaults to `local`. A maintained service uses its explicit
kind, or `embedded` when neither the factory nor the CLI supplies one; use
`--deployment-kind local` to label a locally hosted service. Generated service
factories already forward `project_context` to `create_agent_service()`, so they
need no additional factory argument. A custom factory may forward that context
or configure its kind directly. For an explicit CLI request, Cayu checks the
returned service's resolved kind; a factory that already reports the requested kind is accepted
even without a context parameter. A mismatch refuses startup with guidance.
Conflicting explicit configuration and context declarations are rejected before
the diagnostic snapshot is captured. None of these settings grants access or
changes development/production safety checks.

`cayu cloud init` writes `--deployment-kind cloud` into the web command. For an
existing Cloud manifest, add that option to its `cayu serve` command; custom
server entrypoints must declare Cloud in their configuration. Reload workers
retain the selected CLI declaration. Cayu never rewrites captured diagnostics
after a service has been assembled.

Inspect the same protected snapshot with
`cayu diagnostics system --server-url http://127.0.0.1:8000 --json` or
`cayu diagnostics system --application AGENT --json`. A nested server uses its
mount URL, such as `http://127.0.0.1:8000/cayu`. Local HTTP credentials come from
`CAYU_API_AUTHORIZATION`; Cloud uses the selected Cloud context. Table output
summarizes deployment kind, name, access and versions. Both formats require the
same full access as System; this is not an offline database inspection command.

## Request timing

`RequestTimingConfig` turns on a pure ASGI middleware that records one entry per
HTTP request in a bounded in-memory ring buffer (`buffer_size`, default 10,000
records). Each entry holds the method, route template (such as
`/api/sessions/{session_id}`; unmatched requests are `(unmatched)`), status,
wall time, CPU time, response size, and a client key. The client key is a keyed
BLAKE2b hash of the `Authorization` header, else the `Cookie` header, else the
client address and user agent, with a per-process random key. Raw paths, IDs,
query values, cookies, credentials, and addresses are never stored or logged.
The middleware forwards every response message as it arrives, so streamed and
SSE responses are not buffered.

It is on by default where Cayu knows it is serving local development or is the
process owner:

- `ServerConfig.local_development()` enables it; pass `request_timing=None` to
  turn it off. `ServerConfig.protected(...)` and direct construction leave it
  off unless `request_timing=RequestTimingConfig()` is passed.
- `cayu serve` enables it with and without `--dev`. For maintained services it
  also covers the product API.
- `mount_cayu(...)` enables it for `OpenAccess` mounts, mounts assembled by
  `cayu serve`, and development-mode maintained services. Other authenticated
  mounts opt in with `request_timing=True` or a `RequestTimingConfig`. By
  default only the mounted Cayu routes are timed; `observe_host_requests=True`
  also times the host application's own routes and opts in to timing.

### Request log

The same middleware writes the request log on the `cayu.server.request` logger:

- With `request_log=True` (the default), one INFO line per finished request
  with its method, route template, status and duration, such as
  `GET /api/sessions/{session_id} 200 18 ms`. A request that raised before
  answering logs `500 error`, a cancelled one `cancelled`, and an event stream
  `200 stream` with its lifetime.
- With `long_request_seconds` set (default 5 seconds; `None` turns it off), a
  WARNING for a request still running after that long, such as
  `POST /api/inbox/{item_id}/settle still running after 5.0 s, no response yet
  (request 3fa2b1c9)`. A request that never answers still leaves this line; when
  it does finish, its INFO line ends with the same `(request ...)` id. Event
  streams are not reported, since they stay open by design.

Like the records, the lines carry route templates only: no raw path, ID, query
string, header or client address. `cayu serve` writes them to stdout as
`INFO:     GET /api/... 200 18 ms` and leaves out uvicorn's access log, whose
lines have no duration and carry raw paths and query strings. Set
`[tool.cayu.serve].long_request_seconds` to change the threshold, or `false` to
turn the line off. An application that runs its own server shows the lines at
the level its logging configuration gives `cayu.server.request`; without one,
Python prints only the WARNING lines.

CPU time is process CPU (`time.process_time()`, all threads) apportioned across
the requests in flight: at each request start and finish the recorder divides
the CPU used since the previous reading equally among the running requests.
That counts synchronous handlers running in the thread pool, which
`time.thread_time()` on the event-loop thread would miss, and does not count
concurrent async requests twice. CPU used while no request runs is not charged
to any request, and background work overlapping a request, such as an agent
run, is charged to it. An event stream stops accruing CPU once its response
starts.

With `warnings=True` (the default) the server logs, once per condition:

- `cayu.server.slow_request` when a GET route's p50 exceeds
  `slow_get_threshold_ms` (250 ms) after `slow_get_min_requests` requests in a
  `slow_get_window_seconds` (5 minute) window, at most once per route and
  window;
- `cayu.server.growing_cost` when a GET route's median time rises across
  `growing_cost_buckets` consecutive buckets of `growing_cost_bucket_requests`
  requests by at least `growing_cost_ratio`, which usually means it reads all
  stored history; and
- `cayu.server.hot_poll` when one client calls the same GET route more than
  `hot_poll_requests_per_minute` (12) times a minute for more than
  `hot_poll_duration_seconds` (2 minutes) and at least
  `hot_poll_identical_share` (80%) of the responses are identical. Responses
  are compared by a hash of their first MiB and length; bodies are not kept.

The protected `GET /api/diagnostics/requests?since_seconds=300&vcpu=0.5`
route summarizes the buffer: requests per minute, p50/p95 wall time, CPU seconds
per minute, and the estimated share of `vcpu` CPUs for each route, ordered by
CPU. It returns `enabled: false` when timing is off, and its own requests are
not recorded. `cayu diagnostics requests` reads it from the command line, from
a server URL or, with `--application NAME`, from a Cayu Cloud Agent; see
`cayu guide diagnostics#request-cost` for the idle-cost check.

Measured overhead is about 15 microseconds of CPU per request on an Apple M1
Pro with Python 3.14, about 0.08% of one CPU at 50 requests per second
(`tests/server/test_request_timing.py` measures it and fails above 1%).

`DashboardConfig.runtime_config` is serialized into the dashboard HTML and is
therefore browser-visible. Use it only for non-secret client configuration;
server credentials belong in the auth dependency or another trusted server-side
provider.

## Runnable-corpus promotion API

`EvaluationPromotionConfig` enables a narrow, stateless API that converts
runtime-attested terminal session evidence into a portable runnable corpus.
This embedded-server adapter is off by default. Enable it only on an
authenticated server and name the registered source agent whose evidence may be
converted:

```python
from cayu.server import BasicAuth, EvaluationPromotionConfig, ServerConfig

config = ServerConfig.protected(
    BasicAuth(username="operator", password=resolved_password),
    evaluation_promotion=EvaluationPromotionConfig(
        target_key="support.regressions",
        source_agent_name="support-agent",
        application_release_id="support-api-2026-08-06",
    ),
)
```

Preview reconstructs bounded terminal evidence, creates an editable suite and
case, and scores its assertions without executing the application. Export is
enabled only for the exact candidate most recently previewed; it downloads
deterministic portable corpus JSON and does not include the source session ID.
A changed durable snapshot, app manifest, source identity, pricing profile, or
edited candidate requires another preview.

Preview returns only candidates that satisfy the complete export contract.
Cost assertions therefore require a configured pricing profile containing the
selected currency; incompatible drafts are rejected before export is enabled.

`target_key`, `source_agent_name`, and `application_release_id` are public-safe
diagnostic configuration, not secrets or executable lookup authority. The source
agent must already be registered on the supplied `CayuApp`. The application
redactor validates all three values before the server starts. If dashboard
runtime configuration contains a validated `priceBook`, promotion uses that
same exact book for cost evidence; the exported corpus carries only its pricing
fingerprint, never the book itself.

The two promotion API routes are mounted only when this policy is configured:

- `POST /api/evals/promotion/sessions/{session_id}/preview`
- `POST /api/evals/promotion/sessions/{session_id}/export`

Both routes are request-byte bounded and covered by the server authentication
dependency. They are stateless adapters over the configured session store: they
do not save drafts, publish corpora, invoke providers or tools, or run the
exported eval. Configure the same nested fields through `ServerSettings` with
`CAYU_SERVER_EVALUATION_PROMOTION__TARGET_KEY`,
`CAYU_SERVER_EVALUATION_PROMOTION__SOURCE_AGENT_NAME`, and
`CAYU_SERVER_EVALUATION_PROMOTION__APPLICATION_RELEASE_ID`.

This adapter is independent of the Developer dashboard's current **Evaluate** action.
Configured projects started with `cayu serve` automatically publish their
registered specialists as eval targets and use durable project storage, so operators
can evaluate a terminal session, save it, approve it as a baseline, launch a
current-app trial using the mounted application's provider, tools, environment,
approvals, and policy, compare results, and download reports without adding Evals-specific
Python configuration.

## Durable Evals execution

Configured projects started with `cayu serve` do not construct Evals objects.
Cayu derives the eval store from the project's declared SQLite or PostgreSQL
storage, generates one bounded target for each registered specialist, and uses the
normal application provider, tools, environment, approvals, and runtime policy.
Each catalog request prepares and publishes the current candidate execution
profile. Generated targets require no Evals-specific Python configuration and
default to one fresh trial at concurrency one. Browser launches are pinned to
the published profile revision, while admission and workers fail closed if the
runtime identity changes before execution.
`cayu serve --dev` grants only trusted loopback product access; an authenticated
production Developer dashboard uses the same automatic assembly. Missing durable
storage or ordinary runtime authority remains visible as an operation-level
readiness reason rather than removing Evals from the dashboard.

Low-level embedded `create_server(...)` integrations have no project authority
from which to derive those decisions. They may explicitly construct
`EvalsConfig(target=..., store=...)` with a trusted `CorpusTarget` and durable
`SQLiteEvalStore` or `PostgresEvalStore`, then pass it through
`ServerConfig.protected(..., evals=...)`. `ServerSettings` cannot manufacture an
application, provider, PriceBook, database handle, or executable target from
environment text. Explicit target and store objects are excluded from model
serialization and safe summaries. See [runtime-native evals](evals.md#server-attached-durable-execution)
for the complete automatic and embedded contracts.

An explicit `EvalsConfig` uses the same conservative one-trial profile unless
the application supplies `execution_profile_policy`. Repeated or concurrent
execution requires a stable application-managed reset/isolation revision and
cannot exceed the `CorpusTarget` authority. This is trusted runtime wiring, not
an environment or browser setting; see the execution-profile example in the
Evals guide.

The resolved model is immutable, owns nested runtime JSON, and is evaluated
once when the server is created. A non-secret effective summary is available
through `config.safe_summary()`. Authentication callables and their credentials
are excluded from representations and serialization.

Changing `deployment_name` never changes any policy. It accepts any clean,
non-empty operator-defined value, such as `qa`, `production`, `preprod-eu`, or
`alice-local`. This identity is unrelated to Cayu's agent execution
`Environment`, which owns runners, workspaces, bindings, vaults, and execution
capabilities.

## Optional environment and dotenv loading

Install the source-specific loader separately:

```bash
pip install "cayu[server-settings]"
```

```python
from cayu.server import create_server
from cayu.server.settings import ServerSettings

settings = ServerSettings()
server = create_server(cayu_app, config=settings.to_config())
```

The prefix is `CAYU_SERVER_` and nested fields use `__`:

```dotenv
CAYU_SERVER_DEPLOYMENT_NAME=development
CAYU_SERVER_ACCESS__MODE=open
CAYU_SERVER_DOCS__ENABLED=true
CAYU_SERVER_CORS__ALLOWED_ORIGINS=["http://localhost:5173"]
```

Built-in Basic authentication is also source-loadable without exposing the
password in representations or serialized settings:

```dotenv
CAYU_SERVER_DEPLOYMENT_NAME=production-eu
CAYU_SERVER_ACCESS__MODE=basic
CAYU_SERVER_ACCESS__USERNAME=operator
CAYU_SERVER_ACCESS__PASSWORD=resolved-at-deploy-time
```

For application-defined authentication loaded from an external provider, pass
the resolved policy explicitly:

```python
from cayu.server import AuthenticatedAccess

settings = ServerSettings()
config = settings.to_config(
    access=AuthenticatedAccess(dependency=require_operator),
)
```

If the environment declares `CAYU_SERVER_ACCESS__MODE=external`, an explicit
policy must be supplied to `to_config()`. If it declares `open` or `basic`, an
explicit policy cannot silently replace that selection.

`pydantic-settings` provides deterministic precedence: explicit
`ServerSettings(...)` constructor values, process environment, `.env`, secret
files/customized sources, then defaults. Applications that use another source
can bypass `ServerSettings` completely and construct `ServerConfig` directly.
Missing access policy fails when settings are resolved. Unknown constructor
fields and unknown `CAYU_SERVER_` settings are rejected so misspelled policy
does not silently fall back to a default; unrelated entries in a shared `.env`
file are ignored.

File-secret directories use the same `CAYU_SERVER_` prefix and `__` nesting as
environment variables. For example, a file named
`CAYU_SERVER_ACCESS__PASSWORD` supplies the Basic-authentication password and
can be combined with mode and username from the process environment:

```python
settings = ServerSettings(_secrets_dir="/run/secrets")
```

Only regular files with the Cayu prefix are interpreted. Unknown prefixed
filenames fail validation, while unrelated files in a shared secrets directory
are ignored.

## Mounted host applications

When a product already owns the FastAPI application, select access explicitly:

```python
from cayu.server import AuthenticatedAccess, mount_cayu

mount_cayu(
    server,
    cayu_app,
    path="/internal/cayu",
    access=AuthenticatedAccess(dependency=require_operator),
    # evals=resolved_evals_config,
)
```

The host continues to own its documentation and CORS configuration.
With `BasicAuth` as the dependency, Cayu's routes refuse
[writes from another origin](project-server.md#developer-dashboard-credentials-from-the-environment);
the host's own routes are the host's to protect, for example with
`operator_context_dependency(auth)` from `cayu.server.operator_sign_in`.
`mount_dashboard()` remains a lower-level helper and does not protect a
separately mounted API automatically.

### Local single-developer apps

`OpenAccess(trusted_local_development=True)` is the embedded equivalent of
`cayu serve --dev`. Every mounted route rejects a request unless both the client
address and the `Host` header are loopback, which also blocks DNS-rebinding
pages and remote traffic through a same-host proxy that forwards client
addresses. In exchange, durable `evals` and `evaluation_promotion` work without
an auth dependency:

```python
from cayu.server import OpenAccess, mount_cayu

mount_cayu(
    server,
    cayu_app,
    access=OpenAccess(trusted_local_development=True),
    evals=resolved_evals_config,
)
```

Plain `OpenAccess()` keeps its existing behavior and still cannot enable Evals.

### Content-Security-Policy

The dashboard page sends its own `Content-Security-Policy`. It allows the one
generated inline configuration script by hash, inline styles, `base-uri 'self'`
(the page uses `<base href>` for nested routes), `blob:` and `data:` images and
media, and `connect-src` for the API origin. A host middleware that sets a policy
on every response replaces or narrows it; on the mount path, such a policy must
allow at least what `cayu.server.static.dashboard_content_security_policy()`
returns, or direct links such as `/cayu/sessions/<id>` render blank.

## Construction contract

`create_server()` requires a resolved `ServerConfig`; access, exposure, CORS,
documentation, and lifecycle policy are not accepted as separate function
arguments. Non-policy FastAPI constructor settings can be supplied through the
validated `fastapi_options` mapping. This deliberately narrow allowlist covers
API metadata, proxy root-path metadata, and a user lifespan that Cayu composes
with its own lifecycle. Routing, middleware, dependencies, exception handling,
request parsing, documentation routes, and debug behavior remain outside this
escape hatch. Cayu retains ownership of its title, documentation routes, debug
mode, startup/shutdown lifecycle, and lifespan composition.
`mount_cayu()` similarly requires an explicit `access` policy while the host
application continues to own the rest of its FastAPI configuration. This keeps
every security-sensitive choice visible in one validated model and prevents
deployment identity or convenience flags from selecting policy.
