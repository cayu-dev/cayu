# Project server process

`cayu serve` boots the application factory declared in the nearest Cayu
project. The command follows the
[application construction contract](../src/cayu/guides/application-anatomy.md):
one synchronous, zero-argument factory call creates one process-scoped
`CayuApp`. Durable stores coordinate separate processes.

## Resolve a foreground child's pending action

Query `GET /api/pending-actions?session_id=<parent>&kind=delegated_action` to
discover the exact child action holding a foreground parent. The bounded
`delegated_action` reference contains `child_session_id`, `action_kind`,
`action_id`, and `status`; it contains no child question, arguments, or answer.
The dashboard's **Open child** link leads to the action's owning session.
For a nested foreground chain, `action_kind="delegated_action"` means the
immediate child is also waiting on a child. Follow its pending-action reference
until reaching the approval/input owner; ancestor references cannot resolve it.

Inspect the child, then use `POST /api/tool-approvals/resolve` or
`POST /api/user-input/resolve` with the child's identifiers and the normal
resolution request. The parent reference is discovery, not bearer authority:
the same authentication, policy, actor, and exact-action checks apply as for a
direct child resolution. There is no independently resolvable parent copy.
After the child eventually finishes, durable delivery continues the original
parent call automatically; do not submit unrelated input to wake the parent.
If the child asks again, `session.delegated_action.updated` refreshes parent
discovery without ending another parent run or interaction.

## Serve the Developer dashboard

For trusted local development, open access requires an explicit opt-in:

```bash
cayu serve --dev --host 127.0.0.1 --port 8000
```

`--dev` uses `ServerConfig.local_development()` and registers the
demonstration provider, `DemoModelProvider`, as `demo` (never the default; an app
that registers its own `demo` keeps it), so a session started under it, by a
seeding script for example, can be answered and continued from the app or the
Developer dashboard with canned, marked replies. A protected server doesn't
register it, and answers such a session's items with 409 naming the provider.
See [the providers guide](../src/cayu/guides/providers.md). With or without `--dev`,
`cayu serve` turns on [request timing](server-configuration.md#request-timing),
so `cayu diagnostics requests` can report per-route cost from the running
process, and writes Cayu's [request log](server-configuration.md#request-log) in
place of uvicorn's access log: one line per request with its route template,
status and duration, and a WARNING for a request still running after 5 seconds
(`[tool.cayu.serve].long_request_seconds`, or `false` to turn it off; a project
served by its `service_factory` keeps the default). Without `--dev`, the command
fails closed unless an authentication target is configured:

```toml
[tool.cayu]
factory = "app:build_app"

[tool.cayu.serve]
auth = "server_auth:AUTH"
```

The target is loaded inside the project import context, before the
application factory runs, and must be a callable accepted by
`ServerConfig.protected()`: it takes the request and returns an `AuthContext`
(or a compatible mapping), or raises `HTTPException(401)`.

### Developer dashboard credentials from the environment

Cayu ships a ready-made target that reads HTTP Basic credentials from
`CAYU_OPERATOR_USERNAME` and `CAYU_OPERATOR_PASSWORD`:

```toml
[tool.cayu.serve]
auth = "cayu.server.environment_auth:OPERATOR_BASIC_AUTH"
```

`cayu new` writes this for every preset served by `[tool.cayu.serve]` (the
`agent` and `coding` presets), and `cayu cloud init` adds it to a project that
has no auth target yet. The module ships in cayu releases newer than 0.8.1; for a
project whose `cayu` requirement still allows 0.8.1 or older, `cayu cloud init`
writes a `server_auth.py` that builds `BasicAuth` from the same variables instead
(see [Cayu Cloud](cayu-cloud.md#initialize-an-agent-project)). The variables are read once, when `cayu serve` loads the
target. If either is unset, empty, or whitespace-only, the command exits before
it builds the application or binds the port:

```text
error: Basic authentication is not configured: CAYU_OPERATOR_PASSWORD is unset or
empty. Set both CAYU_OPERATOR_USERNAME and CAYU_OPERATOR_PASSWORD before starting
the server; it does not fall back to open access. ...
```

There is no fallback to open access. `cayu serve --dev` still runs without
credentials on a loopback host. Importing `cayu.server` does not read these
variables; only loading this target does.

On Cayu Cloud, both variables are provided to each Agent as secrets (an Agent
environment variable with the same name overrides them). Read them with
`cayu cloud service credentials --application APP`.

The target is built from `BasicAuth.from_environment()`, which you can call
yourself to read other variables or to configure an embedded server:

```python
# server_auth.py
from cayu.server import BasicAuth

AUTH = BasicAuth.from_environment(
    "ADMIN_USERNAME",
    "ADMIN_PASSWORD",
    realm="Support tools",
)
```

`from_environment` delegates to the `BasicAuth` constructor, so requests are
checked the same way, with constant-time comparison. A missing or invalid
variable raises `AuthConfigurationError` (a `ValueError`) that names the
variable and never includes its value. Pass `environ=` to read from a mapping
instead of `os.environ`.

A browser sends a saved Basic login on requests that other sites make too. So
`BasicAuth` refuses a write (any method but `GET`, `HEAD` and `OPTIONS`) with 403
when `Sec-Fetch-Site` says another origin made it, or, from a browser that doesn't
send that header, when the `Origin` host isn't the request's `Host`. This holds
wherever `BasicAuth` is the dependency: `cayu serve`, `create_server`, `mount_cayu`,
and the fallback of `ProxyIdentityAuth`. Scripts and the CLI send neither header
and are unaffected. A proxy in front should pass the browser's `Host` on. If a
page on another origin has to write with this login, pass
`same_origin_writes=False` and restrict the allowed origins yourself; allowing an
origin in the server's CORS settings doesn't lift the refusal.

### Use your own authentication

`[tool.cayu.serve].auth` accepts any request-to-`AuthContext` dependency.
For bearer tokens from your organization's identity provider, use
[`OidcBearerAuth`](#verify-oidc-bearer-tokens). For another authentication
system, expose a callable that verifies the request and returns `AuthContext`,
then set `auth = "operator_auth:AUTH"` to its module and attribute.

This guards access to the Agent's Developer dashboard: the sessions
API, the dashboard pages, and `/cayu/` on Cayu Cloud. It is not end-user product
login. Customer identity for a product belongs in the service preset's
`AuthenticatedProductAccess` (see
[Serve a maintained public-agent service](#serve-a-maintained-public-agent-service)).
`AuthContext.tenant` is actor provenance only; it does not filter Cayu data.
When a custom target is configured, the `CAYU_OPERATOR_*` variables Cayu Cloud
provides are simply unused, and `cayu cloud init` leaves the target alone.

`--auth module:attribute` overrides the configured target. `--dev` and
`--auth` are mutually exclusive; explicit `--dev` selects the open local
profile even when the project also has deployment authentication configured.
Host and port always reach uvicorn as concrete values.

### Verify OIDC bearer tokens

`OidcBearerAuth` checks JWT bearer tokens issued by an OpenID Connect provider
such as Amazon Cognito, Auth0, Okta, Microsoft Entra ID, Google, or Workday.
It needs PyJWT, which the `server` extra includes (`cayu[oidc]` still works
too). Build the target from the environment:

```python
# operator_auth.py
from cayu.server import OidcBearerAuth

AUTH = OidcBearerAuth.from_environment(required_scopes=["cayu:operate"])
```

```toml
[tool.cayu.serve]
auth = "operator_auth:AUTH"
```

`from_environment()` reads the issuer URL from `CAYU_OIDC_ISSUER` and the
expected audience from `CAYU_OIDC_AUDIENCE` (a comma-separated list is
accepted) when `cayu serve` loads the target. If either is unset or empty, or
the issuer isn't a usable HTTPS URL, it raises `AuthConfigurationError` (a
`ValueError`) that names the variable and never includes its value, and the
command exits before it builds the application; it does not fall back to open
access. `cayu serve --dev` doesn't load the target, so local development needs
neither variable. Pass other variable names as the first two arguments, and any
constructor option as a keyword argument.

Each request must send `Authorization: Bearer <JWT>`. The verifier:

- reads `{issuer}/.well-known/openid-configuration`, requires its `issuer` to
  match exactly, and loads signing keys from its `jwks_uri` (pass `jwks_url=`
  to skip discovery);
- accepts only asymmetric signatures (`RS*`, `PS*`, `ES*`, `EdDSA`) made by the
  JWKS key named by the token's `kid`, never `none` or `HS*`;
- requires `iss`, `aud`, and `exp`, checks `nbf` and `iat` when present, and
  allows 60 seconds of clock skew (`leeway_seconds=`);
- maps `sub` (or `subject_claim=`) to `AuthContext.subject`. When
  `tenant_claim=` is set, that claim is required and becomes
  `AuthContext.tenant`, which is actor provenance only;
- can require claims or exact claim values (`required_claims=`) and scopes from
  `scope` or `scp` (`required_scopes=`; a missing scope gets 403
  `insufficient_scope`).

A claim name is used as written, so namespaced claims such as
`"https://example.com/org_id"` or `"custom:tenant_id"` work. Pass a tuple such
as `("org", "id")` for a nested claim.

Rejected requests get 401 with `WWW-Authenticate: Bearer realm="Cayu"`, plus
`error="invalid_token"` when a token was sent. Response bodies and logs never
include the token. If no signing keys can be fetched, requests get 503 rather
than 401. If the issuer answers with a key set that has no usable keys, tokens
get 401: the issuer has withdrawn its keys, so this is not an outage.

Keys are cached for the JWKS response's `Cache-Control: max-age`, kept between
one minute and one day (10 minutes when the header is absent). A token with an
unknown `kid` triggers at most one refetch every 30 seconds, so rotated keys are
picked up without letting clients force a fetch per request, and concurrent
requests share one fetch. Every JWKS document the issuer serves (HTTP 200 with
a `keys` array) replaces the cached keys, so a key it removes, or all of them,
stops verifying tokens at the next refresh. Only when the issuer can't be reached, or returns an error, a
malformed document, or one over 256 KiB, do the previous keys stay in use, for
at most an hour after they expire. Set `max_stale_seconds=` on
`OidcSigningKeys` (0 to 24 hours) to change that: a longer window rides out
longer issuer outages, and a shorter one limits how long keys stay trusted
while the issuer can't be checked. Key fetches ask for an uncompressed body and
refuse compressed responses. Issuer and JWKS URLs must use HTTPS;
`allow_insecure_loopback=True` admits `http://` on a loopback host for local
testing only.

Typical values:

| Provider | `CAYU_OIDC_ISSUER` | `CAYU_OIDC_AUDIENCE` | Notes |
| --- | --- | --- | --- |
| Amazon Cognito | `https://cognito-idp.<region>.amazonaws.com/<user-pool-id>` | App client ID | Access tokens have no `aud`; pass `audience_claim="client_id"` and `required_claims={"token_use": "access"}`. |
| Auth0 | `https://<your-auth0-domain>/`, with the trailing slash | API identifier | Custom claims are namespaced; Auth0 Organizations put the organization in `org_id`. |
| Okta | `https://<org>.okta.com/oauth2/default` or another custom authorization server | `api://default` or your API audience | Scopes arrive in `scp`. |
| Microsoft Entra ID | `https://login.microsoftonline.com/<tenant-id>/v2.0` | The API's application (client) ID | Set the API's `requestedAccessTokenVersion` to 2 so access tokens use this issuer. Use a single-tenant issuer; `tid` holds the tenant. |
| Google | `https://accounts.google.com` | Your OAuth client ID | Verifies Google ID tokens; Google access tokens are not JWTs. |
| Workday or another OIDC provider | The `issuer` from its discovery document | The client ID or API audience it puts in tokens | Any provider that publishes discovery and a JWKS works. |

`OidcBearerAuth` verifies tokens that clients already hold. It does not provide
browser sign-in: there are no authorization-code redirects, callback routes,
refresh tokens, or session cookies. For browser access, put an identity-aware
proxy or your own login service in front of the server and have it forward the
token as a bearer header. API clients and scripts can obtain tokens directly,
for example with the client-credentials grant.

The parts work on their own. `await auth.verify_token(token)` returns the
verified claims or raises `OidcTokenError`, `await auth.verify_request(request)`
does the same from a request's header, and `auth.auth_context(claims)` builds
the `AuthContext`. `claims_mapper=` chooses what goes into
`AuthContext.claims`; by default it keeps `iss`, `sub`, `aud`, `azp`,
`client_id`, `scope`, `scp`, `exp`, and `iat`. `OidcSigningKeys` holds the
discovery and key cache and can be shared by verifiers with different
requirements. Pass `http_client=` (an `httpx.AsyncClient`) to send key fetches
through your own proxy or transport.

### Check a bearer token you issued

When a machine calls a few of your own routes, such as a monitor that reads one report, give
it a token and store only the token's SHA-256. `BearerTokenAuth` is a FastAPI dependency that
checks it:

```python
from fastapi import APIRouter, Depends

from cayu.server import AuthContext, BearerTokenAuth

report_reader = BearerTokenAuth.from_environment(
    "REPORT_READER_SHA256",
    subject="report-reader",
)
router = APIRouter(prefix="/reports")


@router.get("/latest")
async def latest(caller: AuthContext = Depends(report_reader)):
    return {"read_by": caller.subject}
```

Make the token and its digest without printing the token or typing it into a command, so it
stays out of the shell's history:

```bash
(umask 077 && python3 -c 'import secrets; print(secrets.token_urlsafe(32), end="")' > reader-token)
python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read().strip()).hexdigest())' < reader-token
```

The second command prints the digest: set `REPORT_READER_SHA256` to it. Move `reader-token` to
the caller's secret store and delete the file. The caller sends
`Authorization: Bearer <token>`. A token made this way doesn't look like a digest, so pasting
it into the variable by mistake is refused at startup. A token of 64 hexadecimal characters
would be taken for a digest that nothing matches.

- **Replacing a token.** The variable is read once, when `from_environment` is called. Add the
  new digest after a comma and restart, move the caller to the new token, then remove the old
  digest and restart again. Each entry is the 64 hexadecimal characters of a SHA-256, in either
  case and without a prefix. A malformed, empty or repeated entry raises
  `AuthConfigurationError` with the variable and the entry's position, never its value.
- **No digest.** When the variable is unset or blank, no token is accepted, and a warning in the
  log at startup names the variable. `token_count` is 0 then.
- **Refusals.** A missing, repeated or malformed `Authorization` header, another scheme or an
  unknown token gets 401 with `WWW-Authenticate: Bearer realm="Cayu"`, plus
  `error="invalid_token"` when a token was sent.
- **A route people read too.** `fallback=` names another auth dependency, such as
  `BasicAuth.from_environment()`. It answers every request that carries no accepted token.
- **Digests from elsewhere.** `BearerTokenAuth(digests, subject=...)` takes the digests
  themselves.

The token can do whatever the routes behind the dependency do, so put it only on the routes the
caller needs. It isn't a read-only login for Cayu's own API: as the server's auth, or passed to
`operator_person_dependency`, it is a full operator login that can also write.

To let a machine use Cayu's own API beside people a sign-in proxy signs in, wrap the proxy's
auth and give the token a role:

```python
from cayu.server import BasicAuth, BearerTokenAuth, ProxyIdentityAuth

AUTH = BearerTokenAuth.from_environment(
    "MONITOR_TOKEN_SHA256",
    subject="monitor",
    claims={"role": "member"},
    fallback=ProxyIdentityAuth.from_environment(fallback=BasicAuth.from_environment()),
)
```

The proxy's role rules hold for its people as before, and for the token: `member` reads and
decides what waits in the inbox, `admin` and `developer` do everything. No role is read-only.
Without a role the rules know, this raises `AuthConfigurationError` at start. Give a role only
here, or when your own code reads it: an auth without role rules ignores it on Cayu's API. In
the other order, `ProxyIdentityAuth(fallback=BearerTokenAuth(...))`, the token gets the proxy's
`fallback_role`, which is `admin` unless you change it. On your own routes, use
`operator_context_dependency(auth)` as the `fallback`; the token needs no role there.

### Trust a sign-in proxy

When a sign-in proxy in front of the server signs people in (Cayu Cloud's router
does), `ProxyIdentityAuth` trusts the short-lived signed identity it adds to each
request as `X-Cayu-Identity`, and falls back to another dependency for requests
without one. The ready-made `cayu.server.environment_auth:OPERATOR_BASIC_AUTH`
target turns it on, with the operator login as the fallback, when
`CAYU_PROXY_IDENTITY_ISSUER`, `CAYU_PROXY_IDENTITY_AUDIENCE` and
`CAYU_PROXY_IDENTITY_JWKS_URL` are set (and optionally
`CAYU_PROXY_IDENTITY_HEADER`); set all three or none. To build it yourself:

```python
# operator_auth.py
from cayu.server import BasicAuth, ProxyIdentityAuth

AUTH = ProxyIdentityAuth(
    issuer="https://sign-in.example.com",
    audience="my-agent",
    jwks_url="https://sign-in.example.com/jwks",
    fallback=BasicAuth.from_environment(),
)
```

A request with the header must verify (ES256, the right `typ`, issuer and
audience, at most two minutes old, with a `jti`) or it gets 401; it never falls
through to the fallback. The person's id is `AuthContext.subject`, their
Organization is `tenant`, and `claims` holds their `role`, `name` and `email`. On
the control plane `admin` and `developer` use every route, and `member` may only
read and decide (approvals, questions, inbox items and knowledge proposals);
pass `control_plane_roles=ControlPlaneRoles(...)` to change which roles do which.
The fallback acts as `admin`. A request with neither the header nor the
fallback's credentials gets 401 with `WWW-Authenticate: ProxyIdentity
realm="Cayu"`, not the fallback's Basic challenge, so a person whose proxy
sign-in expired sees the page's own sign-in-again message instead of the
browser's credential box; a wrong Basic login still gets the Basic challenge.
`auth.product_dependency(roles=...)` gives a
product the person as a `ProductPrincipal`, with the token's `name` and `email`
as its display `name` and `email`. `create_resource_router(authenticate=...)`
accepts that dependency with `principal_subject=`, which maps the principal to the
subject its resource access policy resolves (see
[resource access](resource-access.md#product-http-integration)). The header format and every check
are in the [runtime contracts](runtime-contracts.md#trusted-proxy-identity).

### Sign operators in to the project's own routes

The project's own routes (`[tool.cayu.serve] routers`) sit outside the Developer
dashboard's auth. When their people are the Agent's operators, as on a web app for its
own team, `cayu.server.operator_sign_in` signs them in with the same auth and gives
each request the person behind it:

```python
# project_routes.py, named in [tool.cayu.serve] routers = ["project_routes:build_router"]
from fastapi import APIRouter, Depends

from cayu.server.operator_sign_in import OperatorPerson, operator_person_dependency


def build_router(app, *, development, auth=None):
    person = operator_person_dependency(auth, development=development)
    router = APIRouter(prefix="/app")

    @router.get("/whoami")
    async def whoami(signed_in: OperatorPerson = Depends(person)):
        return {"subject": signed_in.subject, "role": signed_in.role, "name": signed_in.name}

    return router
```

- `auth` is the dependency `cayu serve` resolved (`--auth` over `[tool.cayu.serve].auth`).
  A `ProxyIdentityAuth` is asked only who is calling (`authenticate`), so its
  control-plane route rule, which lets a `member` use only Cayu's read and decision
  routes, doesn't refuse members on the project's routes. `Depends(auth)` on its own
  applies that rule.
- `OperatorPerson` has the `subject`, the `role`, `may_decide`, `may_change`, and the
  `name` and `email` when Cayu Cloud's sign-in sends them. The default rule,
  `OperatorRoles()`, is Cayu Cloud's: `admin`, `developer` and `member` may read and
  decide, `admin` and `developer` may change things, and a caller with no role (the
  operator login without Cloud's identity header) is `admin`, since the auth target
  already gives it the whole Developer dashboard. Any other role gets 403, and so does a
  role the auth's `control_plane_roles` keeps off the Developer dashboard: under
  `OPERATOR_ONLY_AUTH` a `member` is the application's own user, not an operator.
  `rule=operator_roles(auth, decide=..., person=...)` keeps that and changes only who
  decides or what the person is built as. `rule=OperatorRoles(roles=..., decide=...,
  change=...)`, or any function from `AuthContext` to a person, replaces it whole, without
  the auth's roles; `may_change_dependency(person)` refuses people who may not change
  things.
- Under `cayu serve --dev`, `auth` is `None` and the person is the one running the
  server, `dev:<user>` as `admin` (`LocalOperator`), admitted only from a loopback
  client that addresses the server by a loopback name. Outside `--dev`, `auth=None` is
  refused when the routes are built.
- A write (any method but `GET`, `HEAD` and `OPTIONS`) whose `Sec-Fetch-Site` or
  `Origin` names another site gets 403. `ProxyIdentityAuth` checks one with its
  identity itself, against the origin the proxy signed; for any other sign-in the
  `Origin` host must be the request's `Host`.

An application that mounts Cayu with `mount_cayu` uses the same part with the dependency
it gives `AuthenticatedAccess`, or with `None` and `development=True` beside
`OpenAccess(trusted_local_development=True)`.

### Describe the project's own routes

`GET /api/project-routes` answers with an OpenAPI document of the routes the server serves
besides Cayu's own: the routers in `[tool.cayu.serve] routers`, or the host application's
routes around `mount_cayu`. Each route appears with its method and path, and with the
summary, parameters, request body and answer its function declares, so give a route a
`summary`, a docstring and typed parameters and return values to have them listed. A route
declared with `include_in_schema=False` is left out, and so are the routes of an
application attached with `mount()`, which FastAPI describes separately. Callers who may read Cayu's API may
read the description, a `member` behind a sign-in proxy included; it says what the routes
are, and each route still decides who may call it. On Cayu Cloud,
`cayu cloud agent routes --application AGENT` prints it.

### Sign in as a person locally

`cayu serve --identity-proxy` runs a development stand-in for Cayu Cloud's router in
front of the server, so the app takes its deployed sign-in path on your machine:

```bash
cayu serve --identity-proxy --as alice --org acme --role member --name "Alice Example"
```

It loads the project's real `[tool.cayu.serve].auth` (or `--auth`), serves it with
`ServerConfig.protected`, and calls the project's routers with `development=False`.
It makes an ES256 key that lives only in this process, sets the
`CAYU_PROXY_IDENTITY_*` variables to an issuer that never resolves
(`https://identity-proxy.cayu.invalid`), and registers the proxy before it imports
any project code (eval targets included), so
`ProxyIdentityAuth.from_environment()` (in `environment_auth` or the project's own
code) trusts it. Copied to a deployment, those variables fail at startup: only a
registered proxy is trusted under that issuer. If `CAYU_OPERATOR_USERNAME` or
`CAYU_OPERATOR_PASSWORD` is unset, it sets a random one for this process and prints it;
a password you set yourself is never printed.

Each request is signed in as:

- the person an `X-Cayu-Dev-Person` header names: a subject, or
  `sub=bob&org=acme&role=developer&name=Bob&email=bob@example.com`;
- otherwise the person picked at `/.cayu/sign-in`, kept in a `cayu-dev-person` cookie
  (a cookie that names nobody is ignored);
- otherwise the `--as` person, or the table's `default`.

`/.cayu/sign-out` signs out, even from the default person, until someone is picked
again. The token's `origin` is the request's own, so cross-origin writes are refused
as they are deployed. A client-sent `X-Cayu-Identity` is always removed, and the
header and cookie never reach the app.

The people to pick from can be listed in `pyproject.toml`. Every `cayu serve` reads the
table, so `cayu check`, including `--deploy`, reports a person without a subject, an
unknown role or key, or a `default` that names nobody:

```toml
[tool.cayu.serve.identity_proxy]
default = "alice"

[[tool.cayu.serve.identity_proxy.people]]
subject = "alice"
org = "acme"
role = "member"
name = "Alice Example"
email = "alice@example.com"
```

`--identity-proxy` refuses `--dev`, a non-loopback `--host`, and a process where the
`CAYU_PROXY_IDENTITY_*` variables are already set. It signs requests in only when
their `Host` is a loopback name, so a page that rebinds its own name to 127.0.0.1
can't act as anyone. Any process on the machine can still pick a person, the same
trust `--dev` has. If the auth target isn't a `ProxyIdentityAuth`, it warns that the
proxy changes nothing for `/api`. With `--reload`, each worker makes its own key.

In tests, `cayu.server.development_identity.DevelopmentIdentityProxy` mints the same
tokens without a server:

```python
from cayu.server import ProxyIdentityAuth
from cayu.server.development_identity import DevelopmentIdentityProxy

proxy = DevelopmentIdentityProxy()
auth = ProxyIdentityAuth(
    issuer=proxy.issuer, audience=proxy.audience, signing_keys=proxy.signing_keys()
)
client.get("/app/whoami", headers=proxy.headers("alice", org="acme", name="Alice"))
```

`proxy.middleware(app, people=..., default=...)` puts it in front of any ASGI app,
and `proxy.register()` makes `ProxyIdentityAuth.from_environment(environ=proxy.environment())`
trust it.

The command also assembles project identity, release identity, and durable
Evals storage before it constructs the server. It reads `[project].name`,
the application's [release identity](runtime-contracts.md#release-identity)
(usually `CAYU_RELEASE_ID`), and the same `CAYU_DATABASE_URL` or
`[tool.cayu.session_store]` declaration used by session tooling. Development
may create the project-local `data/cayu.db` default; production without an
explicit or already-discovered durable store keeps Evals storage gated rather
than guessing. After the application factory returns, Cayu publishes one
bounded executable eval target per registered specialist, plus the eval
targets the project declares in `[tool.cayu.evals].targets` (see
[Evals](evals.md)). An optional
`[tool.cayu.evals.default_judge]` declaration can also publish one exact,
tool-free model judge; it must name an already-registered provider, privacy
policy, same-model decision, and bounded time/token ceilings. An explicit
`[tool.cayu.evals].price_book = "bundled-public"` selection additionally makes
the packaged public-rate snapshot available for generated candidate budgets
and an optional judge cost threshold. Run `cayu guide evals-first` and `cayu
guide evals-ai-quality` for the Developer dashboard workflows.

Incomplete-session startup recovery is off by default. Opt in with both a
bounded status set and an inactivity fence:

```toml
[tool.cayu.serve]
auth = "server_auth:AUTH"
startup_recovery_statuses = ["pending", "running", "interrupting"]
recovery_inactive_after_seconds = 900
```

Only the recovery statuses supported by `IncompleteSessionsRecoveryRequest`
are accepted. An inactivity threshold without statuses is rejected. The
server's existing persisted-event and interruption-cascade lifecycle remains
part of `create_server`; this option controls only the explicit incomplete
session sweep.

`cayu serve` reports project discovery, factory, auth-target, optional
dependency, server construction, port binding, startup, and termination
failures through its process exit in the default, non-reloading mode. That mode
boots one uvicorn process with one application object. Project-side `SystemExit`
during import or construction is reported as a labeled startup error; Uvicorn's
own intentional process exit keeps its status. The opt-in reload mode below
reports worker startup errors while its supervisor continues watching for fixes.
Multi-process serving without reload remains outside this command's scope.

## Configure dashboard prices

Pass a PriceBook JSON file to `cayu serve --dev --price-book prices.json`, or
set a project default:

```toml
[tool.cayu.serve]
price_book = "prices.json"
```

The project setting is relative to the project root. A CLI path is relative
to the directory where you invoked the command and overrides the project
setting. Use the same PriceBook JSON format as `cayu session usage --price-book`
(or `cayu.budgets.pricing.dump_price_book`). The file must be at most 1 MiB and
pass the dashboard's existing PriceBook validation before the agent factory
is built. Malformed or unreadable files stop startup; they never silently
turn pricing off. The book reaches `DashboardConfig.runtime_config["priceBook"]`
for dashboard cost estimates; it does not change a runtime spending policy.
Without either option, dashboard pricing is unchanged.

The selection is preserved by `--reload`; each new worker reads the selected
file. For projects using `service_factory`, the service owns its dashboard
configuration: set its `DashboardConfig.runtime_config["priceBook"]` there.
The serve option and project key are rejected for those projects.

## Reload Python code during development

Reload is off by default. To restart automatically when Python source under the
resolved project root changes, use:

```bash
cayu serve --dev --reload
```

A supervisor starts a fresh worker after the previous worker exits. Each worker
constructs its own application or maintained public service, applies the same
access and startup-recovery settings, and runs the normal server lifecycle.
The supervisor does not construct an application or open project stores.
`--reload` does not enable `--dev` or weaken authentication; omit `--dev` to use
the configured protected access while developing. `--dev` remains loopback-only.

Each worker startup prints a warning: in-memory state is lost on restart and
active runs can be interrupted. In-memory stores are allowed for disposable
experiments. Persistent stores retain saved data, but do not keep active runs
uninterrupted; the normal recovery rules still apply. A run still in flight when
the worker exits can remain `running` in its durable record until explicitly
recovered; reload does not enable the optional startup-recovery sweep.
HTTP requests get up to five seconds to drain before cancellation, followed by
the existing Cayu application shutdown grace period. The next worker starts
only after the old process exits. Use reload for local
development, not production.

The watcher observes Python source edits, creation and deletion using the
`watchfiles` dependency included in the server extra; it does not rebuild
dashboard assets. Synchronous factories run before the worker event loop starts,
just as in ordinary serving, so they may use `asyncio.run()` during construction.
Cloud deployment checks reject a web command containing `--reload`.
Restart the command manually after changing environment variables, dependencies
or non-Python configuration. If an edit prevents worker startup, the supervisor
keeps watching: correct the source and save again to start another worker.
Stop the command with Ctrl+C to shut down the worker and supervisor.

## Serve a maintained public-agent service

Projects generated with `cayu new NAME --preset service` also declare:

```toml
[tool.cayu]
factory = "app:build_app"
service_factory = "service:build_service"
```

For these projects, `cayu serve` loads the service factory with an explicit
`development` or `production` mode and serves its assembled FastAPI product app
on the same listener as the separately mounted `/cayu/` Developer dashboard.
The service factory, not `[tool.cayu.serve].auth`, owns the distinct customer
and Developer dashboard policies. Supplying both configurations is rejected rather than
silently choosing one.

Current generated factories also accept the optional, framework-owned
`project_context` keyword and pass it to `create_agent_service(...)`. Older
factories still start, but cannot receive automatic Evals project assembly.
`cayu check --json` reports that exact migration state; use
`cayu generate service-context --dry-run` and then
`cayu generate service-context` for an unmodified generated factory.

`cayu serve --dev` remains loopback-only and selects the generated development
adapters. Without `--dev`, serving refuses to start if the service manifest
reports development or placeholder product access, open or placeholder Developer
dashboard access, a development-only product identity store, a non-durable runtime session
store, or a missing or non-durable runtime task store. Run
`cayu check --deploy --fail-on warning --json` for the stable diagnostic codes.
Passing an arbitrary ASGI object from `service_factory` is rejected as
unverified; Cayu does not scan host route source or claim authorization it
cannot observe.

Maintained product creation accepts at most 1 MiB of encoded JSON and rejects
duplicate object keys before FastAPI validation. Product responses are marked
`Cache-Control: private, no-store`.

The generated service sets `execution_timeout_s=3600` (an hour) on
`create_agent_service`, since an agent job with many model and tool calls can take
tens of minutes. Choose a duration for the slowest expected job, including model and
tool waits; set it to `None` only to deliberately allow unbounded execution. The framework
constructor defaults to `None`, so existing applications keep their configured
behavior. The timer starts when a new product operation begins running, and its
stored finish-by deadline survives recovery. Queue wait is excluded.

A deadline stops execution and fails the attached ordinary task with
`ExecutionDeadlineExceeded` after cancellation drains. The dashboard shows the
expiry beside the session and labels its outcome **timed out**. A session can
remain interrupted with accounting or external-operation recovery evidence;
that evidence is retained even though the job and product operation failed.
Expiry does not prove that a remote effect never happened. Inspect the retained
recovery state before retrying work with external side effects.

The built-in listener uses HTTP. A production public service must run behind a
trusted TLS-terminating ingress or reverse proxy with the backend listener
restricted to that trusted network. Expose only HTTPS to customers and
dashboard users; neither bearer policy is safe over a directly exposed HTTP
connection.

### Customer and Developer dashboard access with OIDC

The service factory can take both policies from one OIDC provider. Share the key
cache, take the tenant from a verified claim for customers, and require a
separate scope for the Developer dashboard:

```python
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    OidcBearerAuth,
    OidcSigningKeys,
)

keys = OidcSigningKeys("https://example.okta.com/oauth2/default")
customers = OidcBearerAuth(
    issuer=keys.issuer,
    audience="api://support-agent",
    signing_keys=keys,
    tenant_claim="org_id",
)
operators = OidcBearerAuth(
    issuer=keys.issuer,
    audience="api://support-agent",
    signing_keys=keys,
    required_scopes=["cayu:operate"],
)

product_access = AuthenticatedProductAccess(dependency=customers.product_dependency())
operator_access = AuthenticatedAccess(dependency=operators)
```

`product_dependency()` returns a `ProductPrincipal` whose `tenant_id` and
`subject_id` come only from the verified token. A token without a non-blank
string tenant claim is rejected with 401; there is no default tenant. Pass
`tenant_claim=` to `product_dependency()` to use a different claim than the
verifier's own. The principal's optional `name` and `email` come from the
`name` and `email` claims (`name_claim=` and `email_claim=` choose others, `None`
leaves one out); they are for display only, are left out of `repr`, and a value
that is too long or holds control or bidirectional characters is `None` rather than a refused
token. Nothing in Cayu keys on them: operation fingerprints, receipts and
decisions use `tenant_id` and `subject_id`. `cayu check --deploy` treats this like any other
`AuthenticatedProductAccess` and `AuthenticatedAccess`. Keep the two policies
distinct, here with a scope; a separate audience also works. A customer token
must not be able to reach the Developer dashboard.

## Migrate storage before starting a release

A production server validates its Postgres schema at startup and never
migrates it. Deploy each release in this order:

1. Run `cayu storage migrate` once, as a one-off task from the release image,
   with the service's exact environment and secrets. Without `--postgres`, the
   command reads the same `CAYU_DATABASE_URL` or `[tool.cayu.session_store]`
   declaration as `cayu serve`, so the connection string stays out of the task
   command line. Set `CAYU_DATABASE_DIRECT_URL` as well when
   `CAYU_DATABASE_URL` goes through a transaction-pooling proxy.
2. Start `cayu serve` and any `cayu worker` processes only after that task
   exits `0`.

`cayu storage status --json` tells the deploy step beforehand whether the
database is up to date (exit `0`), needs a forward migration (exit `3`), or
cannot be migrated by this build with the given inputs (exit `4`). See
[Deployment migration step](session-store-targets.md#deployment-migration-step)
for the status fields, provider-managed backup references
(`--backup-managed`), and the empty-database rule.

## Check that paused sessions resume on a release

Runtime meets a stored session at one of two boundaries. At `continuation`
(a pending approval, user input, tool round, child wait, model-completion
stage or provider-operation resolution, or an invocation that has not released
its run) the release must reuse the paused invocation's
profile exactly, except for the components Runtime keeps from it (its system
prompt and recorded run settings). At `resume` (the last invocation released
with nothing pending) the release is compared with the session's expected
profile and, when the application configures one, its `ExecutionProfilePolicy`.
To check this before publishing a release:

1. Read the stored profiles from the release that is serving now with
   `GET /api/sessions?include=execution_profile` (or
   `GET /api/pending-actions?include=execution_profile` for only the sessions
   with pending actions). Each response gains an `execution_profiles` list in
   the same order as `sessions` or `actions`. Each item reports the session's
   `boundary`; use `active_invocation.profile` when it is `continuation` and
   `expected` when it is `resume`. An item with `boundary: null` cannot be
   predicted; treat it as at risk. It either has an entry in `issues` (a
   damaged or unreadable record) or no profiles at all (a session created
   before execution profiles).
2. Write one entry per session, copying `agent_name`, `environment_name`,
   `provider_name`, `model` and `causal_budget_id` from the session itself:

   ```json
   {
     "sessions": [
       {
         "id": "session id",
         "boundary": "continuation",
         "agent_name": "assistant",
         "environment_name": null,
         "provider_name": "openai",
         "model": "gpt-5",
         "causal_budget_id": "session id",
         "expected_profile": {"schema_version": 6, "fingerprint": "...", "components": []}
       }
     ]
   }
   ```

   Every field is required. `environment_name: null` means the session has no
   environment, not the application default. `causal_budget_id` selects the
   causal-scoped budget limits the session runs under. If the listing shows a
   redacted or aliased `causal_budget_id` (the server hides ids that contain a
   workload secret), the exact id cannot be passed back, so that session's
   causal budget limits are not predicted.
3. Run `cayu execution-profile predict --input sessions.json --json` as a
   one-off task from the new release image, with the environment the release
   will serve with (including `CAYU_RUNTIME_BUILD_PROVENANCE` when you set it).
   It exits `0` when every entry will resume and `3` when at least one may not.
   Each prediction reports `outcome` (`exact_reuse`, `rejected`,
   `policy_dependent` or `not_comparable`), `admits`, and the
   `changed_component_classes`, for example `direct_tools` when a tool changed.

`cayu execution-profile candidates --json` prints each agent's candidate
profile on its own, and `cayu execution-profile compare SESSION_ID` compares one
session in the project's store with this build class by class and explains
each change. These commands build the application from the project
factory, never start it, write sessions, or call models or tools, and close it
before exiting; only `compare` reads a stored session. Whatever the factory does while constructing the
application, such as opening a store, still happens. Profiles include the typed
egress authority (policy names, destinations, allowed methods and paths), so
keep the files as private as the release configuration. See
[Predicting profile admission before a release](runtime-contracts.md#predicting-profile-admission-before-a-release)
for the full rules.
