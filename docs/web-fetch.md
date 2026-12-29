# WebBridge: explicit web execution profiles

`WebBridge` is the low-friction construction boundary over Cayu's ordinary web
tools. The application selects one profile at setup; the model still sees only
the stable `web_search`, `web_fetch`, and `screenshot_page` schemas supported by
that profile.

| Profile | Tools | Executes in | Credentials | Isolation and cost |
| --- | --- | --- | --- | --- |
| `WebBridge.trusted_local()` | `web_fetch` | trusted Cayu host process | none | DNS/URL admission, not process or network isolation; ordinary host network cost |
| `WebBridge.hosted(adapter=...)` | adapter-supported `web_search` and/or `web_fetch` | trusted hosted-adapter path | declared `SecretRef` values resolved by the invocation credential proxy | provider request, usage, and cost semantics; no runner/browser authority |
| `WebBridge.sandboxed_browser(...)` | `web_fetch`, `screenshot_page` | exact admitted runner | none in browser state | brokered egress, confirmed cancellation/cleanup, pinned worker handshake, runner and artifact cost |
| `WebBridge.routed(routes=..., policy=...)` | `web_fetch` | only the explicitly selected route | each route retains its own authority | finite application-owned fallback graph plus durable denial circuit |

Construction fails if the adapter exposes no supported capability, a hosted
adapter does not declare reference-only credential authority, the sandboxed
environment lacks a configured artifact store, or the pinned browser image and
worker do not match the runner-owned workload authority. A static environment
must already expose admitted runner evidence. An `EnvironmentFactory` instead
exposes side-effect-free pre-create evidence plus the same workload and artifact
authority, so a `VirtualEgressEnvironmentFactory` can be assembled during agent
registration before its per-session runner exists. The sandboxed tools bind the
configured runner candidate, exact environment/egress authority, workload, and
artifact-store identity and revalidate all four after the factory materializes the session runner. Browser
or provider failure, missing capability, and egress denial never cause fallback
to host-process fetching or another provider.

```python
from cayu import AgentSpec
from cayu.tools import WebBridge

bridge = WebBridge.trusted_local()
app.register_agent(
    AgentSpec(name="researcher", model="your-model"),
    tools=bridge.tools,
    execution_requirements=bridge.execution_requirements,
)
```

Changing `bridge` is application configuration; prompts do not choose the
provider or security profile. See the complete
[`browse -> extract -> verify`](../examples/webbridge/research.py) and
[`external cron -> Task -> worker -> agent`](../examples/webbridge/daily_check.py)
recipes. The [recipe notes](../examples/webbridge/README.md) explain canonical
source binding, per-page failure isolation, and why recurrence remains owned by
an external scheduler today.

Hosted adapters implement the runtime-checkable
`WebBridgeCredentialAuthorityProvider` contract. Its
`webbridge_credential_authority()` method returns only the provider origin and
owned `SecretRef` values; it must not resolve credentials or perform I/O.
`bridge.register_agent(...)` verifies that the selected concrete application
environment exposes a `CredentialProxy` whose side-effect-free
`supports_webbridge_credential_authority(...)` declaration accepts that exact
origin/reference authority. The built-in passthrough and allowlist proxies
implement this declaration; custom proxies fail closed until they do. For opaque hosted
adapter code that must resume after process restart, pass an application-owned
`ExecutionProfileBehaviorIdentity` to `WebBridge.hosted(...)`; that identity is
frozen into every hosted tool profile. The selected `EnvironmentSpec` also
needs its own stable execution-profile identity for the complete app profile to
reconstruct after restart. Hosted tools repeat the compatibility
check against the active invocation proxy before adapter dispatch, so selecting
a different environment on `RunRequest` cannot bypass registration.

## Classified access barriers and explicit routing

Trusted HTTP/provider metadata and the browser's main-document response may
classify only these stable outcomes: `authentication_required`,
`consent_required`, `rate_limited`, `bot_challenge`, `destination_denied`,
`content_unavailable`, and `transient_transport_failure`. The evidence contains
only its schema, outcome, trusted source/signal, a SHA-256 destination-origin
fingerprint, an optional status code, and a bounded `Retry-After` delay. Cayu
does not classify from page text, denial-page HTML, challenge contents, full
protected URLs, credentials, or browser-profile state. A successful page that
claims to be a challenge in its body remains ordinary untrusted content.
Sandboxed browser routes intercept a classified main-document response before
its body can execute; a broker egress denial remains authoritative over browser
response classification.

Applications may explicitly assemble a finite ordered policy over already
validated bridges:

```python
from cayu import AgentSpec
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.tools import WebAccessOutcome, WebAccessRouteAction, WebAccessRoutePolicy, WebAccessRouteRule, WebBridge, WebBridgeRoute

hosted_provider_bridge = WebBridge.hosted(
    adapter=hosted_adapter,
    execution_profile_identity=ExecutionProfileBehaviorIdentity(
        name="research-provider",
        behavior_version="1",
        implementation_version="2026-08-20",
    ),
)
routed = WebBridge.routed(
    routes=(
        WebBridgeRoute("browser", sandboxed_browser_bridge),
        WebBridgeRoute("hosted", hosted_provider_bridge),
    ),
    policy=WebAccessRoutePolicy(
        entry_route_id="browser",
        rules=(
            WebAccessRouteRule(
                "browser",
                WebAccessOutcome.BOT_CHALLENGE,
                WebAccessRouteAction.fallback_to("hosted"),
            ),
            WebAccessRouteRule(
                "browser",
                WebAccessOutcome.AUTHENTICATION_REQUIRED,
                WebAccessRouteAction.operator_action(
                    "Configure approved credentials or stop."
                ),
            ),
        ),
    ),
)
routed.register_agent(
    app,
    AgentSpec(name="researcher", model="your-model"),
)
```

There is no implicit fallback and no route can expand another route's runner,
destination, credential, or artifact authority. A fallback invokes the named
bridge normally; if its own capability or policy check fails, routing stops.
Routed registration validates every contained bridge against the same selected
application environment before registering the aggregate, so all route
credential, runner, environment, and artifact authorities must coexist. The
aggregate execution requirements retain guarantees shared by every route;
route-specific runtime checks remain authoritative.
Routed hosted adapters require an application-versioned
`execution_profile_identity`; its complete credential-reference authority and
adapter identity are fingerprinted without publishing those references.
`wait` returns a bounded `next_eligible_at` disposition rather than sleeping or
starting a hidden retry, so the caller's cumulative run/task budget remains
authoritative. An authoritative delay beyond Cayu's 24-hour bounded horizon
fails closed to operator action rather than publishing an earlier retry time.
`operator_action` and `stop` likewise return terminal evidence.

Each terminal result retains the original classified denial, route history,
selected route identity and profile fingerprint, effective source URL, and
terminal disposition. Successful replacement evidence retains its validated
page URL; a denied replacement retains only the destination-bound HTTPS origin,
never a protected path or query. Repeated destination/outcome/route denials
advance a bounded durable circuit record through the tool invocation's session
store authority. An open circuit skips only that exact route and destination
until its recorded time; process restart does not reset it. Store ambiguity or
malformed circuit authority fails closed as `durable_authority_unavailable`.
Routed fetch calls are serialized within the active session/run fence so a
commit-acknowledgement readback cannot race a second circuit mutation.

This mechanism is not an anti-bot bypass, CAPTCHA solver, credential discovery
path, or instruction to evade a site's controls. In particular, an Anubis-style
HTTP 401 without an authentication challenge is content-free
`bot_challenge` evidence; Cayu follows only the application policy (for example,
one named hosted fallback or stop) and never loops on the challenged browser
route. Benchmark reports must pin the policy fingerprint and preserve original
plus replacement-route evidence instead of describing fallback output as if it
came from the blocked source. Use pinned or controlled evidence instead of the
live web whenever access controls, availability, or a configured replacement
route could change the benchmark source or make repeated runs incomparable.

## Trusted local fetch

`WebFetchTool` is Cayu's low-friction way for an agent running locally to read a
public HTTPS page. It uses direct HTTP from the Cayu application process. It
does not require a browser executable, Playwright, or a hosted search provider.

```python
from cayu import AgentSpec
from cayu.tools import WebFetchTool

app.register_agent(
    AgentSpec(name="researcher", model="your-model"),
    tools=[WebFetchTool()],
)
```

The model sees one closed `web_fetch` argument:

```json
{"url": "https://example.com/reference"}
```

Provider selection, credentials, headers, HTTP methods, ports, timeouts, and
security-policy choices are application configuration, not model arguments.
The result includes the requested and final canonical URLs, page title when
available, `text` representation, extracted content, redirect evidence, a
truncation flag, and `truncation_reasons` identifying bounded title or content.
The final URL, page title, and extracted text are wrapped together as untrusted
reference data in the model-facing result; embedded closing markers are
neutralized.

### Show where links go

The text of a page doesn't say where its links go. `WebFetchTool(links=True)`
adds that for HTML pages, so the model can follow a link with another call. It is
off by default; the argument the model passes stays the same.

```python
app.register_agent(
    AgentSpec(name="researcher", model="your-model"),
    tools=[WebFetchTool(links=True)],
)
```

Each link is numbered where it stands in the text, and the numbers' addresses are
listed last, inside the same untrusted framing, because the page chose them:

```text
Fetched web content:
Representation: text
Truncated: false
Links: 2 listed at the end, 1 that this tool can't fetch

<untrusted_web_content>
URL: https://example.com/docs/page

Title: Example

Read the guide [link 1] or learn more [link 2]. Write to us.

Links:
[link 1] https://example.com/guide
[link 2] https://example.com/more
</untrusted_web_content>
```

- Addresses are complete and in the form `web_fetch` takes. They are resolved
  against the page's `<base>` or its address after redirects, and lose their
  `#fragment`. An address keeps one number wherever it appears again, and links to
  the page itself aren't numbered.
- A link without text is shown by its image's `alt`, its `aria-label` or its
  `title`.
- Links that `web_fetch` would refuse for their form (`http:`, `mailto:`, a port,
  credentials, an IP address) aren't listed. The header and
  `structured["links_left_out"]["not_fetchable"]` count them.
- Text, numbers and list share `max_content_bytes`, so a long page shows less text
  than without the option. The text ends before the first piece that doesn't fit, so
  every number shown has its whole address. The header and
  `structured["links_left_out"]["too_large"]` count the addresses this left out, and
  `truncation_reasons` has `links`. An address that is larger than the limit by itself
  is left out and counted, and the text goes on.
- The text is also cut shorter when the whole result would exceed
  `max_terminal_payload_bytes`. A page whose addresses and title alone exceed it is
  refused as `oversized_response`.
- `structured["links"]` has each link's `number`, `text` and `url`, and
  `structured["content"]` stays the text without numbers.

`WebBridge.trusted_local(fetch_options={"links": True})` takes the option too. An
adapter returns its own result, so `links` is refused together with `adapter`, and
by the hosted and sandboxed browser profiles.

A listed address is only the page's suggestion. The next call makes every check
described below, but these checks don't decide which public site is read or what an
address's path and query carry: a page can offer an address that sends something from
the conversation to its owner. There is no list of allowed sites in the tool. Where
that matters, decide on the call's `url` in a tool policy, or protect tools with
`TaintAwareToolPolicy` as shown under [taint policy](#taint-policy).

## Network boundary

The default trusted-process adapter accepts only credentialless HTTPS on port
443. It rejects URL user information and IP-literal destinations. Before every
initial or redirected request, it resolves the hostname, requires every DNS
answer to be a global address, and connects to one admitted address while
preserving the original hostname for the HTTP `Host` header and TLS certificate
validation. Redirects are followed manually and pass through the same
validation again.

The transport requests identity content encoding and rejects compressed,
missing-media-type, or unsupported-media-type successful responses before
reading their bodies. Redirect and non-success bodies are left unread and are
classified from status and headers. Response bytes, extracted text, title text,
redirect count, accepted content types, and total elapsed time are bounded. The
stable operational error codes are `invalid_url`, `destination_denied`,
`dns_failure`, `redirect_denied`, `timeout`, `unsupported_content`, and
`oversized_response`.
Error results do not include response bodies or exception text. Other
connection failures use `fetch_failed`; a completed non-success response uses
`http_status` with its numeric status code and still omits the body.

The request's `Accept` header prefers a page, then plain text, then JSON, and
takes any other type last, so a source that serves only JSON and honors `Accept`
strictly can be read. A successful response of a type the tool does not decode is
still `unsupported_content`.

These controls prevent the tool's URL input from becoming an unrestricted
private-network fetch. They do **not** make the tool a process or network
isolation boundary. `WebFetchTool.run()` executes as trusted Python code in the
Cayu application process and the application process owns its outbound network
access. Select the runner-backed browser adapter described below when
JavaScript page execution or a sandbox network boundary is required; do not
describe the default adapter as running inside a configured sandbox merely
because the agent also has a sandbox-backed environment.

The tool has no authenticated-browsing surface. Do not place credentials in a
URL. Authenticated APIs should use explicit Cayu credential and egress
boundaries instead.

## An application's own requests

`WebFetchTool` returns text to a model. Application code that audits a site and
needs every hop's status, headers, redirect target, body hash and failure reason
can call `fetch_hops` from `cayu.egress`, which runs over `PublicHttpTransport`
by default:

```python
from contextlib import aclosing

from cayu.egress import FetchedHop, fetch_hops


async def audit(
    url: str,
    *,
    max_hops: int,
    keep_bytes: int = 65_536,
    max_body_bytes: int | None = None,
) -> list[FetchedHop]:
    hops: list[FetchedHop] = []
    async with aclosing(
        fetch_hops(
            url,
            keep_bytes=keep_bytes,
            max_body_bytes=max_body_bytes,
        )
    ) as stream:
        async for hop in stream:
            hops.append(hop)
            if len(hops) >= max_hops:
                break
    return hops
```

Each `FetchedHop` is yielded as soon as that hop finishes and before the next
connection is opened, with `body_bytes`, `body_sha256` (when the body was read
to its end) and the first `keep_bytes` bytes measured as sent, before
decompression. A chain that ends badly ends with a hop carrying `error`
(`destination_denied`, `connect_failed`, `timeout`, `connection_lost` or
`invalid_redirect`) instead of raising. There is no built-in redirect limit, so
a redirect loop continues until the caller stops; leaving `max_body_bytes=None`
reads each hop's whole body from an untrusted site, which means unbounded time
and traffic (though not memory, since only `keep_bytes` are kept). Application
code that needs other HTTP methods or its own HTTPX client can pass
`PublicHttpTransport` directly to `httpx.AsyncClient(transport=PublicHttpTransport())`.

Every status, header, content type and body reaches the caller. Opening a
connection resolves the host once, refuses it (`EgressDestinationDeniedError`)
unless every answer is a public address, and connects to the addresses it
checked, so a name that answers differently a moment later changes nothing. Each
redirect opens its connection the same way, whether the client follows it
(`follow_redirects=True`) or the code above does. Loopback, private, link-local,
shared, multicast and reserved addresses are refused, cloud metadata addresses
among them, in their IPv4, IPv6, IPv4-mapped and translated forms. A name that
doesn't resolve is `httpx.ConnectError`.

There is no separate function that only checks a URL: its answer could be out of
date by the time something else connects.

The transport decides addresses only. Schemes, ports, size, time and the number of
redirects are the application's choice, and a client that follows redirects itself
reads each hop's whole body, so bound it as above when the source isn't trusted. It
uses no proxy, because a proxy would resolve the name again, so don't give the
client `proxy=` or `mounts=`. Like `WebFetchTool`, it doesn't isolate the process:
other code in it can still connect anywhere, and a public address that routes back
to your own deployment is still a public address.

## Runner-backed browser adapter

`WebFetchTool(adapter=BrowserWebFetchAdapter())` preserves the same tool name,
closed model input, output envelope, taint behavior, and limits while dispatching
a versioned Playwright/Chromium worker through the current session runner. It
never falls back to direct host HTTP. The selected environment must provide the
compatible browser image plus current admission evidence for brokered,
deny-by-default egress and deterministic command cancellation and cleanup.

Prefer `WebBridge.sandboxed_browser(environment=..., browser_image=...)` for
application setup. It validates those runner claims and artifact storage before
agent registration, binds their identities plus the exact environment/factory
egress authority into the constructed tools, and
requires the pinned `cayu-browser-fetch:19-playwright-1.62.0` image declaration.
Docker proves it by the exact image; Lambda MicroVM proves it by hashing the
installed worker in each MicroVM (see
[Lambda MicroVM browser image and admission](browser-session.md#lambda-microvm-browser-image-and-admission)).
The versioned worker handshake still verifies protocol, worker, and Playwright
versions on every dispatch. Browser inspection needs no mutable workspace; the
profile records `workspace_requirement="none"` instead of silently depending
on an ambient host directory.

For stateful interaction, select the same image through
`WebBridge.sandboxed_browser(..., interactive=True)`. That profile exposes one
closed `browser_session` tool rather than the one-shot fetch/screenshot pair.
It preserves a bounded live page across model turns, uses revision-bound opaque
refs, and publishes screenshots/downloads through ArtifactStore. It never
falls back to host browsing. See [Stateful browser sessions](browser-session.md).

The browser worker returns compact readable `text` for ordinary pages. It
deterministically selects `accessibility` when links, tables, forms, navigation
landmarks, or interactive labels would otherwise lose page relationships,
including controls in open shadow roots. Trusted metadata before the untrusted
page envelope tells the model which representation was selected and whether it
was truncated; the structured result retains the same fields for application
consumers. Both forms share the configured content-byte limit; accessibility
inspection also has hard accessibility-depth and aggregate composed-DOM-node
ceilings. Applications can lower the node ceiling with
`BrowserWebFetchAdapter(max_dom_nodes=...)`; the model-facing input remains only
`url`. After the render-settle period, the worker freezes page-authored
JavaScript and inspects the stable document from a browser-owned isolated
world. Page-defined getters or prototype overrides therefore cannot mutate the
document between node accounting and accessibility capture. Up to 32 admitted
main/child frame documents are inspected in stable tree order. Their text or
accessibility sections carry explicit frame URLs, share page-wide node and
content budgets, and retain the existing depth, request, response-byte, and
elapsed-time ceilings; frame attachment, detachment, navigation, unsupported
media, or excess frame count fails closed. Hidden, inert, and `aria-hidden`
frame subtrees still consume those safety limits but cannot select the
representation or contribute model-facing content.

Browser destinations are still application configuration. Register every
document and subresource host as an `ApprovedEgressDestination` under a
`BrowserEgressPolicy`; redirects, frames, scripts, stylesheets, images, and
fonts receive no transitive authority from the page. See
[`virtual-egress.md`](virtual-egress.md#javascript-rendered-web_fetch-in-an-admitted-runner)
and the [versioned image example](../examples/browser_fetch/README.md) for the
complete environment and image configuration.

## Sandboxed screenshot artifacts

`ScreenshotPageTool` uses the same versioned browser worker, admitted runner,
virtual-egress policy, redirect checks, request/response ceilings, ephemeral
context, and bounded cleanup path. It has no trusted-process fallback. The
model-facing `screenshot_page` schema is closed:

```json
{"url": "https://example.com/reference", "full_page": false}
```

`full_page` is the only model-selected presentation option. PNG format,
viewport, maximum page width and height, maximum pixels, screenshot bytes,
redirects, requests, response bytes, and elapsed time remain application-owned
constructor limits. The worker checks layout bounds before a full-page capture;
the host then validates the bounded base64 transport as a complete PNG,
including dimensions, chunk order, and checksums.

The tool requires both an admitted browser runner and an `ArtifactStore` on the
active environment. It stores the PNG as a session-scoped artifact and returns
one provider-neutral `image` file attachment. Its text and structured results
contain only canonical page evidence, capture dimensions, and the artifact
reference—never PNG bytes or base64. Provider translation resolves the artifact
only at the subsequent model-request boundary. Missing artifact storage,
unsupported capture, oversized layout, oversized PNG, timeout, browser crash,
and artifact publication failure remain distinct bounded errors without worker
stderr or exception text.

```python
from cayu.tools import BrowserWebFetchAdapter, ScreenshotPageTool, WebFetchTool

tools = [
    WebFetchTool(adapter=BrowserWebFetchAdapter()),
    ScreenshotPageTool(),
]
```

Artifact creation is a durable mutation, so `screenshot_page` declares
`ToolEffect.EXTERNAL`. Runtime tool calls receive a stable idempotency identity;
the built-in hashes it into an opaque deterministic artifact ID and reconciles
an acknowledgement-lost write against exact bytes and metadata. Direct calls
without that runtime identity remain conservatively external. Add
`screenshot_page` to the same web taint-source policy as `web_fetch` when later
tools can publish or act on page-derived evidence.

## Taint policy

Fetched text is untrusted input. Mark `web_fetch` as a taint source when later
tools can publish data or perform sensitive actions:

```python
from cayu.tools import TaintAwareToolPolicy, ToolPolicyDecision

web_policy = TaintAwareToolPolicy(
    taint_sources={"web_fetch": ["web"]},
    protected_tools={"send_email": ["web"], "execute_sql": ["web"]},
    decision=ToolPolicyDecision.REQUIRE_APPROVAL,
)

app.register_agent(
    AgentSpec(name="researcher", model="your-model"),
    tools=[WebFetchTool(), send_email, execute_sql],
    tool_policy=web_policy,
)
```

`WebFetchTool` declares `untrusted_content_source = True`, so `cayu check` reports
`UNTRUSTED_SOURCE_UNTAINTED` while an external-effect tool of the agent can run
without approval and no taint policy protects it from fetched text.

When a page has been fetched and the model then calls `send_email`, the approval
shows the person deciding it the tool's effect (`external`), the matched label (`web`)
and the `web_fetch` call that added it, by its event id and tool name, never the page's
content: in the inbox API (`approval` on the item), `cayu inbox list` and `show`, and the
Developer dashboard ([What an approval is for](inbox.md#what-an-approval-is-for)).

Taint is origin-based runtime policy, not a prompt-injection detector. The tool
still participates in Cayu's normal policy, approval, hook, event, transcript,
budget, cancellation, and recovery paths, and declares `ToolEffect.NONE`.

Applications can lower the trusted defaults with `max_response_bytes`,
`max_content_bytes`, `timeout_seconds`, and `max_redirects`. Constructor limits
have finite hard ceilings; none of these controls are exposed to the model.

## OpenAI-hosted Responses search

OpenAI's Responses API can execute `web_search` inside a model turn. Enable it
as typed registration authority, separately from Cayu-executed tools:

```python
from cayu import AgentSpec
from cayu.providers import OpenAIWebSearch

app.register_agent(
    AgentSpec(name="researcher", model="gpt-5.6-luna"),
    hosted_tools=[
        OpenAIWebSearch(
            search_context_size="medium",
            external_web_access=True,
            allowed_domains=("python.org",),
            return_token_budget="default",
            include_sources=True,
        )
    ],
)
```

This is provider-owned execution. OpenAI owns the network request, results,
retry behavior, quota, and billing; Cayu's local tool policy, approvals, runner,
DNS policy, and egress proxy do not mediate it. User or model prose cannot
enable search or widen its registration-time filters. Search results, source
records, and citations are retained as untrusted external evidence.

Cayu sends the native `{"type":"web_search"}` tool through `OpenAIProvider`
and the experimental `OpenAISubscriptionProvider`. It preserves bounded
lifecycle events, complete returned source metadata, inline URL citations,
completed OpenAI replay state, exact provider token usage, and a distinct count
for every terminal search call. A stream lost after search starts records an
unknown outcome; a provider retry may search and bill again. This is not an
exactly-once boundary.

Lifecycle and citation events include a runtime-owned provider-operation ID in
addition to model-step, attempt, provider, model, and hosted-call identity.
Citation offsets are normalized over the final assembled assistant text even
when OpenAI returns multiple `output_text` parts. Terminal lifecycle events are
the aggregate usage source; the response-completion copy exists only to attach
the same calls to per-attempt pricing, so the two durable views do not double
count successful searches.

`external_web_access=False` is sent exactly and means cache-only provider
access. Domain filters use bare domain names. `include_sources=True` retains the
complete source list independently of the subset cited inline. `max_uses` caps the
searches of one response, sent as OpenAI's `max_tool_calls`; leave it out and the
model decides. The subscription provider refuses it. A cost budget needs it, as
[Hosted search under a cost budget](#hosted-search-under-a-cost-budget) says.
Non-strict accounting reports completed calls
at the configured price-book rate, or explicitly unpriced/unknown evidence.
Preflight admits a model only when the provider's model catalog records
`hosted_web_search=True` for it under the `openai` provider key (bundled:
`gpt-5.6-luna`, `gpt-5.6-sol`/`gpt-5.6`, `gpt-5.6-terra`), plus OpenAI's
`chat-latest` pointer when the catalog has no record for it. A catalog record without
established support fails fast; a model the catalog does not know is sent to the
backend, and a backend rejection of the hosted tool raises `HostedToolCapabilityError`;
see [hosted web search in the model catalog](model-catalog.md#hosted-web-search).
Pass `model_catalog=` to the provider to supply a complete application-owned
catalog instead. `return_token_budget="unlimited"` remains restricted to GPT-5
and later families.

See [`examples/openai_hosted_web_search.py`](../examples/openai_hosted_web_search.py)
for a live API-key example that prints durable citations, complete sources, and
session usage. The subscription backend remains an experimental local-development
path, not a documented OpenAI Platform API or API-credit substitute.

## Anthropic-hosted search

`AnthropicProvider` runs Anthropic's own web search the same way, with its own type:

```python
from cayu.providers import AnthropicWebSearch, AnthropicWebSearchLocation

app.register_agent(
    AgentSpec(name="researcher", model="claude-opus-5-5"),
    hosted_tools=[
        AnthropicWebSearch(
            max_uses=5,
            allowed_domains=("python.org",),
            user_location=AnthropicWebSearchLocation(country="US"),
        )
    ],
)
```

It sends the basic `web_search_20250305` tool, without Anthropic's code-execution
filtering. `max_uses` caps the searches of one turn; leave it out and the model
decides. Set allowed or blocked domains, not both. The agent can't also have a tool
named `web_search`. Other Claude hosts (`VertexProvider`, `BedrockProvider`) refuse it.

Anthropic bills a search that succeeds and not one that fails, so a failed search is
listed as a failed call and adds nothing to usage or cost.

Anthropic needs its search results and citations sent back unchanged, so Cayu keeps
them with the assistant message and replays them while the agent has the tool. After
a text redaction, a switch to another provider or a run without the tool, the request
carries only the message's text. When Anthropic pauses a long turn, the run takes
another model step and goes on from there, within the run's step limit. A search asked
for beside one of the agent's own tools runs once that tool's result is sent, and is
in progress until then. If other input arrives in between, that search is dropped and
the model can ask again.

## Hosted search under a cost budget

A limit without `allow_unpriced=True` admits a hosted search only when `max_uses` is
set, since nothing else says what a model call can spend on searches. Without it the
run is refused before its first request.

- The limit's price book needs a search price for the model
  (`web_search_per_thousand`). Without one the step fails before the request.
- A limit with a `reservation` holds `max_uses` searches for each model step, beside
  its tokens. A larger `max_web_search_calls` on the reservation wins. What the step
  didn't use is given back when it settles.
- Search results count as input tokens, so size the reservation's `max_input_tokens`
  for them.
- A cap that a fork controller sets still refuses every hosted tool.

`allow_unpriced=True` admits a search without a cap, and also a model without a price.

## Provider-neutral Cayu-executed search and fetch

`WebSearchTool` adds the provider-neutral `web_search` contract. Its closed
model input contains a required `query` and optional `num_results`; the
application fixes the default and maximum result counts, per-snippet bytes,
aggregate snippet bytes, and deadline. Results retain provider order as
one-based `rank`, canonical HTTPS source URLs, bounded titles and snippets, and
optional normalized publication dates or timestamps. A nullable provider title
falls back to the bounded canonical URL rather than invalidating the complete
result set. Provider scores remain under namespaced provider metadata and never
replace the portable rank.

Application-owned restrictions can be fixed with `WebSearchRestrictions`.
They are carried only to the adapter and never added to the model schema. An
adapter must enforce every configured restriction or return
`unsupported_semantics`; it cannot silently broaden a domain-, date-, country-,
locale-, or content-type-restricted search.

The opt-in `ExaWebAdapter` implements both `WebSearchAdapter` and
`WebFetchAdapter` without an Exa SDK dependency. Selecting it changes
application wiring, not the model-facing `web_search` or `web_fetch` names and
arguments:

```python
from cayu import AgentSpec
from cayu.proxies import AllowlistProxy
from cayu.environments import Environment, EnvironmentSpec
from cayu.tools import ExaWebAdapter, WebFetchTool, WebSearchTool
from cayu.vaults import LocalEnvVault, SecretRef

vault = LocalEnvVault({"exa_api_key": "EXA_API_KEY"})
proxy = AllowlistProxy(vault, allowed_destinations=["api.exa.ai"])
exa = ExaWebAdapter(
    api_key_ref=SecretRef(name="exa_api_key"),
    search_type="auto",
    search_max_age_hours=24,
    fetch_max_age_hours=24,
)

app.register_environment(
    Environment(EnvironmentSpec(name="research"), vault=vault, proxy=proxy),
    default=True,
)
app.register_agent(
    AgentSpec(name="researcher", model="your-model"),
    tools=[
        WebSearchTool(
            adapter=exa,
            default_results=5,
            max_results=10,
            max_snippet_bytes=2_048,
            max_total_snippet_bytes=8_192,
        ),
        WebFetchTool(adapter=exa),
    ],
)
```

`LocalEnvVault` resolves the reference above from `EXA_API_KEY`; applications
may use any `Vault` instead. The raw key
is authorized and resolved through the active invocation credential proxy. It
does not enter tool schemas, arguments, runner state, or result metadata. The
adapter also rejects a request before dispatch if any non-header payload value
collides with a currently protected secret.

Exa mode, provider origin, authentication header, content-cache age, moderation,
provider-response ceiling, and the two tool budgets are constructor settings.
The adapter sends at most one provider request per tool call and performs no
hidden retry. Rate limits retain a bounded `Retry-After` hint; successful calls
retain bounded request IDs, warnings, and typed estimated-cost metadata under
`provider_metadata.exa`. These provider values and all result content remain
untrusted evidence.

Hosted `web_fetch` preserves the established fetch result fields. Exa does not
publish a redirect chain, so a response that changes the canonical URL fails
with `unsupported_semantics` rather than inventing redirect evidence. Provider
and per-URL failures have stable error codes and never include raw response
bodies. Oversized, malformed, denied-credential, timeout, cancellation, and
rate-limit paths remain distinct; cancellation is never converted into a tool
error. Exa currently accepts at most 10,000 requested content characters; when
returned text reaches that request ceiling, `provider_content_limit` makes the
narrower provider boundary explicit in `truncation_reasons`.

### Parallel Search and Extract

`ParallelAIWebAdapter` implements the same two adapter protocols through
Parallel's synchronous Search and Extract APIs, also without an additional SDK
dependency. Replacing Exa requires only application wiring; the agent still
calls the same tools with the same arguments and receives the same portable
result fields:

```python
from datetime import date

from cayu.tools import ParallelAIWebAdapter, WebFetchTool, WebSearchRestrictions, WebSearchTool
from cayu.vaults import SecretRef

parallel = ParallelAIWebAdapter(
    api_key_ref=SecretRef(name="parallel_api_key"),
    search_mode="advanced",
    search_location="us",
    search_objective="Prefer authoritative primary sources.",
    fetch_objective="Extract the main factual content.",
    search_fetch_max_age_seconds=3_600,
    fetch_max_age_seconds=3_600,
)

tools = [
    WebSearchTool(
        adapter=parallel,
        restrictions=WebSearchRestrictions(
            include_domains=("example.com", ".gov"),
            published_on_or_after=date(2025, 1, 1),
        ),
    ),
    WebFetchTool(adapter=parallel),
]
```

Configure the environment's vault to map `parallel_api_key` to
`PARALLEL_API_KEY`, and admit `api.parallel.ai` through its proxy as in the Exa
example. Search mode, objectives, cache freshness, cache fallback, and response
ceilings remain application settings. `search_location` maps to Parallel's
non-binding geo-targeting hint; it is deliberately separate from strict search
restrictions. Parallel domain and publication-date restrictions are mapped to
its source policy. Country, locale, and content-type restrictions fail before
dispatch because Parallel's current Search contract cannot prove them.
Configured objectives are limited to Parallel's 5,000-character provider
boundary, and each search query is limited to the provider's separate
200-character ceiling. A query or fixed-objective/query composition that
exceeds its boundary fails before credential access or dispatch.

Parallel's ordered excerpts become locally byte-bounded snippets or fetch
content. Full-content mode is deliberately disabled: an unexpected
`full_content` response cannot replace the bounded excerpts. Request and session
IDs, typed SKU usage, and warnings are bounded and retained only under
`provider_metadata.parallel`. Extract's per-URL error body is never exposed;
the portable result contains a stable `fetch_failed` code, an optional HTTP
status, and bounded provider metadata. As with Exa, there is one provider
request per tool call, no hidden retry, credential values stay behind the
active proxy, and cancellation remains authoritative.

When search results can flow into sensitive tools, configure `web_search` as a
taint source alongside `web_fetch`; neither tool silently changes an
application's policy.
