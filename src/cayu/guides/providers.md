# Cayu providers

Cayu focuses on OpenAI, Anthropic, OpenRouter, Google, AWS, and Vertex AI
endpoints. Other services that expose OpenAI Chat Completions work through
`ChatCompletionsProvider`.

Provider selection is explicit. `CAYU_PROVIDER` is only a scaffold convenience
for `openai`, `anthropic`, `openrouter`, `cayu-gateway`, and `openai-subscription`; it is not the
complete Cayu provider surface. Credentials authenticate but never select one.

## Primary integrations

| Service | Cayu provider | Setup |
| --- | --- | --- |
| OpenAI Platform | `OpenAIProvider()` | `OPENAI_API_KEY`; use an OpenAI model ID |
| Anthropic API | `AnthropicProvider()` | `ANTHROPIC_API_KEY`; use an Anthropic model ID |
| OpenRouter | `ChatCompletionsProvider(name="openrouter", api_key_env="OPENROUTER_API_KEY", base_url="https://openrouter.ai/api/v1")` | `OPENROUTER_API_KEY`; require an explicit `vendor/model` slug |
| Cayu Gateway | `GatewayProvider(base_url="https://YOUR_GATEWAY/v1")` | `CAYU_GATEWAY_API_KEY`; explicit endpoint and model |
| Google AI Studio | `ChatCompletionsProvider(name="google", api_key_env="GEMINI_API_KEY", base_url="https://generativelanguage.googleapis.com/v1beta/openai")` | Use a Gemini API model ID |
| Amazon Bedrock | `BedrockProvider(region_name=...)` | Install `cayu[aws]`; use AWS credentials and a Bedrock model or inference-profile ID |
| Anthropic on Vertex AI | `VertexProvider(project_id=..., region=...)` | Install `cayu[vertex]`; use Google credentials and a Vertex Claude model ID |
| OpenAI subscription | `OpenAISubscriptionProvider()` | Run `cayu auth openai login`; local development and evaluation only |

Google AI Studio automatically uses Gemini usage accounting. For Gemini through
another OpenAI-compatible Vertex or gateway endpoint, pass
`usage_dialect=UsageDialect.GEMINI` explicitly.

`OpenAIProvider` and `ChatCompletionsProvider` read `base_url` differently.
`OpenAIProvider` takes the API root, such as `https://api.openai.com`, and adds
`/v1/responses` itself. It also accepts a base ending in `/v1`, so you can pass
`OPENAI_BASE_URL` as the OpenAI SDK uses it. `OpenAIProvider` doesn't read
`OPENAI_BASE_URL` from the environment itself; generated projects read it in
`configuration/settings.py` and pass it on, allowing plain `http://` only for
localhost. `ChatCompletionsProvider` takes
the base including its version path, such as `https://host/v1`, and adds only
`/chat/completions`. It doesn't add `/v1` for you, because compatible services
put the version in different places; the one exception is a bare
`https://api.openai.com`, which it treats as `https://api.openai.com/v1`.

### When no provider is set up

A project that can start without a provider (no `CAYU_PROVIDER`, or no API key)
registers a placeholder whose `preflight_model_target` raises
`cayu.providers.ProviderNotConfigured` with what to set. Cayu's run routes, `/api`
and `create_resource_router`'s `/runs`, answer 503 with that message, so an app can
show it as it is instead of a bare 500. A session started under a provider the
server doesn't register can't continue there: `/api/resume`, the inbox and the
resource router's `/resume` answer 409 naming the provider.

To show an application with no provider at all, use `cayu.providers.DemoModelProvider`.
It never calls a model, is priced at zero, and marks each reply it makes up
("Demonstration reply, no model was called."). Give it a script of first turns, reply
texts and `ModelStreamEvent.tool_call(...)` events such as an `ask_user` question or a
call its tool policy sends for approval, and start sessions under it with
`RunRequest(target=ModelTarget(provider_name=DEMO_PROVIDER_NAME, model=DEMO_MODEL))`.
Its identity is its name and Cayu's version, not its script, and `cayu serve --dev`
registers a plain one as `demo`, so the session a script started can be answered and
continued there: the steps after the script get canned replies.

```python
from cayu import Message, RunRequest
from cayu.providers import DEMO_MODEL, DEMO_PROVIDER_NAME, DemoModelProvider, ModelStreamEvent
from cayu.sessions import ModelTarget

app.register_provider(DemoModelProvider([
    ModelStreamEvent.tool_call(
        name="ask_user",
        arguments={"question": "Which week suits the auditors?", "options": ["17 Nov", "24 Nov"]},
    ),
]))
async for _event in app.run(RunRequest(
    agent_name="assistant",
    target=ModelTarget(provider_name=DEMO_PROVIDER_NAME, model=DEMO_MODEL),
    messages=[Message.text("user", "Set up the auditor's visit.")],
)):
    pass
```

## Check that a model answers

`cayu providers check MODEL` tells you whether a model answers through the
project's provider and credentials, and whether Cayu can price it, before an
agent depends on it. `cayu doctor --model MODEL` runs the same check and writes
no bundle.

```bash
cayu providers check gpt-6.1-sol
cayu providers check claude-sonnet-5 --provider anthropic --table
```

The command builds the application as `cayu check` and `cayu serve` do: the
maintained service's app when `[tool.cayu].service_factory` is set, else the
`factory`'s. It sends one request: a fixed short prompt, an output cap of 16 tokens
(the lowest OpenAI Responses accepts), no tools, and a 30-second deadline. The
request is billed like any other. Without `--provider` it goes where an agent
using the model would: the one provider whose `model_patterns` match it, else
the default provider. `route.resolution` says which (`model_pattern`, `default`
or `explicit`).

The JSON result reports `ok`, `latency_ms`, the route, the `answer`'s finish
reason and the token `usage`. The route adds `provider_model` when the provider
reports a different model ID and `billing_provider` when another provider bills
the request. `pricing.priced` says whether the price book prices the route:
`[tool.cayu.serve].price_book` when the project sets one (`source: project`),
else Cayu's bundled book (`source: bundled`). As for a run, the model the
provider reports is the one priced, under the billing identity the completion
settles, such as the service tier that served it. Pricing also carries the check's own
estimated cost, or the reason the route is unpriced, and is reported even when
the request fails.

The prompt, the answer text and credentials never appear in the output. Neither
does the provider's error text, which can echo request content. A failure
instead carries a fixed `error.category` and message, with the HTTP
`status_code` and the provider's `provider_error_type` and `provider_error_code`
when they are plain identifiers:

| Category | Meaning |
| --- | --- |
| `authentication_failed`, `permission_denied` | HTTP 401 or 403: the credentials are wrong, or can't use this model. |
| `not_found` | HTTP 404: the provider doesn't know the model, or the endpoint is wrong. |
| `rate_limited` | HTTP 429: rate limited, or out of quota. |
| `request_rejected`, `server_error` | Another 4xx or a 5xx. `error.rejection` names a parameter the model rejected, when the provider says so. |
| `provider_error` | A failure without an HTTP status, such as a connection error. |
| `timeout` | No answer before the deadline. |
| `stream_failed` | The stream ended without an answer or a typed error. |
| `event_after_completion` | The provider sent another stream event after completing the request, which also fails a run's model attempt. The completion's usage and model are kept. |
| `generation_failed` | The request completed with an error finish reason, such as Bedrock's `malformed_model_output` or `malformed_tool_use`. A token-limit finish still counts as an answer. |
| `preflight_rejected` | The provider refused the model before sending, such as a generated project's placeholder when no API key is set. `error.detail` carries its setup message after the application's secret redaction. |
| `billing_identity_failed` | The provider couldn't resolve the request's billing identity: before sending (no `latency_ms`), or from the completion, which keeps its usage. |
| `unsupported` | The provider doesn't implement `prepare_auxiliary_request`, so it can't cap the request; nothing was sent. |

A stream that fails after the provider completed, for example while closing,
fails the check as it fails a run's model attempt. The result still reports the
completion's usage and model, and prices them.

The command exits 0 when the model answered and 1 when it didn't. An unknown
`--provider`, a model that matches several providers' patterns, or a project
that fails to load exits 2 with a `MODEL_CHECK_NOT_RUN` error before any
request.

### On a Cayu Cloud Agent

```bash
cayu providers check gpt-6.1-sol --application bug-hunter
cayu doctor --model gpt-6.1-sol --application bug-hunter
```

`--application NAME` runs the same check inside the Agent's running release, with
its providers, secrets and price book, and prints the same report. The CLI signs
in to Cayu Cloud as `cayu cloud` does (`cayu cloud login`, `--context` or
`CAYU_CLOUD_API_KEY`) and sends only the model and `--provider` to the Agent's
own `POST /api/diagnostics/model-check`, with its Developer dashboard login; the
Agent's server supplies the prompt, cap and deadline. Pricing comes from the
Agent's `[tool.cayu.serve].price_book` when it sets one.

The Agent needs a release built with a Cayu that serves the check; an older one
exits 2 with `error.category: unsupported`.
Each Agent process runs one check at a time and waits five seconds after one
before the next; a check asked for sooner exits 2 with `error.category: busy`.
Other refusals, such as an unknown `--provider`, rejected credentials or an
Agent that isn't running, also exit 2, with the Agent API's `error.category`.

## Prompt caching

Prompt caching is on by default where the provider needs explicit markers.
`AnthropicProvider()` and `VertexProvider(...)` mark the system prompt, the tool
definitions and the conversation before the newest message with `cache_control`
(three of Anthropic's four markers), so a growing conversation reuses its
history. `BedrockProvider()` places the same three Converse `cachePoint` blocks
for the Claude families Bedrock documents as cacheable (Claude 3.5 Haiku,
3.7 Sonnet, and Sonnet, Opus and Haiku 4 and later); other Bedrock models get
no markers unless you pass `cache_policy=` explicitly, because Converse rejects
cache points for models without prompt caching. Bedrock uses its default TTL;
`CachePolicy(ttl="extended")` is rejected there.

Opt out with `cache_policy=CachePolicy(breakpoints=())`, or per request with
`options={"cache_policy": {"breakpoints": []}}`. A per-request
`options["cache_policy"]` mapping merges field by field onto the provider's
policy. Cache writes cost more than ordinary input (1.25x on Anthropic for the
standard TTL); prefixes below the model's minimum cacheable length are not
cached and are not an error.

OpenAI Responses caches prefixes automatically; Cayu also sends a stable
`prompt_cache_key` per conversation lineage (forks share it), described under
"Prompt-cache affinity" in `docs/runtime-contracts.md`. Chat Completions
endpoints follow their own provider's caching rules; `ChatCompletionsProvider`
sends the same key as `prompt_cache_key` when its `prompt_cache_key` setting is on,
which it is by default only for OpenAI's own API (pass `prompt_cache_key=True` for a
compatible endpoint that documents the field). Measured before/after
numbers are in `docs/late-system-message-caching-results.md`.

## Malformed Bedrock tool calls

When a Bedrock model writes tool input that isn't a JSON object, for example
because the output was cut off, `BedrockProvider` drops that call and still
reports the turn's stop reason and billed usage. On `malformed_tool_use` it
drops every tool call of the turn, so none of them runs and the step is
classified as failed. On `max_tokens` or `model_context_window_exceeded` it
keeps the complete calls before the cut. Bedrock tool calls arrive when the
turn ends rather than as each block finishes. Any other stop reason after
malformed tool input is a protocol error.

## OpenAI subscription

`OpenAISubscriptionProvider` experimentally runs agents against the Codex backend
with the developer's own ChatGPT sign-in: `cayu auth openai login`, or add
`--headless` for the device-code flow. It is for the subscription holder's local
development and evaluation only, not production, customer-facing or multi-user
services, credential sharing, resale, or bypassing plan limits. Use the OpenAI
Platform API in production. Model availability follows the subscription;
generated projects select `gpt-6-luna`, and `CAYU_MODEL` overrides it. Sign-in
credentials stay in the trusted Cayu process and never reach runners or sandboxes.

## Provider retries

A run retries a model call that fails with HTTP 429, 500, 502, 503, 504 or 529,
a timeout, a connection error, a rate limit, or another error the provider marks
retryable. `RetryPolicy` controls how. The default allows 5 attempts. Most
failures get 0.5, 1, 2 and 4 seconds of backoff between them, each plus up to
0.5 seconds of jitter: 7.5 to 9.5 seconds in all. A provider `Retry-After` is
honored up to `max_delay_s` (60 seconds by default). Failures Cayu can't
classify stop after `max_unknown_attempts` (2).

Rate limits and overloads (HTTP 429, 503 and 529, or a rate-limit message) have
a time budget, `max_retry_elapsed_s` (300 seconds by default), counted from the
model step's first attempt. The first retry uses ordinary backoff, so a brief
limit costs at most a second. Each later retry waits its share of the time left,
spread over the attempts left and growing by `backoff_multiplier`, at most
`max_delay_s` and never past the budget's end. With the defaults the four
retries wait about 1, 43, 60 and 60 seconds. The step stops retrying once the
budget is spent, and `max_attempts` still bounds the attempts:
`RetryPolicy(max_attempts=10, max_delay_s=120.0, max_retry_elapsed_s=900.0)`
waits out a limit of about a quarter of an hour. `max_retry_elapsed_s=None`
turns the budget off, and a zero `initial_delay_s` never waits.

A server can say an error is not worth retrying. The OpenAI, Chat Completions and
Anthropic adapters treat an `x-should-retry: false` response header as final, and
the OpenAI and Chat Completions adapters also treat `"retryable": false` in an error
object (an HTTP error body or a stream's error event) as final, even for an HTTP 429:
the step fails after one attempt with `retry_disposition` `explicit_nonretryable`.
A server saying yes does not make an error retryable that Cayu would not retry. When
the error also names the limit that refused the request, its scope, reset time, name
and who can change it are kept as `provider_limit_*` fields (the "Limit refusals"
section of `docs/provider-error-diagnostics.md`).

A provider can also decline a request on policy or safety grounds, as OpenAI does with
an error code such as `cyber_policy`. The OpenAI, Chat Completions and Gateway
adapters mark such a `model.error` with `provider_refusal` `policy` and the provider's
code in `provider_refusal_code`, also on `RunOutcome.failure`, so an application can
tell it from a malformed request, a bad credential or a busy service without knowing
each provider's codes. The step is not retried on that model; with a
`RunRequest.failover` it moves to the next configured target (the "Policy refusals"
section of `docs/provider-error-diagnostics.md`).

The default budget never shortens a policy's own backoff. If you don't set
`max_retry_elapsed_s` and the policy's delays (each plus `jitter_s`, at most
`max_delay_s`) can add up to more than 300 seconds across its attempts, the
budget is off and those delays apply as written. Set `max_retry_elapsed_s` to
keep a budget with such a policy.

Widen it for every run of an application, or for one run, before writing your
own loop that retries whole sessions:

```python
from cayu import CayuApp, CayuConfig, RunRequest
from cayu.configuration import RunDefaults
from cayu.providers import RetryPolicy

# Backoff of 5, 10, 20, 40, 80 and 160 s, then 240 s three times: about 17 minutes.
# That is longer than the default 300-second budget, so the budget is off for it.
patient = RetryPolicy(max_attempts=10, initial_delay_s=5.0, max_delay_s=240.0)
app = CayuApp(config=CayuConfig(run=RunDefaults(retry_policy=patient)))
request = RunRequest(agent_name="researcher", messages=[...], retry_policy=patient)
```

Generated projects build their `CayuConfig` in `configuration/runtime.py`; keep
the policy in `policies/retries.py`. Retry waits count against the run's
`execution_deadline` and a worker's `execution_timeout_s`. Each retry records a
`model.retry` event with its `attempt`, `delay_seconds` and `status_code`, and
the final `model.error` has `retry_disposition: configured_attempt_exhaustion`
when the attempts ran out: `cayu session events SESSION_ID --type
model.retry,model.error --include-payload`. With fallback targets, these local
retries run before Cayu moves to the next candidate.

## Explicit fallback targets

Use `RunRequest.failover=ModelFailoverPolicy(...)` with explicit provider/model pairs
in `fallbacks`. Register all candidates; `max_total_attempts` bounds each model step.
Local retries run first. Only typed retryable service rejection before accepted
output/effects permits fallback; cancellation, deadlines and ambiguity do not.
All candidates must support required tools, files, output and thinking features.
Resume retains selection; changing the chain requires profile adoption. Budgets,
deadlines and root authority do not reset; actual target pricing/usage still applies.
Tool auxiliary inference stays separate; custom stores must attest atomic selection.
See `examples/provider_failover.py` for events and a network-free native-store example.

## Thinking effort compatibility

Use `ThinkingConfig` for typed reasoning settings. Supported values, model/transport
restrictions, precedence, and backend acceptance boundaries are in
`cayu guide thinking` ([compatibility matrix](thinking.md)). `xlow` is not a verified
native value; Runtime does not equate it with `minimal` or `low`.

## Recoverable OpenAI background responses

Long OpenAI Responses calls can opt into provider-owned background execution:

```python
from cayu import AgentSpec, CayuApp
from cayu.providers import OpenAIProvider

app = CayuApp()
app.register_provider(OpenAIProvider(background=True), default=True)
app.register_agent(AgentSpec(name="assistant", model="gpt-5.6"))
```

This is a provider-registration choice, not a per-request OpenAI option.
Cayu sends `background: true`, `stream: true`, and `store: true`, records the
OpenAI response ID before accepting later output, and can retrieve or resume
that same response after worker loss. `ModelRequest.options["openai"]` cannot
override these fields. The default `OpenAIProvider()` remains synchronous.

Enable this only after reviewing the deployment tradeoffs:

- OpenAI background responses have higher time to first token than synchronous
  responses.
- A non-ZDR project stores the response at OpenAI so it can be retrieved and
  resumed. OpenAI documents a 30-day Responses application-state retention
  period and says data for `store=true` responses is retained for at least 30
  days. OpenAI forces `store=false` under Zero Data Retention, but background
  mode still stores response data on disk for roughly ten minutes for polling.
  Confirm that behavior satisfies the application's retention policy before
  enabling it.
- Cayu currently enables this mode only for the global `api.openai.com` base
  URL and rejects region-specific OpenAI domains. OpenAI separately documents
  that `background=true` is unavailable on its EU regional route. Validate the
  account, model, project policy, processing location, and storage location for
  the intended production deployment.
- OpenAI does not document exact recovery of a lost create acknowledgement from
  Cayu's idempotency key. If the response ID was never made durable, Cayu reports
  `ambiguous_submission` and does not submit the request again automatically.

This capability reconnects one provider operation. It is distinct from
server-side conversation chaining (`previous_response_id`) and from Cayu's
durable transcript. `OpenAISubscriptionProvider`, `ChatCompletionsProvider`,
Anthropic, Bedrock, Vertex, and custom adapters do not gain this capability.
See OpenAI's [data controls](https://developers.openai.com/api/docs/guides/your-data)
and [background mode](https://developers.openai.com/api/docs/guides/background)
guides for the current provider policy.

## OpenAI Responses over a WebSocket

By default every Responses call sends the whole conversation over HTTP. With
`WebSocketOpenAITransport` (`pip install 'cayu[openai-websocket]'`), streaming
calls go over one persistent WebSocket per conversation lineage instead, and a
follow-up call sends only the input that is new since the previous response,
chained with `previous_response_id`:

```python
from cayu.providers import OpenAIProvider, WebSocketOpenAITransport

provider = OpenAIProvider(transport=WebSocketOpenAITransport())
```

The endpoint must serve the Responses WebSocket protocol on `/v1/responses`
(`wss://`, or `ws://` with `allow_http=True` on both the provider and the
transport). Calls that do not stream, such as token counts and embeddings, go
over HTTP. The handshake does not follow redirects, as the HTTP transport does
not; a 3xx answer fails the call.

A connection keeps its latest response in memory, under `store=false` too, so
the default `reasoning_state="inline"` needs no stored responses. A call is sent
as new items plus `previous_response_id` only when it goes out on the connection
that produced the previous response, that response completed, every field except
`input` is unchanged (model, instructions, tools, options, `store`,
`prompt_cache_key`), and its input starts with exactly the previous call's input
followed by that response's output. The server then sees the same input as the
full request, so the model sees the same conversation and the prompt cache keeps
the same prefix. Anything else is sent in full, as over HTTP: the first call on a
connection, a reconnect, a changed setting, history compacted, redacted or edited
since the previous response, and a previous response that did not complete. When
the server no longer holds the previous response (`previous_response_not_found`),
Cayu sends the call again in full on the same connection before any output
reaches the session. Cayu's transcript and request records always hold the full
conversation; only the wire request is smaller.

Idle connections stay pooled for `idle_timeout_s` (300 s) and are keyed by
endpoint, credentials and `prompt_cache_key`, so concurrent calls of one lineage
use separate connections. `incremental_input=False` keeps the connections but
always sends the full input. Stream deadlines, error classification, retries and
stale-chain recovery for `reasoning_state="server"` work as over HTTP. Background
mode is HTTP only.

## OpenRouter

`cayu new APP --provider openrouter` generates the first-class preset. Set
`OPENROUTER_API_KEY` and an explicit `CAYU_MODEL=vendor/model`; Cayu deliberately
has no mutable router, free, or paid default. `CAYU_PROVIDER=openrouter` selects
the same preset in a neutral scaffold. Optional `OPENROUTER_HTTP_REFERER` and
`OPENROUTER_APP_TITLE` add attribution, while
`OPENROUTER_ROUTER_METADATA=enabled` retains only bounded routing evidence.
The upstream provider is reported by name (`upstream_provider`) when it is a
short plain name without a registered secret; other values become a digest. A
short secret that was never registered can still pass as a name; see
`docs/provider-error-diagnostics.md`.

Put routing controls in `AgentSpec.provider_options["openrouter"]`. Streamed
`reasoning_details` are concatenated in order and privately replayed unchanged,
value-for-value, across tool continuations; malformed state fails before tools execute.
Raw OpenRouter `usage.cost` evidence stays separate from Cayu PriceBook estimates.
Native structured-output support remains model/upstream dependent.

## Cayu Gateway

`cayu new APP --provider cayu-gateway` selects the Gateway adapter. Configure
`CAYU_GATEWAY_API_KEY`, `CAYU_GATEWAY_BASE_URL` (HTTPS, including `/v1`), and
`CAYU_MODEL`. A neutral scaffold can select it with `CAYU_PROVIDER=cayu-gateway`.
The SDK takes the endpoint explicitly:

```python
from cayu import AgentSpec, CayuApp
from cayu.providers import GatewayProvider

provider = GatewayProvider(base_url="https://YOUR_GATEWAY/v1")
app = CayuApp()
app.register_provider(provider, default=True)
app.register_agent(AgentSpec(
    name="assistant",
    model="YOUR_MODEL",
    provider_options={"cayu_gateway": {"max_completion_tokens": 32_000}},
))
```

The provider uses ordinary Chat Completions streaming, tools, reasoning, and
native JSON schema output when supported by the selected Gateway model. Options
belong under `provider_options["cayu_gateway"]`. `max_completion_tokens` caps one
answer, reasoning tokens included, so set it only when you want a lower ceiling
than the model's: an answer that reaches it is cut off. Leave it out and the
Gateway applies the route's own output bound. `await provider.get_models()`
reads the models visible to the key; it does not change an agent's model or limits.

`AdaptiveCompactionContextPolicy` sizes Gateway models from the limits the Gateway
serves. Built with a `ModelCompactor` on the provider and no `model_catalog=`, it
reads nothing when it is built; the first request for a model the bundled catalog
doesn't list awaits `provider.served_model_catalog()`, which reads `/v1/models`
through the same retried, time-bounded lookup as `price_book()`, shared with any
lookup in flight, and keeps the result for the provider's lifetime; a `price_book()`
read made earlier has already kept it, so the first request reads nothing new. Each model's
window is its `max_input_tokens`, the most input the Gateway accepts, and its output
limit its `max_output_tokens`. A model the Gateway doesn't list with both, or a
failed read (logged once), is an unknown model: the policy uses
`fallback_context_window=` if set and otherwise refuses the request with
`UnknownModelCapacityError`; a failed read is tried again on the next request.
`uncompacted_if_unsized=True` instead runs such a request, or one whose window is too
small for the reply, the summary and recent context, without compacting, and logs
one warning per model. A generated project's `policies/context.py` builds the policy
that way for the Gateway, so a model the Gateway sizes compacts from its first
request and one it can't runs uncompacted rather than failing. Since nothing is read
at startup, `resolve_agent_budget(agent, provider)` can't budget a Gateway model
before then. The served limits are not part of the
policy's identity, so a Gateway that changes them changes later budgets without
stopping paused sessions from resuming.
`GatewayProvider(..., prompt_cache_key=True)` sends the conversation's cache key as
`prompt_cache_key`; leave it off unless the Gateway's Chat Completions accepts that
field, because a Gateway that refuses unknown fields refuses the whole request.

Completed model events retain the response `id` and raw `usage`, including token
counters and Gateway-reported `cost`, `cost_currency`, and `cost_status`. Cost is
a decimal USD string when reported. A pending or unavailable cost is `null`,
which is distinct from a reported zero. For an available response ID,
`await provider.get_generation(request_id)` reads current status and usage using
the same key (which needs receipt-read scope). Lookup does not replay output,
resubmit inference, reserve funds, or settle a charge. Close the provider with
`await provider.aclose()` when finished with it.

The usage dashboard and `/api/usage/rollup` show up to 100 latest completion-time
reported-cost observations within the requested session filters and time window.
They are separate from PriceBook estimates, are not summed into a bill, and do
not represent current wallet balances. Truncation is explicit; narrow the filters
to inspect a smaller window. Memory, SQLite, and PostgreSQL support this projection;
custom stores may report it as unavailable. Generation lookup can return a later
reported amount but does not rewrite historical completion events or automatically
refresh these observations.

Gateway owns prices, balances, reservations, spending caps, and settlement.
Runtime's PriceBook estimates and `max_estimated_cost` remain local execution
safeguards; they are separate from the reported charge and do not promise a strict
financial ceiling. Interrupting or deleting a Runtime session does not release a
Gateway hold. A lost connection can leave remote execution and cost unknown;
response IDs are retained in completed model events. The normal provider privacy
boundary omits untrusted error IDs, so an interrupted response may leave no ID
available for lookup.

A new POST can create a new charge, so retries are narrow. Each model step's
request carries an `Idempotency-Key` derived from the step and the exact request
body; a retry of that step sends the same key, and the Gateway treats it as a replay
of the first request, not a new one. For a keyed request, a Gateway error response
is retried when the Gateway says so, with an `x-should-retry: true` header or
`"retryable": true` in its error, and is final when either says no. For example,
`admission_stale` (the request's plan went out of date before admission, so nothing
ran) is retried with the same key. An error with neither signal stays retryable when
its code says nothing was admitted or ran (`rate_limited`, `gateway_unavailable`,
`upstream_overloaded`), and a keyed request also stays retryable when no Gateway
answer arrived (a timeout, a dropped connection, a proxy error). Every other Gateway
code is final. Retries stay within the run's `RetryPolicy` attempts and backoff, and
no failure is retried once response content has started. A replay of a request the
Gateway already completed returns its stored response, or fails with
`response_unavailable` rather than running it again. A request sent without a step
(a direct `provider.stream(...)` call) carries no key, and then only those three
codes are retryable, never when the Gateway says not to retry.

### Optional catalog-priced local budgets

Load a price snapshot at application startup, before accepting work:

```python
from decimal import Decimal
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation

prices = await provider.price_book()
app.budget_policy = BudgetPolicy(limits=(BudgetLimit(
    scope="app",
    max_estimated_cost=Decimal("1.00"),
    pricing=prices,
    reservation=BudgetReservation(max_input_tokens=8192, max_output_tokens=2048),
),))
```

To price per-session caps without managing refreshes yourself, compose the same
provider into `GatewayPrices`. It reads the catalog once and reuses that book for
`refresh_after_s` (300 seconds unless set); the first call after that reads it again.
`priced()` returns Cayu's bundled `default_price_book()` with the Gateway's prices
added; `priced(book)` starts from your own book instead, and its entries win wherever
both price a model:

```python
from cayu.budgets import BudgetLimit
from cayu.providers import GatewayPrices

prices = GatewayPrices(provider)
cap = BudgetLimit.usd(5, pricing=await prices.priced())
```

An expired book is never served. When the catalog can't be read, or holds no usable
price, `price_book()` and `priced()` raise `GatewayPricesUnavailable` with the URL and
the reason, so the run is not started with a book that lacks the Gateway's prices. A
model the catalog does not list or price stays unpriced and is refused by the budget
like any other unpriced model. Unchanged catalog prices keep the same book identity
across refreshes; a resumed session whose restated cap carries changed prices follows
the profile-adoption rules described under refresh below.

This uses ordinary Runtime reservations and estimate-based settlement. The helper
is optional: inference does not fetch prices automatically. It makes an authenticated
`/v1/models` lookup and returns an independently usable `PriceBook`; applications
may compose its `prices` with other providers' entries in their own price book.
It never reads generation receipts, sends a charge ceiling, or changes Cloud limits.

Prices match exact model IDs under `cayu_gateway`. Nano-USD per unit is converted
to USD per million tokens as `nano_usd / per_units / 1000`, using decimal arithmetic
and rounding repeating fractions upward. Input, output, cache-read and cache-write
components map to the corresponding `PriceTier` fields. Reasoning tokens already
count as output in Runtime, so output uses the higher of the output and reasoning
rates, without adding a second reasoning charge. Each schedule's `Provenance.source`
records the exact Gateway `price_id`; its URL identifies the catalog and its `as_of`
is `unspecified`, as is the book's `generated_at`: the catalog supplies no
authoritative timestamp. Unchanged catalog pricing retains the same book and budget
identity across refresh and restart. Applications may log fetch time separately;
it is not a promised price-validity window or part of pricing identity.

Models with nonzero request/tool-call charges, unknown dimensions, unsupported
currency/version, malformed or duplicate components, or missing input/output rates
are omitted. Absent cache rates remain absent. Explicit zero token rates remain valid
zero prices. Duplicate/invalid model identities reject the catalog; an empty catalog
or one with no usable prices raises `ValueError`. No zero-price placeholder or default
catalog fallback is installed. An omitted model fails ordinary reserving-budget
admission before dispatch. Keep those budgets configured; omitting a budget is not a
substitute for handling a failed price lookup.

To refresh, explicitly call `await provider.price_book()` again, then install a
complete replacement `BudgetPolicy` as above (preserving your other limits).
Fetching does not mutate the old book, existing reservations, or application policy.
Calls made while a lookup is in flight share it instead of each sending their own; a
finished lookup is never reused, so the next call fetches the catalog again.
The lookup retries what a Gateway model call retries (Gateway unavailability,
upstream overload, rate limits, dropped connections), honouring `Retry-After`, under
the default `RetryPolicy`: its attempts and backoff, with its `max_retry_elapsed_s`
bounding the whole lookup. A shared lookup retries once for all of its callers.
If fetching/validation fails, no replacement occurs; decide whether to retain the
previous estimate or suspend new admissions. Existing sessions retain their recorded
execution profile; changing their pricing follows normal explicit profile-adoption
rules, not automatic migration. Catalog prices can change after loading: local
estimates and reservations are not a guaranteed supplier-charge ceiling.

## Compatible Chat Completions

Fireworks, Baseten Model APIs, OpenCode Go, and other compatible endpoints work
through Cayu's generic adapter. Register it and route the agent to its name:

```python
from cayu import AgentSpec, CayuApp
from cayu.providers import ChatCompletionsProvider

provider = ChatCompletionsProvider(
    name="fireworks",
    api_key_env="FIREWORKS_API_KEY",
    base_url="https://api.fireworks.ai/inference/v1",
)
app = CayuApp()
app.register_provider(provider, default=True)
app.register_agent(
    AgentSpec(
        name="assistant",
        model="accounts/fireworks/models/YOUR_MODEL_ID",
        provider_name="fireworks",
        system_prompt="Help the user.",
    )
)
```

Change the provider name, base URL, API-key environment variable, and model ID
together:

| Service | Base URL and credential | Model ID |
| --- | --- | --- |
| Fireworks | `https://api.fireworks.ai/inference/v1`; `FIREWORKS_API_KEY` | `accounts/fireworks/models/...` |
| Baseten Model APIs | `https://inference.baseten.co/v1`; `BASETEN_API_KEY` | Baseten catalog model ID |
| OpenCode Go | `https://opencode.ai/zen/go/v1`; `OPENCODE_API_KEY` | Raw API ID such as `grok-4.5`, never `opencode-go/...` |
| Together AI | `https://api.together.ai/v1`; `TOGETHER_API_KEY` | Together catalog model ID |
| Mistral AI | `https://api.mistral.ai/v1`; `MISTRAL_API_KEY` | Mistral catalog model ID |
| Ollama | Commonly `http://127.0.0.1:11434/v1`; placeholder key | Pulled model name |
| vLLM | Commonly `http://127.0.0.1:8000/v1`; server key or placeholder | Served model name |

For local HTTP endpoints such as Ollama or vLLM, pass `allow_http=True`;
`OpenAIProvider` and `AnthropicProvider` accept the same opt-in for local
Responses or Messages servers. OpenCode
Go models span multiple protocols: use `ChatCompletionsProvider` for its Chat
Completions models and the matching Cayu protocol adapter for its other models.
Always use the raw API model ID.

Set `AgentSpec.provider_name` when routing explicitly, or register one provider
with `default=True`. Keep credentials out of `AgentSpec`, model IDs, and source
files. `cayu check` reports missing or ambiguous provider routes without calling
a provider.
