# Provider-error diagnostics

Provider errors show the provider's own explanation by default. When a bundled
adapter (OpenAI, OpenAI subscription, Chat Completions, Anthropic, Vertex) gets an
HTTP error or an SSE `error` / `response.failed` event, the public exception and
the `model.error` / `session.failed` events carry:

- The provider's message, for example `OpenAI API request failed with HTTP 404:
  The model 'gpt-x' does not exist or you do not have access to it.`
- The provider request ID (`request_id`), from the `x-request-id` / `request-id`
  header or the body, when it is a plain identifier.
- The provider error type and code (`provider_error_type`,
  `provider_error_code`) whenever they are plain identifiers, so values such as
  `insufficient_quota`, `invalid_api_key` and `model_not_found` surface.

Before anything is shown, Cayu removes the credentials it knows: the request's
own auth headers and cookie values, API key and credential query parameters,
the adapter's extra headers, and every secret registered in the application's
`SecretRedactor`. The runtime supplies that registry to model streams,
live and reconnected background streams, auxiliary inference and provider
token-count requests.
Redaction runs on the complete text first; the message is then bounded to
2 KiB. A message that would need truncation while the application's registry is
unavailable (a provider used directly, outside `CayuApp`) is omitted instead, so a
secret is never cut in half before a later redaction pass. The same rule applies
when formatting would replace control characters before that later pass;
otherwise, edge whitespace is preserved. Bodies that cannot be
read completely within 64 KiB, and messages before credentials are resolved,
stay omitted. Error types, codes and request IDs that contain a known secret, or
are not plain identifiers, are dropped.

Remaining risk: a secret the application never registered (for example a token
a user pasted into a prompt) can still appear if the provider echoes it back.
Register every workload secret with the app's `SecretRedactor`.

An error event inside an HTTP-200 SSE response is still a provider failure.

For an authorized investigation that needs more than the public message (full
parameters, field states, status conflicts), opt into a separate private
capture scope:

```python
from cayu.providers import capture_provider_errors
from cayu.vaults import SecretRedactor

# write_private_record is application-owned: restricted storage, no public logs.
# Register all workload secrets that could be echoed by the provider.
with capture_provider_errors(
    write_private_record,
    redactor=SecretRedactor(workload_secret_values),
) as capture:
    async for event in app.run(request):
        handle_event(event)

if capture.sink_failures or capture.records_dropped:
    report_incomplete_diagnostics()  # Do not claim that no provider error occurred.
```

The synchronous sink receives detached JSON-compatible records only on errors.
It must complete promptly. Cayu never sends these records to a model, appends
them to a session, or includes them in support bundles. Applications own storage,
access controls, cleanup, and retention. Use an owner-only directory/files (for
example POSIX `0700`/`0600`), or equivalently restricted storage. Capture is off
by default. An empty `SecretRedactor` is an explicit choice for workloads without
registered secrets; it is not automatic anonymization of customer data.

## What is preserved

Bundled HTTP transports capture OpenAI-shaped HTTP error bodies and SSE `error`
and `response.failed` events before public sanitization. The record contains:

- A local UUID `capture_id`, optionally supplied by the caller to correlate a
  private prepared-request artifact. It is **not** the upstream request ID and
  is not sent to the provider. Prefer one scope per prepared request when exact
  request-level correlation is required.
- The actual HTTP status separately from an explicit error-body status.
- All valid explicit body statuses in `error_status_codes`, keyed by their fixed
  paths: `status_code`, `error.status_code`, `response.status_code`, and
  `response.error.status_code`. Only paths belonging to the observed envelope
  are included. `error_status_conflict` states whether they disagree;
  `error_status_code` is present only when at least one body status exists and
  all agree. The transport HTTP status is not part of this body-status comparison.
- The upstream `x-request-id`, or the body's request ID when no header exists,
  with its source stated. No arbitrary response headers are retained.
- Bounded message, parameter, error type and code, plus a state for each field:
  present, absent, invalid, redacted, truncated, or omitted because oversized.
- A fixed transport exception category when no API error body is available.
  Raw transport exception text, URLs, headers and tracebacks are not captured.
  Mid-stream failures also retain the already-received HTTP status and redacted
  request ID, without reading more of the response. Pre-header failures do not
  invent either value. Both report `body_state="unavailable"`.

Request headers are used only as additional redaction secrets, including the
bare authorization credential. No request bodies or successful output are
captured. Redaction runs before truncation. Messages are bounded to 4 KiB,
parameters/request IDs to 256 bytes, and type/code to 128 bytes. Fields above
64 Ki characters are omitted whole; malformed Unicode fields are explicitly
omitted instead of being repaired after redaction. HTTP body decoding respects a 64 KiB bound.
There are at most 32 records per scope. Sink failures and dropped records are
counted without exposing sink exception text or replacing provider exceptions.

Custom transports can call `capture.record_error(...)` explicitly. They must
provide request credentials for redaction and accurate source metadata. Other
provider-specific streaming error shapes are not automatically interpreted.
For nested envelopes, pass `status_fields` with explicit status values at the
fixed paths above. Only integers from 100 through 599 are retained; booleans,
strings and arbitrary keys are omitted. Without `status_fields`, the supplied
error's `status_code` is recorded at that path. These fields are private evidence,
not classification or retry inputs.

Scopes are task-local and nestable. Inherited child work must finish before its
scope exits. Do not leave an async generator unclosed across scope boundaries.
No network retry, additional request, header injection, or recovery permission
is introduced by capture. Classification continues to use the provider's typed
status/identity, not diagnostic text.

## Interpreting compaction failures

A compactor's `model.completed` record accounts for an attempted model call; it
does not alone mean success. Inspect `purpose`, `compaction_outcome`, error
fields, and `context.compaction.failed`. A rejected compactor call must not be
counted as a successful actor response. Private capture can retain the provider
explanation while ordinary durable events keep the privacy-safe failure state.

Capture records what the provider actually supplies. An absent explanation or
request ID remains explicitly absent; it cannot reconstruct discarded historical
details or reveal the provider's internal root cause.

## Durable rejection diagnostics

Bundled OpenAI (including subscription), Chat Completions, Anthropic, and Vertex
HTTP failures now carry a bounded safe projection in normal `model.error`
events. Their recognized streaming error envelopes use the same projection.
For example, a synthetic HTTP 400 with `Unsupported parameter: 'temperature'.`
retains:

```json
{
  "provider_rejection_reason": "unsupported_parameter",
  "provider_rejection_parameter": "temperature",
  "provider_rejection_explanation": "Remove this parameter; the endpoint or model does not support it."
}
```

These are untrusted diagnostic claims. Runtime generates the explanatory sentence
from a finite vocabulary; it never copies provider prose. A recognized flat
`code` and `param` pair can supply `unsupported_parameter`,
`missing_required_parameter`, `invalid_value`, or `positive_integer_required`.
Without such a pair, only complete, exact messages match: `Unsupported parameter:
'<param>'.`, `Missing required parameter: '<param>'.`, `<param>: Input should be
a valid integer`, and `<param>: must be a positive integer`. There is no substring
matching, arbitrary numeric constraint retention, or extraction of echoed values.

Parameters must exactly match one of: `temperature`, `top_p`, `max_tokens`,
`max_output_tokens`, `max_completion_tokens`, `messages`, `input`, `model`, `tools`,
`tool_choice`, `response_format`, `stream`, `stop`, `seed`, `reasoning_effort`,
`previous_response_id`, or `metadata`. Unknown codes and parameter paths are not
copied. Known credentials overlapping these labels suppress the diagnostic.
This fixed-vocabulary policy also works before credential resolution; it does not
assume replacement of known API keys can sanitize arbitrary customer data.

`provider_rejection_unavailable_reason` distinguishes `absent_body` and
`absent_details` from `body_unavailable` (including unread, encoded, stalled, or
transport-omitted bodies), `body_too_large`, `non_json_body`, `malformed_body`,
`unrecognized_details`, `unsafe_parameter`, and `credential_overlap`. HTTP
projection decodes at most 64 KiB; message matching examines at most 512
characters. Nested arbitrary details are ignored. Output has at most five fixed
fields and no unbounded values. Malformed JSON and nesting failures leave HTTP
status and retry classification intact.

`provider_rejection_request_id_state` is `absent`, `omitted_untrusted`, or
`unavailable`, and describes only this fixed-vocabulary projection, which never
copies identifiers. The provider request ID itself is reported separately in
`request_id` (see the top of this page) when it is a plain identifier.

Inspect retained details with:

```sh
cayu session events SESSION_ID --sqlite data/cayu.db --include-payload 10000
```

The CLI omits payloads unless requested. These diagnostic fields do not change
HTTP status, retry disposition, recovery authority, or dispatch count. A
non-retryable 400 still stops after one dispatch. They cannot recover explanations
from historical events that were already sanitized, and a recognized claim does
not establish whether the provider or a gateway caused the rejection.

## Limit refusals

An OpenAI-compatible service may refuse a request because a limit (a spending or
rate limit) would be exceeded, and name that limit in its error object:

```json
{
  "error": {
    "code": "budget_exceeded",
    "message": "A spending limit prevents this request.",
    "retryable": false,
    "scope": "organization",
    "reset_at": "2026-01-01T00:00:00Z",
    "refused_by": {"limit": "daily-spend", "changed_by": "organization_admin"}
  }
}
```

The OpenAI and Chat Completions adapters read those fields from an HTTP error body
or a stream's error event, keep them on `ModelProviderError.limit_refusal`, and
add them to the `model.error` and `model.retry` events:

| Field | From | Kept when |
| --- | --- | --- |
| `provider_limit_scope` | `error.scope` | a lowercase word of at most 64 characters (`organization`, `key`) |
| `provider_limit_reset_at` | `error.reset_at` | an ISO 8601 time with a UTC offset; written in UTC with `Z` |
| `provider_limit_name` | `error.refused_by.limit` | at most 128 letters, digits and `_ . : / -` |
| `provider_limit_changed_by` | `error.refused_by.changed_by` | a lowercase word of at most 64 characters (`operator`, `organization_admin`) |

Each field is checked on its own: a missing, malformed or oversized value is left
out and never fails the call. All of them are dropped when a known credential
appears in any of them, and none are kept before the request's credentials are
known. The message text is never parsed for them, so an Anthropic-shaped error,
whose error object has no such fields, carries none.

These fields are the server's claims, for people and applications to read ("a limit
an organization admin sets refused this; it resets at 00:00 UTC"). They never decide
a retry. What does is the server's verdict: `"retryable": false` in the error object
or an `x-should-retry: false` header makes the failure final, so the step fails after
one attempt instead of retrying a refusal that will repeat until the limit resets.
`retry_after_s` still carries the response's `Retry-After`.

## Policy refusals

A provider may decline a request on usage-policy or safety grounds: the request is
well formed and the credential is fine, but the provider won't answer what it asks.
OpenAI says so with an error code, for example a Responses stream's
`response.failed` with `{"type": "invalid_request", "code": "cyber_policy"}`. The
bundled adapters give `model.error` (and `model.retry`, `RunOutcome.failure`) a
provider-neutral classification of it:

```json
{
  "provider_refusal": "policy",
  "provider_refusal_code": "cyber_policy"
}
```

| Field | Value |
| --- | --- |
| `provider_refusal` | `policy`, the only value today: the provider declined the request's content |
| `provider_refusal_code` | the provider's code, one of `content_filter`, `content_policy_violation`, `cyber_policy`, `invalid_prompt` and `moderation_blocked` |

Both are absent for every other failure. They come from a fixed vocabulary: a code
outside it is not a refusal here, and no provider message or request ID is read or
kept, so the fields are kept even before the request's credentials are known.

- **OpenAI** (Responses over HTTP, SSE and WebSocket, and the subscription adapter)
  and **Chat Completions** read the error object's `code` or `type`, or the
  `provider_code` an OpenAI-compatible router passes on (`error.provider_code` or
  `error.metadata.provider_code`). Two different refusal codes in one error name
  none. OpenAI's `provider_api_classification_reason` for these codes is
  `recognized_identity`; a stream's refusal keeps no invented HTTP status.
- **Cayu Gateway** (`cayu_gateway`) classifies a refusal only from a Gateway error
  that says the supplier ran nothing: `upstream_unavailable` or
  `unsupported_request`. The supplier's code is read from `error.upstream_code`,
  `error.supplier_code` or `error.provider_code` (they must agree), else, for
  `upstream_unavailable`, from the message's `Upstream error: <code>` reason, of
  which only the code is read. The Gateway's own code stays `provider_error_code`. A
  supplier code on any other Gateway error, `outcome_unknown` among them, is no
  refusal: the request may have run.
- **Anthropic** (directly and on Vertex) and **Bedrock** have no error code for
  this. Their refusals arrive as a completed response whose stop reason
  (`refusal`, `guardrail_intervened`) Cayu reports as `finish_reason`
  `content_filter` on `model.completed`, not as a `model.error`, so these fields
  never appear for them.

A refusal is final on the model that gave it: the adapter sets `retryable` to false,
so the step is not sent there again (`retry_disposition` `explicit_nonretryable`).
It is the one non-retryable failure a configured ordinary-model failover moves past;
see "Explicit ordinary-model failover" in the runtime contracts.

## Runner, isolated-tool and Docker setup failures

The same rule applies outside model providers: show the failure's own text after
removing the secrets Cayu knows, and bound it only after redaction.

- **Runner command failures.** A tool whose runner command fails gets
  `Runner command execution failed: <runner text>`, for example a missing
  executable or a lost sandbox connection. The text comes from the runner's
  exception, is redacted with the session's workload redactor, and the whole
  message is then bounded to the tool-failure diagnostic limit. The `RunnerExecutionError` itself keeps its fixed
  message; the text travels beside it. Text is taken only when Cayu can format the
  exception without running application code: a builtin `__str__` over plain string
  or integer fields. Exceptions that format themselves in Python, such as
  `subprocess.CalledProcessError` (which would print its argv), or whose arguments
  are other objects, keep the fixed message.
- **Process-isolated tools.** When the child raises, the tool result shows
  `Isolated tool process execution failed.`, the exception's type and text, and
  the last part of the child's Python `sys.stderr` output (up to 1.5 KiB). The
  child sends an exception message only when it fits whole (8 KiB) and a 16 KiB
  stderr window; the parent redacts the whole window before showing its tail,
  so a secret cut at the window's start never appears. Output written straight
  to file descriptor 2 by native code or subprocesses is not captured. The tool
  result shows at most 2 KiB of exception text plus the 1.5 KiB stderr tail; these
  are fixed display limits, so a larger tool-failure diagnostic limit does not
  show more of the child's output.
- **Docker egress setup.** `docker ... failed while preparing egress` now
  includes Docker's stderr instead of a phrase allowlist. The adapter removes the
  sidecar transport token it created and masks common credential shapes: URL
  userinfo, `Authorization` and other secret header values (`X-Api-Key`,
  `Private-Token`, cookies and similar), credential-named `KEY=value` pairs
  (including `--env=TOKEN=x`), quoted `"key": "value"` and `'key': 'value'`
  mappings (also escaped JSON), `password: x` lines, credential flags such as
  `--password x` and `docker login -p x`, and PEM and PGP private keys. A value
  with an unclosed quote is masked to the end of its line. It then flattens control characters
  and bounds the result to 1 KiB. Command arguments are never copied.

Remaining risk is the same as for providers: an unregistered secret that matches
none of these shapes is shown if the failing component echoes it.

Task errors and other records written before a redaction fix keep the text they were
stored with. `cayu task scrub-error` applies the current redaction to a task's stored error
again, or to every task's with `--all`; see
[scrubbing stored failure text](control-plane.md#scrubbing-stored-failure-text).

OpenRouter upstream provider names follow the same rule. A short plain name
(letters, digits, spaces and common punctuation, at most 64 characters, no word
longer than 24) is reported as-is unless it contains a registered workload
secret; anything else becomes a digest. An unregistered secret of 24 characters
or fewer that fits that shape would therefore be shown if a router returned it
as the provider name.
