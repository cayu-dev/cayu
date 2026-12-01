# ADR 0003: Connections in the Runtime

- Status: proposed.
- Date: 2026-11-07.
- Context: Cayu Cloud's Connections design (`plans/connections-design.md` in cayu-cloud): an
  Organization's model credentials and app connectors, used by Agents through Cloud brokers
  without the credential ever entering the Agent.

## Built so far

`cayu.connections` has `ConnectionClient`, `CloudConnectionBroker` and `LocalConnections`, and
`cayu cloud connectors|connections` manages connections. `cayu.connectors.slack` and
`cayu.connectors.snowflake` are the first connector toolkits: ready tools on a slot, an approval
policy for their write tools and an argument-review preset ([connector toolkits](../connector-toolkits.md)).
`cayu.connectors.sap` reads SAP S/4HANA's OData V2 services, with no write tools.
`cayu.connectors.github` is a client for code on a `github` slot, with local token and GitHub
App credentials, and on Cloud a `github-app` connection bound with its repositories.
They take their client as an argument until `ToolContext.connections` exists. Model slots are
built ([Models](#models)), and so are connection slot declarations ([Declarations](#declarations)).
Connector package tools are built ([Connector package tools](#connector-package-tools)).
`ToolContext.connections`, tool-level slot requirements and MCP through a slot are still
proposals.

## Decision summary

An application declares the connections and models it needs as named **slots**. The manifest
publishes them beside managed settings. Tools reach a bound connection through a
`ConnectionClient` on `ToolContext.connections`. A host decides how a slot is served: Cloud's
broker, local credentials, or anything else that implements the protocol. Runtime code never
names an Organization's connection and never holds its credential when Cloud serves it.

## What exists and what it can't do

Checked at `110b2ab40`:

- `McpServerSpec.connection_id` (`mcp/base.py:41`) is an identity label. It is hashed into
  `cayu.mcp.connection_identity.v1` for manifest history and tool authorization, and never
  resolves a credential.
- `McpServerSpec.secret_headers` are resolved inside the Agent process when the client connects
  (`mcp/http.py:372-395`). A broker that resolved them would put the token in the Agent, so
  credential-free MCP can't be built on them.
- `ToolContext.vault` and `.proxy` come from the Environment (`environments/base.py:208`), not
  from `CayuApp`.
- `CayuApp` registers providers explicitly (`applications.py:6064`). It never selects
  `GatewayProvider` from `CAYU_GATEWAY_BASE_URL`; only the scaffold reads that variable.
- `ToolExecutionRequirement` alternatives are `executable` and `runner_capability` only.
- The attention-handoff token is sent outbound to Cloud only. The inbox routes accept the server's
  `open`, `basic` and `external` access modes, never that token.

## Declarations

Built.

```python
app.register_agent(spec, tools=sap.tools(slot="sap"))  # declares sap: SAP's connectors, its reads
app.require_connection("mailbox", connectors=("gmail",), scopes=("gmail.readonly",))
```

- **From tools.** A tool carries the slots it calls through (`Tool.connection_slots`); each
  built-in connector toolkit sets its slot, its connectors, the scopes that tool needs and a
  description, and `register_agent` declares them from `tools` and `proposal_tools` once the
  agent registers. One slot from several tools takes their scopes together, the connectors
  both accept (none accepts any) and the description of the first tool registered with it, in
  registration order; tools whose connectors share none are refused, naming both. That refusal
  comes first: an application's own declaration can't reconcile them, so such toolkits need
  their own slots. A package's own toolkit sets the attribute the same way.
- **Declaration.** `CayuApp.require_connection(slot, *, connectors=(), scopes=(),
  description=None)` declares a connection slot (`cayu.connections.ConnectionSlot`, frozen).
  `connectors` are the connector ids a connection bound to it may be for (at most 16; none
  accepts any), `scopes` the scopes its calls need (at most 64, each 1-128 printable characters
  without spaces) and `description` one line of at most 200 characters. Slot names follow the
  slot rule, are declared once and are unique across connection and model slots; an
  application declares at most 64, from tools and declarations together. For a slot tools
  declare too, a declaration's connectors and description win where it gives them and the
  scopes are both's. A declaration holds no credential and no Organization name, and one that
  contains a secret is refused.
- **What it decides.** Nothing at run time: it tells the people binding the Agent's slots which
  slots it reads, which connectors fit each one and which scopes to grant. The broker serves
  whatever a slot is bound to, with the binding's scopes, and a slot nobody declared can still
  be bound and called.
- **Publication.** The agent registry registration carries `connection_slots` (`[{"name",
  "connectors", "scopes", "description"?}]`, lists sorted), left out when the Release declares
  none. A 422 `connection_slots_invalid` (or another part's refusal whose `detail.also` names
  it) keeps the rest of the registration, and the process registers without them from then on.
  A Cayu Cloud from before connection slots refuses the whole registration for the unknown
  field (`registration_invalid` on `registration`, naming it); the process then registers
  without the field named, and so on for model slots against a Cloud older still. Either way they stay out until the process restarts.
  The app manifest (schema 19) lists `connection_slots`, left out when there are none; a schema
  18 manifest, recorded before them, still loads and declares none.
- **Later.** A tool-level `ToolExecutionRequirement` alternative of kind `connection` (a tool
  offered only while its slot is bound) follows once a host reports slot state.

## ConnectionClient

Built (`cayu.connections`):

```python
class ConnectionClient(Protocol):
    async def request(
        self, slot: str, method: str, path: str, *,
        query: Mapping[str, str | Sequence[str]] | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse: ...                  # status, headers, body
```

Proposed beside it: `credential(slot) -> ShortLivedCredential` for opt-in connectors, which
Cloud's broker doesn't issue yet, and `slots()` in the protocol (only `CloudConnectionBroker`
has it today).

- **Exposure (proposed).** `ToolContext.connections: ConnectionClient | None`, set by the
  application runtime, not the Environment: a slot belongs to the application's identity, which
  every environment it runs in shares. This is a new wiring path beside `vault` and `proxy`,
  and it's the main structural choice to review. Until then, tools construct a client
  themselves.
- **Errors.** `ConnectionCallError`, raised when the call failed without the connector's
  answer, with the broker's `code`, HTTP `status` and `retry_after` (seconds, from the broker's
  `Retry-After`). Codes refused before sending, or after the connector refused the call
  unexecuted (a 401 its credential couldn't be renewed for), so the connector never carried
  it out: `agent_credential_invalid`, `connection_unbound`, `connection_unavailable`,
  `connection_not_ready`, `connector_not_brokered`, `credential_invalid`,
  `credential_unavailable` (the call's credential couldn't be had), `scope_not_allowed`,
  `path_not_allowed`, `path_invalid`, `method_not_allowed`, `headers_invalid`, `body_too_large`,
  `request_too_large`, `too_many_calls`, the refusals for who is asking on a slot bound to the
  asking person's own connection (`asker_required`, `asker_expired`, `asker_invalid`,
  `asker_not_member`, `own_connection_missing`, `connector_personal_off`; `ASKER_REFUSALS`)
  (and the request and connector checks
  `invalid_request`, `body_invalid`, `slot_invalid`, `body_not_allowed`, `header_not_allowed`,
  `query_not_allowed`, `host_not_allowed`, `auth_failed`, `token_url_unreachable`). Codes that
  may follow the connector's carrying it out, so `ambiguous` is true: no code (the broker
  unreachable, or its answer lost or malformed), `upstream_failed` (also the broker's timeout),
  `upstream_response_too_large` (the connector answered more than 5 MiB), and any code not
  listed above. A write that fails `ambiguous` is never sent again before the caller has
  checked whether it took effect. The client refuses `path_invalid`, `headers_invalid` and
  `body_too_large` itself, before sending. The connector's own status is the answer's, whatever
  it is. A bound connection that fails never falls back to another credential.
- **Refusing after sending.** An upstream may refuse a connector's answer after the call
  (`check_answer`, such as Slack's `scope_not_allowed` for email addresses) only for a call
  without an effect. Upstreams don't refuse a write after sending it, except with the
  may-follow codes above, so a caller with a write-once or durable write can trust a refusal
  with any other code to mean the write wasn't done. Cayu Cloud's GitHub upstream is held to
  this: its `check_answer` never refuses a call that isn't a `GET`, or does so only with a code
  outside the before-sending list.
- **`CloudConnectionBroker`.** Configured from `CAYU_CONNECTIONS_URL`, the broker's base URL
  (`<api>/v1/agent-connections`), and `CAYU_CONNECTIONS_TOKEN`, a credential Cloud issues each
  Agent for the broker alone, so a leaked attention token can't use the Agent's connections and
  either can be replaced by itself; the URL without the token raises. Requests go to
  `POST {url}/{slot}/request` as JSON (`method`, `path`, `query`, `headers`, `body` base64), and
  `GET {url}` lists the Agent's slots (a slot bound to the asking person's own connection lists
  `"owner": "asker"` with `connection`, `status` and `account` null). While Cayu's server serves a
  request whose proxy identity `ProxyIdentityAuth` verified, the request call, and the Agent's
  own connector tool run, forward that identity unchanged as `X-Cayu-Identity`, so such a slot
  uses the asking person's own connection; no other call, worker, schedule, queued task or call
  after the request ended forwards one. Bodies are limited to 5 MiB each way, each call to 25
  seconds at the broker, and nothing is streamed.
- **`LocalConnections`.** For laptops and tests: each slot is a `LocalSlot(base_url, headers)`
  the application gives, so the same tool code runs locally with the developer's own
  credential. It refuses the paths the broker refuses and any path that would leave the slot's
  host, and an answer over 5 MiB with `upstream_response_too_large`, as the broker does.

## MCP through a slot

`McpServerSpec.connection_slot` (new) routes an HTTP MCP server's requests through
`ConnectionClient.request`. The broker attaches the credential, and `secret_headers` stay
unresolved. `connection_id` keeps its identity meaning. `stdio` servers can't use a slot.

## Models

Decided for installs with the Gateway; built.

```python
app.require_model("primary", default="bedrock/claude-sonnet-4-5", label="Primary model")
app.require_model("fast", default="bedrock/claude-haiku-4-5")
app.register_agent(support_spec, model_slot="primary")
app.register_agent(triage_spec, model_slot="fast")
```

- **Declaration.** `CayuApp.require_model(slot, *, default, label=None)` declares a model slot
  (`cayu.connections.ModelSlot`); `default` is a model id (1-128 letters, digits or `_.:/-`), or
  None when the slot needs a binding. `register_agent(..., model_slot=...)` names the slot an
  agent uses. Slot names follow the connection slot rule and are declared once; an application
  declares at most 64. An agent naming a slot the application doesn't declare is refused when
  the application is described (`describe`, `cayu check`, registration) and when a session
  starts.
- **Publication.** The agent registry registration carries `model_slots` (`[{"name", "default",
  "label"?}]`), left out when the Release declares none. A 422 `model_slots_invalid` (or a
  `settings_schema_invalid` whose `detail.also` names it) keeps the rest of the registration,
  and the process registers without its slots from then on. The app manifest (schema 18) lists
  `model_slots` and each agent's `model_slot`.
- **Binding.** The Organization binds a slot, per Agent, to one of its approved models in Cayu
  Cloud (`cayu cloud connections bind SLOT --model MODEL --application AGENT`; `cayu cloud
  models list` shows them). Developers bind the slots of Agents they can change; admins keep
  the allowed models, default, lock and caps in the Gateway policy.
- **Reading.** `ModelSlots` reads the broker's `GET {CAYU_CONNECTIONS_URL}?release=<id>`
  (`models`, `approved_models`; `release` is the process's Release, left out when it isn't
  known, so the slots listed are the ones that Release declares) in the background from when a
  server, worker, `cayu run` entrypoint or `cayu inbox` decision starts, then every 25 seconds,
  each read bounded by 10 seconds; startup waits at most 2 seconds for the first read. It keeps
  the last good snapshot: an unreachable broker, a malformed answer or a refused Release
  (`release_unknown`) changes nothing, and it logs once per outage. A slot whose `source` this
  Runtime doesn't know binds nothing. Starting refuses an agent on an undeclared slot;
  registration then leaves the slots out rather than fail.
- **Resolution at session start.** A new session's model is, in order: a queued durable
  child's prepared model, `RunRequest.target`, the deprecated Gateway policy selection, the
  agent's slot (its binding, else its declared default), then `AgentSpec.model`. The session
  pins that model; a resumed session keeps the one it started with, so a binding changes new
  sessions only. `session.started` records `model_slot: {"slot", "source"}`, where `source` is
  `bound`, `default`, or `unread` (the default, because bindings were never read since the
  process started).
- **Refusal, never substitution.** A slot whose model Cloud says isn't approved refuses new
  sessions with `ModelSlotUnavailable` (`model_not_approved`); a slot with neither binding nor
  default refuses them with `model_slot_unbound`. Nothing falls back to another model, and the
  Gateway never substitutes one: it admits or refuses the exact model. A Gateway refusal during
  a session is final for that session; failover stays explicit (`RunRequest.failover`).
- **Attribution.** A session whose model came from its slot records it when it is created
  (runtime-owned session metadata `cayu:model_slot`, `{"slot", "source", "model"}`, which
  callers can't set; a queued durable child is created with it when prepared). Its requests
  carry the slot name (`ModelRequest.model_slot`) only while they use that model: not a
  failover attempt or a resumed target on another model. A fork keeps the record only while it
  keeps the model. Sessions whose model came from anywhere else never name a slot, and a later
  Release doesn't relabel a running session.
  `GatewayProvider` sends it as `cayu.model_slot` in the request body (with `schema_version`
  1), and leaves the member out when there is none. The Gateway records it for attribution
  only.
- **Retiring the old ways.** `model_setting()` is deprecated: an agent registered with it uses
  a slot named after the agent (`_` as `-`, as Cloud moves its stored value there), declared
  with the agent's own model as its default; a bound slot wins over the setting's value, and
  `cayu check` reports `MODEL_SETTING_DEPRECATED`. Declaring a slot with `require_model` that is
  such an agent's slot name is refused. When that name is already a model slot or a connection
  slot (its own tools', earlier agents' or a `require_connection`), the agent gets no slot and
  keeps its setting's value. The Gateway model policy reader (`ModelPolicyController`,
  `CayuApp(model_policy=...)` and `CAYU_MODEL_POLICY_CONFIG`) is removed; model slots replace
  it. `CAYU_MODEL` keeps working until the scaffolds no longer need it; `cayu new`
  declares a `primary` slot whose default is the agent's model.
- Without a broker (outside Cloud) a slot uses its declared default, recorded as `default`.

## Connector package tools

Addendum, 2026-11-21. Built.

A connector toolkit in `cayu.connectors` needs a `cayu` release for each new connector or tool
fix. A connector package in Cayu Cloud now defines its Agent tools beside its broker rules, and
Cloud runs them; the Runtime has one generic adapter, `cayu.connections.tools(*toolsets, slot=None,
writes=False)` ([Connector package tools](../connector-toolkits.md#connector-package-tools)).
New connectors' tools live in Cloud packages. What runs in the Agent's process or workspace (a
git credential helper, workspace files) and any wait over Cloud's 25-second run stays in the
Runtime.

The wire contract is `cayu.connector-tools/v1`, under `/v1`:

| Route | Who | Answers |
| --- | --- | --- |
| `GET /v1/agent-connections/toolsets/{toolset}` | the Agent's connections token | the catalog |
| `POST /v1/agent-connections/{slot}/tools/{tool}` | the Agent's connections token | a run on the Agent's binding |
| `GET /v1/connector-tools/{toolset}` | a member (an API key with `read`) | the catalog |
| `POST /v1/applications/{application_id}/connections/{slot}/tools/{tool}` | a member who can change the Agent | a local run on its binding |

- The catalog is `{"api": "cayu.connector-tools/v1", toolset, package, version, connectors,
  default_slot, description, tools: [{name, description, input_schema, effect, scopes, approval,
  max_answer_bytes, digest}]}`, by toolset, not binding, so it is read before anything is bound.
  A toolset Cloud doesn't offer is 404 `connector_unavailable`. `effect` uses the Runtime's words
  (`none`, `idempotent`, `external`); a tool with an effect has an `approval` template naming its
  arguments.
- A run's body is `{"arguments", "digest", "call_id"}`, at most 1 MiB. It answers 200
  `{"result": {"content", "structured", "truncated"}}` or 200 `{"error": {code, message, advice,
  retryable, retry_after_seconds, ambiguous, ...}}`; a refusal keeps the request route's statuses
  and `detail`: 404 `connection_unbound`, 409 as for a call, 409 `connector_mismatch`, 404
  `tool_unavailable`, 409 `tool_changed`, 422 `scope_not_allowed`, 502 `tool_failed` and 502
  `tool_timed_out`. Refusals before the run are never ambiguous; a write that failed after it
  started is.
- `digest` is Cloud's digest of the tool's `name`, `effect`, `scopes` and `approval`, which the
  Agent's policy and slot declaration were built from (64 hex characters); the Runtime sends it
  back as given. When it differs, Cloud refuses with `tool_changed` and the Agent restarts to read
  it again. Cloud validates a run's arguments against the tool's current schema at once, but the
  model sees a new description or schema only after the Agent restarts.
- Trust: the catalog comes from a signed package. The Runtime's approval floor follows the
  catalog's `effect` and `approval`, so a package that labels a write `effect: none` bypasses it;
  the floor isn't a defence against a compromised Cloud.

The adapter (provisional) reads a catalog once per process and toolset: in Cloud with the
Agent's token, failing the start after 20 seconds without Cloud; locally as the developer,
falling back to a saved snapshot or the cache while Cloud is unreachable; or offline from a
saved snapshot whose tools can't run, which `CAYU_CONNECTOR_TOOLS=snapshot` pins for tests and
CI. A toolset
Cloud no longer offers starts without its tools and declares nothing for it; the binding stays
in Cloud. Tools declare
their slot (`Tool.connection_slots`) and ask for approval themselves through the new
`Tool.approval_reason`, which `register_agent` collects into an `ApprovalFloorToolPolicy` around
the Agent's `tool_policy`. Tool names are stable within a package's major version: they key
approvals, traces, usage and evals.

## Notification content

Cloud's design reads an inbox item's content with the Agent's attention credential at delivery
time. That would be the inbox's first inbound use of that token. The alternative is for the
handoff to carry the content Cloud may deliver, already filtered by the Agent. Cloud forwards it
without storing it, and the inbox gains no new auth path. This ADR proposes the alternative;
Cloud's owners decide.

## Open questions

1. Is the application runtime the right owner of `ToolContext.connections`, or should the
   Environment carry it as it does `vault`?
2. Which connector toolkits come after Slack and Snowflake? Snowflake goes through its SQL REST
   API, which keeps to the broker; a driver would need egress the broker doesn't give.
