# Cayu offline capability references

Cayu is a Python agent framework with an integrated durable runtime. These
capabilities let you assemble the domain-specific harness around your model;
sessions, authority, budgets and recovery govern its execution.

These compact references are shipped in the Cayu package. They describe the
public seam to start from and the proof boundary to preserve. Use the smallest
section that matches the requested behavior. For an end-to-end operational
change, start with `cayu guide durable-operations`; it composes the sessions,
approvals, tool effects, pending actions, verification, and recovery seams below.

## domain-tool

A native Python tool subclasses `Tool`, declares one immutable `ToolSpec`, and
implements `async def run(ctx: ToolContext, args: dict) -> ToolResult`.

For a tool wrapping an application-owned service, use
`cayu guide durable-service-tools` for stable component identities and explicit
knowledge injection or environment binding across process reconstruction.

For reading public web pages, see `cayu guide references#public-pages` before
writing a fetch tool or an HTTP client of your own.

`ToolSpec` is the registered declaration:

- `name`: required durable tool identity.
- `description`: model-facing purpose; defaults to an empty string.
- `input_schema`: JSON Schema for `args`; defaults to unconstrained `{}`. Declare
  properties, required fields, and `additionalProperties` deliberately.
- `parallel_safe`: whether Cayu may execute the tool alongside siblings; defaults
  to `True`.
- `effect`: replay/mutation classification; defaults to `ToolEffect.EXTERNAL`, but
  application tools should choose it explicitly with `cayu guide tool-effects`.

The public `Tool.schema` property is authoritative at registration. Override it
only when the runtime schema is derived rather than the declared
`ToolSpec.input_schema`. Most subclasses declare `spec` on the class as shown
below; a dynamically configured subclass may instead pass a `ToolSpec` to the
inherited constructor. Tool instances expose that declaration through `spec`,
derive `name` and `description` from it, and expose the effective input schema
through `schema`.

`ToolContext` carries invocation identity and admitted runtime resources. Cayu
constructs `ToolContext` for normal runtime execution and supplies the session
identity, applicable agent/environment/budget identities, JSON `metadata`, and
the resource handles admitted for that invocation. `session_id` is the only
required `ToolContext` constructor field. Optional identity fields are
`agent_name`, `environment_name`, `causal_budget_id`, `workspace_id`,
`artifact_store_id`, and `idempotency_key`. Depending on the registered
environment, Cayu may also provide `workspace`, `artifact_store`, `runner`,
`vault`, `proxy`, and `knowledge_store`. These resource handles may be absent,
so a tool that requires one must fail clearly when it is `None`. `mcp_servers`
is always a tuple, and absence is represented by `()`; check whether it is
empty rather than comparing it with `None`. Do not set the runtime-owned
secret-capture hooks; they are Cayu wiring rather than tool-author
configuration.

`ToolResult` has four fields:

- `content`: model-facing durable text; defaults to `""`.
- `structured`: optional JSON object for workflows and operator surfaces.
- `artifacts`: JSON object descriptors for durable outputs; defaults to `[]`.
- `is_error`: whether the tool reports a failed result; defaults to `False`.

`structured` and `artifacts` are recursively read-only after construction. Use
`result.model_dump(mode="json")` when a serializer or transformation needs
ordinary JSON dictionaries and lists, and construct a replacement `ToolResult`
when changing a result.

Construct a bare unit-test context with
`ToolContext(session_id="test-session")`. This direct implementation unit test
needs no application graph:

```python
import asyncio

from cayu import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec


class LookupTool(Tool):
    spec = ToolSpec(
        name="lookup",
        description="Look up one reviewed record.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string", "maxLength": 8192}},
            "required": ["query"],
            "additionalProperties": False,
        },
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=64 * 1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if len(args["query"]) > 8192:
            return ToolResult(content="Input exceeds the 8192-character limit.", is_error=True)
        return ToolResult(
            content=f"Found {args['query']}",
            structured={"session_id": ctx.session_id},
        )


tool = LookupTool()
context = ToolContext(session_id="test-session")
result = asyncio.run(tool.run(context, {"query": "Cayu"}))
assert result.content == "Found Cayu"
assert result.structured == {"session_id": "test-session"}
```

Calling `run` directly proves the implementation for caller-supplied arguments.
It does not prove schema validation, policy authorization, runtime resource
admission, event emission, or model behavior. For a fresh starter run
`cayu generate tool NAME --agent AGENT --effect EFFECT` to create a schema,
runtime test, eval, and tracer-bullet check loop through Cayu.

## public-pages

Choose the Cayu part for reading public web pages by who reads:

- **A model reads:** register `WebFetchTool()` from `cayu.tools` instead of
  writing a fetch tool. It enforces public-address admission on every redirect
  hop, bounds response size and time, returns plain text marked untrusted, and
  pairs with `TaintAwareToolPolicy`; see
  `cayu guide tool-effects#fetch-public-pages-with-webfetchtool`.
- **Your own code reads** (a scheduled scan, a package index, a changelog): keep
  your client and parsers, and build it with `PublicHttpTransport` from
  `cayu.egress`:

```python
import httpx

from cayu.egress import PublicHttpTransport


async def read_page(url: str) -> httpx.Response:
    async with httpx.AsyncClient(transport=PublicHttpTransport()) as client:
        return await client.get(url)
```

Opening each connection resolves the host once, refuses any non-public address
with `EgressDestinationDeniedError` (including on redirects), and connects only
to the addresses it checked. `PublicHttpTransport` decides addresses only; it
leaves timeouts, response size, and the number of redirects to the application.
See `cayu guide docs/web-fetch#an-applications-own-requests` for bounded
streaming across redirects. For a site audit that records every redirect hop,
status, header, body hash and failure reason, use `fetch_hops` from
`cayu.egress`.

To convert a fetched response to plain text (and optionally resolved links) the
way `WebFetchTool` does, pass its body to `web_page_text` from `cayu.tools`
(returns a frozen `WebPageText`, unbounded unless `max_content_bytes` is given).
Its text is untrusted outside text without `<untrusted_web_content>` framing:
mark it untrusted before putting it into a prompt, and set
`untrusted_content_source = True` on any tool that returns it; see
`cayu guide outside-text`.

## approvals

Run `cayu guide order-support` for the installed restartable support agent and
external-receipt-to-native-approval adapter.

The runnable proposal-to-verification recipe is `cayu guide durable-operations`.
Tool effects describe replay risk; tool policies authorize execution. Use
`AlwaysRequireApprovalToolPolicy` for a named external-effect tool that needs a
human decision. Handle `SessionStatus.INTERRUPTED`, persist the pending action,
and resume through the public approval request APIs. Approval prompts alone are
not enforcement.

For application validation plus maintained authorization, use a narrowing
composition:

```python
from cayu.tools import GuardedToolPolicy, RequiredArguments, AlwaysRequireApprovalToolPolicy

policy = GuardedToolPolicy(
    guards=(RequiredArguments({"ask_user": ("question",)}), application_guard),
    then=AlwaysRequireApprovalToolPolicy(tools=("remember_knowledge",)),
)
```

A custom `application_guard` implements async `check(request)` and returns `None`
or a `ToolPolicyResult(decision=ToolPolicyDecision.DENY, ...)`. Any other result or
ordinary exception denies. Guards cannot authorize a call or change the request
passed to downstream enforcement. Cayu checks coverage without running guards;
unknown downstream policies and overriding policy subclasses remain unknown.
Declare a guard's `execution_profile_identity` for portable recovery and bump it
when behavior changes. Undeclared custom guards remain process-local.


## environments

For untrusted code, start with `cayu guide untrusted-code`. For Claude Code or
Codex subprocesses, use `cayu guide external-agents` to choose a launcher.

If you already have a sandbox command, `LaunchedRunner` (`cayu.runners`) wraps
a runner with an argv prefix or an `ExecCommand -> ExecCommand` function.
For example, `LaunchedRunner(LocalRunner(root), ["my-sandbox", "--"])` routes
commands through that executable. The wrapper does not itself add isolation:
your sandbox must enforce filesystem, network and process-cleanup restrictions.
Interactive processes are available only when the wrapped runner provides them.
Use a custom `ExternalAgentLaunch` for a vendor CLI if your sandbox exposes
interactive stdio directly; the external-agents guide includes that contract.

An `Environment` groups a workspace, runner, artifact store, vault, credential
proxy, knowledge store, and MCP servers. Register a static environment or an
`EnvironmentFactory`; choose a default explicitly. Local workspaces and runners
are development conveniences, not isolation boundaries. Start with Docker for
local development and Lambda MicroVM for cloud sandboxing. Docker shares the
host kernel and does not satisfy `ExecutionRequirements.untrusted()`. See
`cayu guide docs/execution-capabilities#choose-a-sandbox-and-restrict-network-access`
for Docker runners/coding environments, cloud sandboxes and network restrictions.

## artifacts

Use an `ArtifactStore` for stable uploads and generated outputs. Bridge a
workspace file into an artifact with the public copy helpers, retain artifact
identity in durable state, and test with a temporary local artifact store.

## secrets-egress

Resolve secrets through a `Vault`/`SecretRef`, and put outbound authority in
credential proxies and `HttpEgressPolicy`. Do not place secret values in source,
prompts, manifests, diagnostics, tool results, or generated plans. Virtual
credentials keep provider credentials out of the tool process. Install
`cayu[egress]` for Docker or `cayu[aws,egress]` for Lambda MicroVM, and select
an enforcing adapter to
restrict network access, including credentialless package-index destinations.
`cayu guide docs/virtual-egress`
shows `VirtualEgressEnvironmentFactory` and deny-by-default policy. The Docker
coding environment disables networking when no such access is needed.

## mcp

Use `McpServerSpec`, an MCP client, and `McpToolset`/`McpToolAdapter` to expose
remote tools. Register `tools=toolset.tools` for a static snapshot, or explicitly
register `mcp_toolsets=(toolset,)` when the application owns the complete source
and needs `await app.refresh_mcp_toolset(toolset)`. Refreshable sources require a
stable `connection_id`; wrappers sharing one live session also share one source
owner and generation fence, and additions never widen existing session ceilings.
Targeted, discovered, and provider-native references keep using Cayu's canonical
catalogue-bound authority: a changed live source generation rejects an older
reference before policy or target work, while an exactly unchanged refresh keeps
the existing generation. Approval recovery, resume, and forks continue through
the ordinary execution-profile and durable capability-ceiling checks rather than
an MCP-specific recovery path.
Apply `McpManifestPolicy`, and test discovery limits, quarantine, stale snapshots,
timeouts, naming collisions, and policy rejection without trusting server-provided
descriptions as authority. When an explicitly refresh-owned built-in session declares
exact `tools.listChanged: true`, Cayu fences the dirty source and coalesces
`notifications/tools/list_changed` into the same governed refresh path. Stdio uses
its existing reader; Streamable HTTP also owns an optional GET/SSE listener, with
HTTP 405 falling back to explicit refresh and never polling. See
`examples/mcp_list_changed_refresh.py` for a deterministic credential-free server.
MCP 2026-07-28 subscription and cache-hint capabilities remain deferred.

## sessions

Run `cayu guide order-support` for the installed restartable support agent and
external-receipt-to-native-approval adapter.

`SessionStore` owns durable session identity, transcript, events, status,
checkpoints, and pending actions. Use `RunRequest.session_id` when identity must
be stable and the resume/interrupt/fork APIs for lifecycle changes. Inspect a
configured store read-only with `cayu session`, or a Cayu Cloud Agent's sessions with
`cayu session ... --application NAME`.

## context

Context policies select model-facing history; context counting and pressure
estimation decide when to trim or compact. Compaction produces a checkpointed
summary but does not erase the durable transcript. Default-on privacy-safe
`RequestFootprint` events describe the final prepared request without retaining
its content or making a provider call; optional keyed HMAC identities make
request and cache-prefix equality comparable within one key version. Official
provider token counting remains separately opt-in. Overflow recovery must be
bounded and provider-neutral.

For a long session, `AdaptiveCompactionContextPolicy(compactor=...)` compacts
when the next request's estimated input reaches the active model's window minus
the reply's output cap and the compactor's summary bound, read from the model
catalog on every request. Near the trigger it decides on the provider's exact
input-token count, or on a byte upper bound when the provider has none.
`max_context_tokens=` or `max_context_ratio=` makes it compact earlier;
`resolve_budget(request)` shows the numbers, and
`resolve_agent_budget(agent, provider)` checks at registration that an agent's
model can be budgeted. Unknown models need a catalog entry,
`catalog_provider_names=` for a renamed provider, or `fallback_context_window=`.
Without `model_catalog=`, when a `ModelCompactor`'s provider serves its models'
limits (`GatewayProvider` does), the first request for a model the bundled catalog
doesn't list reads them (`await provider.served_model_catalog()`); a failed read or
an unlisted model is an unknown model. `resolve_agent_budget` reads nothing, so it
can't budget such a model before that request.
`uncompacted_if_unsized=True` runs a request the policy can't size without
compacting, with one logged warning per model, instead of raising.
Changes to other models in the bundled catalog leave the `context_selection` of a stored
session's execution profile as it was. The profile's other checks still apply: for a
session with `failover`, a Cayu upgrade also changes `provider_request_policy`, because it
holds each candidate's profile. A catalog you pass as `model_catalog=` is held whole, so
editing it changes the profile.

## knowledge

Knowledge stores hold reviewed/retrievable entries, separate from transcript
history and working files. Use explicit namespace, visibility, status, and
actor fields. Prove local remember/search behavior with an in-memory or SQLite
store before adding embeddings or remote infrastructure.

Every store operation runs under a `KnowledgeAccessScope`. A store built with
`access_scope=` (as the generated production store is) uses it for every call; an
unbound store, such as a bare `InMemoryKnowledgeStore()` in tests, needs
`access_scope=` on each call. A bound store refuses a different per-call scope.
Application code writes and reads like this:

```python
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    KnowledgeEntry,
    KnowledgeListQuery,
    KnowledgeQuery,
    KnowledgeStatus,
)

scope = KnowledgeAccessScope(
    allowed_namespaces=["default"], allowed_statuses=[KnowledgeStatus.ACTIVE]
)
store = InMemoryKnowledgeStore(access_scope=scope)  # or SQLiteKnowledgeStore(path, access_scope=scope)

await store.create_entry(
    KnowledgeEntry(
        id="not-a-bug-src-a-py-foo",
        namespace="default",
        kind="not-a-bug",
        text="foo() in src/a.py returning None for empty input is intended.",
        labels={"source": "researcher", "module": "src/a.py"},
    )
)
entry = await store.get_entry("not-a-bug-src-a-py-foo")

# Filter-only reads (labels, kinds, source) use list_entries, not search.
page = await store.list_entries(
    KnowledgeListQuery(
        namespace="default", kinds=["not-a-bug"], labels={"module": "src/a.py"}, limit=50
    )
)
ids = [item.entry.id for item in page.entries]

# search needs terms or text; filters only narrow it.
hits = await store.search(KnowledgeQuery(text="empty input", namespace="default"))
```

Models get the same split through the `list_knowledge`, `search_knowledge` and
`read_knowledge` tools.

To keep one agent's memory apart from another's on the same store, register it with
`knowledge_scope=AgentKnowledgeScope(namespace="research", read_namespaces=["shared"])`
(from `cayu.storage`, with optional `required_labels`). Its tools and automatic recall
then read only those namespaces and write only into `namespace`. A subagent works under
its coordinator's scope as well as its own, so delegating never widens what an agent
reads. Registration refuses a scope wider than the application's.

To find out when kept knowledge stops being true (what an entry rests on, checks,
flags, rejected work), see `cayu guide knowledge-upkeep`.

## background-work

Resubmitters calling `create_task` must handle `TaskRetryBudgetExhausted` and
`TaskEventAlreadyCompleted`. Root tasks also infer event identity from a nonblank
`input["event_id"]`; this inference stays enabled to bound repeated submissions
of the same webhook event. Without a declared policy, the shared default allows
three attempts. The second admission warns before exhaustion. Choose `retry_budget=`
on the first submission, including `TaskRetryBudget.unlimited()` when attempts
must remain unlimited; an existing event retains its original budget.

`TaskStore` owns durable work; a dispatcher claims it and a worker executes it.
Event watchers react to persisted events with delivery identity and retries.
Keep enqueue, claim, execution, result recording, and recovery distinct so a
process crash does not silently duplicate work.
Run the worker as its own process: a `[tool.cayu.workers]` entry, started with
`cayu worker NAME`, not only from the web server's lifespan. A deployed web
process can sleep when it is idle, and on Cayu Cloud it does. `cayu cloud init`
writes the entry as the Agent's `[worker]`, with `--until-idle` when the
entrypoint returns `run_task_worker_until_idle`'s result once
`worker_until_idle_requested()` is true: Cayu Cloud then starts the worker only
when its tasks are due. Its `query` must claim every task type the Agent
schedules. An entrypoint that creates tasks itself gets the flag only when a
runtime hook built in the app factory also creates them from
`after_session_interrupted`, so a pause makes the task that starts the worker.
Without the flag the worker runs all the time.
Pass `run_task_worker(..., execution_timeout_s=...)` so a handler call that
hangs or retries forever is cancelled and fails its task instead of holding the
claim, whether or not its runs are attached; without `run_task_worker`, wrap
the handler in `async with HandlerTimeLimit(seconds):` from `cayu.deadlines`.
The grace period is the end of that limit, not extra time. When your code
creates a new task to retry the same event, pass the same
`TaskCreate(retry_key=...)` each time so its `TaskRetryBudget` (3 tasks or 30
minutes by default) stops the event; past it `create_task` raises
`TaskRetryBudgetExhausted`. See `cayu guide long-running#time-limit-for-worker-runs`.
Provider rate limits and outages are retried inside each run by `RetryPolicy`
(5 attempts by default, with rate limits and overloads spread over up to 300
seconds); widen it before
creating new tasks or sessions to retry them. See
`cayu guide providers#provider-retries`.

## workflows-hooks

Workflow helpers compose deterministic steps around agent runs. Runtime hooks
observe or gate documented phases. Keep orchestration state explicit and use
`workflow_tool_names` when instructions depend on exact registered tool names;
`cayu check` validates that structural contract.

`step(...)` returns a `StepResult` with the child's `session_id`, final `text`
and validated `output`, plus how the step's model calls went: `finish_reason`
(a `ModelFinishReason` from the final call, such as `LENGTH` when the reply was
cut at the output cap), the provider's `raw_finish_reason`, and `usage`, a
`StepUsage` summing input, output, reasoning, cached-input and total tokens and
counting `model_calls` (plus `unmeasured_model_calls` that reported no usage).
Branch on these instead of reading the child's `model.completed` events. A step
replayed from the journal on resume rebuilds the same values from the child
session.

## subagents

`SubagentTool` delegates model work to a child session with explicit context
and execution policy. Parent and child retain separate durable identities.
Test child completion/interruption assertions and define cancellation or
background behavior rather than treating delegation as an in-process function.
For a helper agent started by your own application code rather than the model,
see `cayu guide references#host-started-helpers`.

## host-started-helpers

When application code, not the model, runs a helper agent for an item, wire the
child run explicitly so it links to its parent, shares the item's spend cap,
and can be queried or deleted with the rest of the job. A `RunRequest` with
`parent_session_id` does not inherit its parent's causal budget automatically:
its default causal budget id is `causal_budget_id or task_id or session_id`, so
without an explicit `causal_budget_id` and the same causal `BudgetLimit`, the
helper gets a budget of its own.

Pass a deterministic `session_id` built from the item and check under
`run_once`, `parent_session_id`, the item's `causal_budget_id`, the same causal
`BudgetLimit` as the parent, the job's `labels`, and only the evidence the
helper needs:

```python
import hashlib
import json
from decimal import Decimal

from cayu import Message, RunRequest
from cayu.budgets import BudgetLimit, PriceBook
from cayu.sessions import RunOutcome, run_once


async def review_item_with_helper(
    app,
    *,
    job_id: str,
    item_id: str,
    item_text: str,
    policy_excerpt: str,
    cap_usd: Decimal | str,
    pricing: PriceBook | None = None,
) -> tuple[RunOutcome, RunOutcome]:
    # Hash the pair so hyphenated job and item ids cannot collide.
    item_key = hashlib.sha256(json.dumps([job_id, item_id]).encode("utf-8")).hexdigest()
    parent_id = f"item-{item_key}-review"
    helper_id = f"item-{item_key}-policy"
    budget_id = f"item-{item_key}"
    labels = {"job": job_id}
    cap = BudgetLimit.usd(cap_usd, scope="causal", key=budget_id, pricing=pricing)

    parent = await run_once(
        app,
        RunRequest(
            agent_name="reviewer",
            session_id=parent_id,
            causal_budget_id=budget_id,
            budget_limits=(cap,),
            labels=labels,
            messages=[Message.text("user", item_text)],
        ),
    )
    helper = await run_once(
        app,
        RunRequest(
            agent_name="policy-check",
            session_id=helper_id,
            parent_session_id=parent_id,
            causal_budget_id=budget_id,
            budget_limits=(cap,),
            labels=labels,
            messages=[Message.text("user", policy_excerpt)],
        ),
    )
    return parent, helper
```

From inside a tool, declare `runs_agents` on the `Tool` and call
`ctx.agents.run(...)` instead: Cayu derives a retry-safe session id from the
tool call, shares the parent's `causal_budget_id`, and prepends the parent's
causal `BudgetLimit`s automatically
(`cayu guide docs/runtime-contracts#running-another-agent-from-a-tool`):

```python
from cayu.tools import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec


class CheckPolicy(Tool):
    spec = ToolSpec(
        name="check_policy",
        description="Run the policy-check helper on one excerpt.",
        input_schema={
            "type": "object",
            "properties": {"excerpt": {"type": "string", "maxLength": 8192}},
            "required": ["excerpt"],
            "additionalProperties": False,
        },
        effect=ToolEffect.NONE,
    )
    runs_agents = ("policy-check",)

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        if ctx.agents is None:
            return ToolResult(content="Agent runs are unavailable.", is_error=True)
        outcome = await ctx.agents.run(
            "policy-check",
            f"Check this excerpt against policy:\n{args['excerpt']}",
        )
        if not outcome.ok:
            return ToolResult(
                content=outcome.error or f"Helper stopped ({outcome.status.value}).",
                is_error=True,
            )
        return ToolResult(content=outcome.final_text)
```

Calling `app.delete_session(parent_id)` directly refuses while a parent has
child sessions unless `child_policy=SessionClosureChildPolicy.RECURSIVE` (from
`cayu.runtime`) is passed. To delete every session of a job without keeping a
table of session ids, query and delete by the job's label with
`delete_sessions`:

```python
from cayu.sessions import SessionQuery
from cayu.sessions.bulk_deletion import SessionBulkDeletion, delete_sessions


async def delete_job_sessions(
    app,
    job_id: str,
    *,
    close_reason: str = "Job deleted",
) -> list[SessionBulkDeletion]:
    batches: list[SessionBulkDeletion] = []
    after: str | None = None
    while True:
        batch = await delete_sessions(
            app,
            SessionQuery(labels={"job": job_id}),
            close_reason=close_reason,
            after=after,
        )
        batches.append(batch)
        if not batch.has_more:
            return batches
        after = batch.next_after
```

`delete_sessions` deletes each matched tree recursively (leaving child matches
to their matching ancestor's closure) and closes unfinished sessions first when
`close_reason` is given. `batch.refused` lists any matching sessions that could
not be closed or deleted (`SessionDeletionRefusal(session_id, reason)`), such
as an unfinished session when `close_reason` is omitted, an active run, or a
match below a refused ancestor. `batch.has_more` is `True` when more matches
remain past the call's batch (`max_sessions`, 1,000 by default); call again
with `after=batch.next_after` until `has_more` is `False` so refused sessions
are not examined again (`batch.done` is `True` when `refused` is empty and
`has_more` is `False`).

## external-agents

To run a vendor's whole agent, such as Claude Code or Codex, as a Cayu session
with recorded tokens and cost, a deadline, a USD cap and secret scrubbing,
install `cayu[claude-agent-sdk]` or `cayu[codex]` and run
`cayu guide external-agents`. Choose `linux_agent_launch` for Docker-free Linux
confinement with Landlock ABI 6 and seccomp, `local_agent_launch` for trusted
code and tests without a sandbox, or `docker_agent_launch` for a container.
The credential gateway is optional.

## evals

An `EvalPlan` combines a `CayuApp` and `EvalSuite`. Use
`ScriptedModelProvider`, in-memory stores, runtime-native trajectory assertions,
and bounded probes for hermetic regression proof. Scripted calls prove handling
of predetermined behavior, not live prompt comprehension.

For a live model, run each case several times: set
`EvalPlan(trial_policy=EvalSuiteTrialPolicyV1.create(trial_count=5, minimum_passed_trials=4))`,
or pass `cayu eval run --trials 5 --minimum-passed-trials 4`, which wins over the plan.
Without a minimum every trial must pass. Each trial costs what a single run of the case
costs. Compare only runs with the same trials and minimum.

## cost-control

Usage events feed session summaries, pricing, budgets, and run limits. Estimated
cost is evidence with provenance, not a bill. Read it with
`app.get_session_cost(session_id, pricing)`; unpriced usage is counted, not zero.
For a set of sessions, such as every session with one label, call
`app.get_sessions_cost(EventQuery(labels={"job": job_id}), pricing)`: it returns a
`cayu.runtime.CostAccountingSnapshot` whose `totals` and per-session
`session_totals` are `SessionCostTotals`. Nonzero `missing_usage_model_steps`,
`missing_pricing_model_steps`, `unsupported_pricing_model_steps` or
`unpriced_auxiliary_attempts` mean the total is partial.

A per-session dollar cap is one line:

```python
from cayu.budgets import BudgetLimit

RunRequest(agent_name="support", messages=[...], budget_limits=(BudgetLimit.usd(5),))
```

`BudgetLimit.usd(5)` is `scope="session"`, priced by `default_price_book()`: the
dated public prices shipped with your Cayu release, each with a source URL and
`as_of` date. To change one price, pass
`pricing=default_price_book().with_prices(ModelPrice.fixed(...))`, or pass your
own `PriceBook`. A model the book does not price is refused before dispatch
unless `allow_unpriced=True`; a model call that completes without usage can't be
priced either, so the cap stops the session after it. The stop message names
which cause applies. Other scopes: `"run"`, `"agent"` (key = agent name), `"causal"` (key = causal budget id, which
defaults to the root session id and is shared by its subagents) and `"app"`;
the last three can also go in `CayuApp(budget_policy=BudgetPolicy(limits=...))`.

When a model stream breaks off after output, including a hosted search,
Cayu counts the call as an unpriced step if it records the failure or
cancellation before receiving final usage. A background operation that can
still reconnect waits for its outcome. A strict limit without a reservation
stops retries and later calls in its window. A refusal before output does
not count. A worker killed before it can record the interruption leaves no
such cost record. A durable reservation covers that gap by holding the
full amount for an unresolved call.

A policy limit on the bundled prices, also with `with_prices(...)` on top, stays the
same budget when a Cayu release refreshes them: sessions keep resuming and what is
reserved keeps counting, at the new prices. Changing your own prices makes it another
budget. To pin all prices, save the book with `dump_price_book` and load it with
`load_price_book`: a loaded book is your own.
`window=BudgetWindow.rolling(seconds=3600)` or
`BudgetWindow.calendar(period="day")` limits the spend counted; the default is
all time. `action="notify"` only emits `budget.limit_reached`.

At the cap: spend is checked before every model call. Once it reaches the cap
the session emits `session.limit_reached` (`limit="estimated_cost"`), records
that step's tool calls as failed with `reason="limit_reached"` without running
them, and ends `interrupted` with `interruption_type="limit_reached"`. A session
cap does not reserve, so the call admitted just under it can end above it. For a
hard ceiling, reserve against the session's causal budget:

```python
BudgetLimit.usd(5, scope="causal", key=session_id,
                reservation=BudgetReservation(max_input_tokens=200_000, max_output_tokens=32_000))
```

A call whose reservation would pass the cap is refused before dispatch with
`budget.reservation_failed`. Size the reservation for the largest call; a call
that uses more than it reserved is still charged in full.
`max_web_search_calls` also holds that many of the provider's own hosted searches, at
the book's search price; a model the book gives no search price is then refused.
An agent with a hosted search needs `max_uses` on it to run under a cap:
`hosted_tools=[AnthropicWebSearch(max_uses=3)]`, or `OpenAIWebSearch(max_uses=3)`. Each
call then holds that many searches without `max_web_search_calls`.

A cap counts estimates: the call's usage at the prices of the limit's book. To count
what the provider says it charged, opt in on the reservation and declare the reader on
the provider:

```python
from cayu.budgets import BudgetLimit, BudgetReservation, openrouter_request_charge
from cayu.providers import ChatCompletionsProvider

provider = ChatCompletionsProvider(
    name="openrouter",
    api_key_env="OPENROUTER_API_KEY",
    base_url="https://openrouter.ai/api/v1",
    request_charge=openrouter_request_charge,
)
cap = BudgetLimit.usd(
    5,
    scope="app",
    pricing=prices,  # your book, which still sizes the reservation
    reservation=BudgetReservation(
        max_input_tokens=200_000, max_output_tokens=32_000, settle="reported"
    ),
)
```

- Each call settles at the charge in its answer; zero is a charge. An answer with none,
  with a cost still pending, with one that can't be an amount or in another currency
  settles at the whole reservation. The settlement's `reason` says which it was.
- A pending charge is corrected later. When a new call would be refused for lack of room,
  Cayu asks the provider about the limit's pending calls, the oldest first and one at a
  time, until the new call fits. The budget then counts each at its charge; its settlement
  stays as written. Nothing asks before that, and nothing on a timer. After a read that
  fails, that provider isn't asked again until the next refused call.
- A charge that can't be read counts in full. That is so when the provider will never have
  it, gives no answer, refuses the key (the one that made the call may be gone), or isn't
  registered in this process any more. A refused call's `budget.reservation_failed` event
  says in its `message` how much pending calls hold, and `list_reservations(...)` has "the
  request charge is still pending" as the `reason` of each call that settled so, also after
  its charge came. Cayu gives up on no call by itself: it stops counting when the limit's
  window is over, or at its charge once the provider answers again, for example with a
  working key. Or a person says what it was charged:

  ```python
  page = await app.budget_ledger.list_late_request_charges(scope="app", key=None)
  for call in page.entries:  # what counts in full, the oldest first
      print(call.record.reservation_id, call.provider_name, call.request_id, call.held)

  # One of them, by the two ids printed for it.
  settlement = await app.budget_ledger.settle_request_charge(
      reservation_id="bres_example",
      request_id="req_example",
      amount=Decimal("0.0125"),  # None leaves it at what it holds, for good
      settled_by="ana",
      reason="read on the invoice",
  )
  ```

  The first amount stays, the provider's or a person's. When there was one already,
  nothing changes: `settlement.changed` is false and the rest says which amount stands and
  who gave it.

  The same from a shell, on the project's own store, with `--sqlite` or `--postgres`, or
  for a running server or a Cloud Agent with `--server-url` or `--application`:

  ```sh
  cayu budget pending --scope app
  cayu budget settle REQUEST_ID --scope app --provider NAME --amount 0.0125 --reason "invoice"
  ```

  `settle` prints what the call holds and asks before it writes. `--in-full` in place of
  `--amount` leaves the call at that for good. Through a server, the caller it
  authenticated is recorded, and the caller needs full access.
  `cayu budget ask REQUEST_ID --scope app --provider NAME` asks the call's provider now,
  without waiting for a refused call. Only a server has the provider, so it takes
  `--server-url` or `--application`.
- A request that got no answer in time counts in full too, since it may have been billed.
  When `retry_on_timeout` sends it again, the new request settles at its own charge.
- A provider that isn't declared is refused before the call. Declare it only where the
  answers carry a charge, or it can be read later, since each call without one uses up its
  whole reservation.
- `xai_request_charge` reads xAI's answers; `GatewayProvider(reports_request_charge=True)`
  is for the Cayu Gateway. A key with a spending limit of its own has the charge in each
  answer. Another key's charge is pending at first, and only the Gateway's internal
  address, where a deployed Agent calls it, gives it later. For another service pass a
  function that takes the completed event's payload (`payload["usage"]` is what the
  service sent) and returns a `RequestCharge` or `None`. A
  provider class of your own sets `reports_request_charge` and puts
  `RequestCharge(...).payload()` in its completed event under `request_charge`, or
  `PendingRequestCharge(request_id).payload()` with a `read_request_charge` method that
  returns the charge, the same pending value, or `None` when there will never be one.
- With a provider key of your own at OpenRouter, its `cost` is only its fee, so it isn't
  read as the charge.
- The charge can be more than was reserved. It counts as it is, so size the reservation
  for the dearest call.
- The check before each call counts a recorded call at its charge too, and at the price
  book's estimate where it has none. Such a call holds its whole reservation in the ledger.
- Adding `settle` makes it another budget, which starts a new count.
- `BudgetCharges` takes usage, not an amount, so a charge under such a limit settles at
  its whole allowance.

Resume: resuming with the same cap stops again without a provider call. The cap
and its prices are part of the session's execution profile (for a `BudgetPolicy`
limit with a `reservation`, only its prices are), so a raised cap
needs an `ExecutionProfilePolicy` that returns `ADOPT` with
`authority_decision=AUTHORIZED` when only `INVOCATION_BUDGET_POLICY`,
`APPLICATION_BUDGET_POLICY` or `RUNTIME` changed, plus
`ResumeRequest(budget_limits=(BudgetLimit.usd(10),), profile_adoption=...)`.
No tool call from before the stop runs again, including those skipped at the
cap. Bundled prices can change on
upgrade; sessions that must resume across upgrades should load a saved book
(`dump_price_book`/`load_price_book`) instead.

Deployment-wide: `scope="app"` with a reservation, on a `PostgresBudgetLedger`
or a single-host `SQLiteBudgetLedger` that every process shares, is a
deployment-wide cap; reservations are atomic in the ledger. Every process must
configure the identical limit, price book included, because the ledger counts
spend per limit definition. Only a `BudgetPolicy` limit's amount can change without
starting a new count: what it has reserved and spent in its window counts against
the new amount. That amount isn't in a session's execution profile either, so a paused
session resumes under the amount of then. In Cayu Cloud, its setting
`budget.<name>.max_estimated_cost` changes it without a restart (`cayu guide docs/managed-settings`).
Without a reservation, or with the default
in-memory ledger, an app-scope limit is not a hard cap across processes.

Off Cayu Cloud, opt in by giving the application a stable `budget_application` name on
`CayuApp`. Any unique `BudgetPolicy` limit with a `reservation` can then change while work
runs through `read_budget_amount`, `set_budget_amount`, and `clear_budget_amount`, keyed by
the limit's name (`app-month` for `scope="app"` and a calendar month window). Every worker
sharing the ledger reads the stored amount on its next check and inside its next
reservation transaction, without polling or a restart; an updated price book keeps the
stored cap, and `expected_revision` prevents two operators from overwriting each other:

```python
from decimal import Decimal
from fastapi import Depends, FastAPI, HTTPException

from cayu import CayuApp
from cayu.budgets import (
    BudgetAmountConflict,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetWindow,
)

app = CayuApp(
    budget_application="orders",
    budget_policy=BudgetPolicy(
        limits=(
            BudgetLimit.usd(
                50,
                scope="app",
                window=BudgetWindow.calendar(period="month"),
                reservation=BudgetReservation(max_input_tokens=200_000, max_output_tokens=32_000),
            ),
        )
    ),
    # Pass a shared SQLiteBudgetLedger or PostgresBudgetLedger across workers.
)

web = FastAPI()

@web.put("/admin/budget/app-month")
async def update_monthly_cap(
    amount: str,
    expected_revision: int,
    operator: str = Depends(require_admin),  # your operator auth dependency
) -> dict[str, object]:
    try:
        updated = await app.set_budget_amount(
            "app-month",
            Decimal(amount),
            expected_revision=expected_revision,
            set_by=operator,
        )
    except BudgetAmountConflict as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": str(exc),
                "current_amount": str(exc.current.amount),
                "current_revision": exc.current.revision,
            },
        ) from None
    return {
        "amount": str(updated.amount),
        "code_amount": str(updated.code_amount),
        "revision": updated.revision,
        "set_by": updated.set_by,
    }
```

Protect any route that changes a budget behind operator authentication, and take `set_by`
from the authenticated principal rather than from a request parameter.
Read the current state with `await app.read_budget_amount("app-month")` (revision `0`
before any write) and restore the code default with
`await app.clear_budget_amount("app-month", expected_revision=..., set_by=...)`. From a
shell against the project's application:

```sh
cayu budget list
cayu budget set app-month 25 --expected-revision 0 --as ada
cayu budget clear app-month --expected-revision 1 --as ada
```

Without `--expected-revision`, `set` and `clear` show the current amount and ask in an
interactive terminal; without a terminal, `--expected-revision` is required. When Cayu
Cloud manages the application's settings (`managed_settings`), Cloud owns the amount,
`budget_application` is ignored, and these calls are refused.

To see what a shared budget has spent and still holds, ask the ledger, not its tables:
`await app.budget_ledger.total_reservations(scope="causal", key=budget_id)` gives the
settled, reserved and expired amounts of each limit under the key, and
`list_reservations(...)` pages through the reservations, by agent or status.

A call your code makes through a provider's own SDK spends the same money. Charge
it to the same budgets with `BudgetCharges`: reserve its worst case before you send
it, then settle what the provider reported:

```python
from cayu.budgets import BudgetCharges, BudgetReservation, normalize_usage_metrics

charges = BudgetCharges(app)
charge = await charges.reserve(
    session_id,
    "probe-42",
    provider_name="openai",
    model="gpt-6-luna",
    allowance=BudgetReservation(max_input_tokens=20_000, max_output_tokens=2_000),
)
response = await send_request()  # with the same output cap as the allowance
usage = normalize_usage_metrics(
    provider_name="openai",
    model="gpt-6-luna",
    raw_usage=response.usage.model_dump(),  # a dict, not the SDK's own object
)
if usage is None:  # the usage can't be read, so the whole allowance is charged
    await charges.abandon(session_id, charge.id, reason="unreadable usage")
else:
    await charges.settle(session_id, charge.id, usage)
```

- The charge meets the limits a model step of the session meets: the app's
  `BudgetPolicy`, and any cap the host holds on the session. As for a model step, a
  limit with a `reservation` holds the charge in the ledger, and is a hard cap across
  processes that share it; a limit without one, such as a managed ceiling, is checked
  before the call. `reserve` raises `BudgetChargeRefused` when a limit was reached, has
  no room or can't price the call. A run's own `session` and `run` limits count the
  charge once it is settled.
- `max_web_search_calls` holds the provider's hosted searches, at the book's search
  price. Use the bound the request sets. If the provider takes none, pass
  `unbounded_web_search=True`: only limits with `allow_unpriced=True` admit it.
- A charge is one request. If the model's price has a fee per request, turn off the SDK's
  own retries and reserve each attempt as its own charge: a repeat the SDK makes by itself
  is not held.
- The amount stays held until you end the charge: `settle` with its usage, `abandon`
  when the request may have run and its usage is lost (the whole allowance is
  charged), or `release` when it was never sent. The first outcome recorded stands.
- After a crash, `recover(session_id)` finishes every recorded outcome and returns the
  charges that have none. Every call can be repeated. `reserve` for an id that exists
  returns it with `replayed=True`, so you know an earlier attempt may have sent the
  request.
- A charge settles by the limits and prices it was admitted under, whatever changed
  since. It is an auxiliary attempt on the session, in its cost and usage. Its searches
  are priced everywhere, but usage totals count only searches a Cayu provider ran.

Price a model call Cayu didn't run, such as a direct provider call or usage
another service reports, with the same book rather than a price table of your
own:

```python
from datetime import UTC, datetime

from cayu.budgets import UsageMetrics, default_price_book, estimate_model_step_cost


def price_call(provider, model, input_tokens, output_tokens):
    estimate = estimate_model_step_cost(
        metrics=UsageMetrics(
            provider_name=provider, model=model, input_tokens=input_tokens,
            output_tokens=output_tokens, total_tokens=input_tokens + output_tokens,
        ),
        pricing=default_price_book(),
        effective_on=datetime.now(UTC).date(),
    )
    return estimate.total_cost if estimate.priced else None  # Unpriced is not zero.
```

`estimate_model_step_cost` prices one step's `UsageMetrics` (cache and
reasoning counters included) at the price in effect on `effective_on`, in the
book's currency. A model the book doesn't price comes back with `priced=False`
and an `unpriced_reason`. For sessions Cayu ran, read `get_session_cost` instead
of pricing their events again.

## observability

`cayu inspect` and `cayu check` are structural and credential-free. The console
and dashboard inspect durable state; logging and OpenTelemetry sinks observe
events. Read `tool.exposure.recorded` for content-minimized model-step capability
projection and `request.footprint.recorded` for final-request shape and typed
proof availability. Both may include the application-selected public non-secret
tool-exposure profile label; do not treat local estimates or fingerprints as
billing, exact provider-wire evidence, or proof about hidden provider prompts.
Do not confuse successful export with live provider, network, sandbox, or
deployment verification.

## server

The server extra provides an HTTP API and the Developer dashboard over the same application and
durable stores. A generated project's `cayu[otel,postgres,server]` dependency installs it; for
trusted local inspection run `uv run cayu serve --dev` and open
`http://127.0.0.1:8000/cayu/`. Without `--dev`, `cayu serve` requires the
`[tool.cayu.serve].auth` target; generated agent and coding projects set it to
`cayu.server.environment_auth:OPERATOR_BASIC_AUTH`, which reads
`CAYU_OPERATOR_USERNAME` and `CAYU_OPERATOR_PASSWORD` at startup and refuses to
start without them; `OPERATOR_ONLY_AUTH` in the same module is the same login without
Developer dashboard access for people a sign-in proxy signs in as members, for an
application whose own users sign in through that proxy (the b2b preset uses it) (on Cayu Cloud, `cayu cloud service credentials --application
APP` shows them). The target may be any request-to-`AuthContext` dependency, such
as `BasicAuth.from_environment(...)` with other variables or, with
`cayu[oidc]`, `OidcBearerAuth.from_environment()` for bearer tokens from your
identity provider; it guards access to the Developer dashboard,
not end-user product login, which belongs in the service preset's
`AuthenticatedProductAccess`. A project served by its factory can add its own routes
with `[tool.cayu.serve] routers = ["module:function"]`: `cayu serve` calls each function
with the app and `development=` (whether `--dev` is set) and serves the
`fastapi.APIRouter` it returns next to Cayu's routes. Those routes authenticate their own
callers, since the Developer dashboard's target doesn't cover them. A function that also
takes `auth` gets the auth dependency `cayu serve` resolved (`--auth` over
`[tool.cayu.serve].auth`, or `None` under `--dev`), adapted as for Cayu's routes so
`Depends(auth)` gives an `AuthContext` and follows the same `--auth` as `/api`;
functions without it get only the app and `development=`. For routes whose people are
the Agent's operators, `cayu.server.operator_sign_in.operator_person_dependency(auth,
development=development)` gives the signed-in person with Cayu Cloud's roles (`cayu
guide app-ui`); `Depends(auth)` alone also applies the Developer dashboard's route rule,
which refuses a `member` outside Cayu's own read and decision routes. Each route must start
with a fixed path segment that isn't one of Cayu's own (such as `/api` or `/cayu`), so a
parameter or catch-all can't answer for Cayu's paths; the b2b preset serves its API under
`/app` this way. A project with its own pages serves their build at `/` with
`[tool.cayu.serve] ui = "web/static"`: every `GET` that no route answers gets a file of
that directory (files under `assets/` cached for a year) or its `index.html`, so a page
the app routes in the browser opens on a reload or a link. Paths under Cayu's prefixes,
the project's own (`/app`) and `/.cayu` (Cayu Cloud's router) are never the page: an
unknown one is still a 404, as is a missing file under `assets/`. `cayu check` reports a
`ui` directory that is missing, has no `index.html`, or holds a file or folder named like
one of those prefixes; `cayu serve` refuses to start with one. An application that builds
its own server calls `cayu.server.serve_web_app(server, directory)` last, after
its other routes. Use `mount_cayu(..., path="/cayu")` when an
existing FastAPI product owns the host server; that mount requires
`AuthenticatedAccess(...)` on any public listener. Do not substitute client-IP
or forwarded-header checks for authentication. Put authentication/authorization
at the application boundary, run schema migration explicitly, and separate API
processes from task workers. Test the app factory and auth boundary before
deployment.
`OidcBearerAuth` from `cayu[oidc]` verifies JWT bearer tokens from an OpenID
Connect provider (Cognito, Auth0, Okta, Entra ID, Google, Workday) for either
Developer dashboard access or, through `product_dependency()`, product access. It does not
provide browser sign-in. `ProxyIdentityAuth` trusts a sign-in proxy that does
(Cayu Cloud's router): it verifies the signed `X-Cayu-Identity` header the proxy
adds, refuses an invalid one with 401, and sends requests without it to a
fallback such as the Developer dashboard login. `environment_auth:OPERATOR_BASIC_AUTH` turns
it on when `CAYU_PROXY_IDENTITY_ISSUER`, `CAYU_PROXY_IDENTITY_AUDIENCE` and
`CAYU_PROXY_IDENTITY_JWKS_URL` are set; on the Developer dashboard a `member` may only
read and decide. To see that path locally, run `uv run cayu serve --identity-proxy
--as alice`: it serves with the project's real auth (never with `--dev`, and only on
loopback), signs each request in as a chosen person with a key held in the process,
and serves a person picker at `/.cayu/sign-in`. `X-Cayu-Dev-Person: alice` or
`X-Cayu-Dev-Person: sub=bob&org=acme&role=developer` picks the person for one request.
`create_resource_router(..., inbox=True)` gives an application's own users their
inbox (the approvals and questions of sessions they may continue) without opening
`/api`, and `[tool.cayu.serve] inbox_access = "cayu.server.inbox:resource_access_rule"`
applies the same rule on `/api`; `cayu inbox list --as alice` shows what alice sees.
`[tool.cayu.serve.identity_proxy]` lists the people and the default, and
`cayu.server.development_identity.DevelopmentIdentityProxy` mints the same tokens in
tests.
`BearerTokenAuth` checks a bearer token you issued to a machine against its SHA-256 digest, for
your own routes; as the server's auth target it is a full operator login, not a read-only one.

## advanced-runtime

Advanced authority, isolation, caching, speculation, and recovery strategies
compose only when their evidence boundaries are explicit. Preserve stable
operation identity, fail closed on unknown policy coverage, and verify live
capabilities separately from a structural manifest.

## Human-attention notifications

Use `cayu guide human-attention` for the canonical EventSink, pending-action,
durable destination, and restart-reconciliation integration.

The implicit-budget warning requires storage schema revision 139. Migrate the
database before upgrading existing applications; older binaries refuse the
new revision rather than misreading retry-key provenance.
