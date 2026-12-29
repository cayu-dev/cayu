# Cayu application anatomy

Build your domain-specific harness with Cayu's Python framework: compose model
providers, context, tools, policies, memory and verification. Its integrated
runtime executes the resulting agent and coordinates its durable state.

A Cayu application has one explicit boot contract: a project declares an
application factory, and every process calls that factory to construct its own
application graph. The Python object is process-local. Configured durable stores
are the coordination boundary between processes.

## Project and factory

A **Cayu project** is a directory rooted by project configuration that declares a
synchronous application factory:

```toml
[tool.cayu]
factory = "app:build_app"
```

The target is a synchronous callable that accepts a zero-argument call and
returns a fresh `CayuApp`:

```python
from cayu import CayuApp


def build_app() -> CayuApp:
    app = CayuApp()
    # Register this process's providers, environments, tools, and agents.
    return app
```

Optional dependency-injection arguments are useful public test seams, provided a
normal `build_app()` call remains valid. Importing the project module must not
call the factory, connect to external services, run migrations, start background
activity, or invoke models or tools.

## Process-scoped application graph

Each factory call returns a distinct, process-scoped `CayuApp`. The app is not a
runtime singleton, global registry, or durable coordination mechanism. A
console, server integration, worker integration, script, and test each construct
their own graph, even when all of them point at the same storage configuration.

Configured session, task, knowledge, artifact, watcher, budget, and other durable
stores carry shared state across processes. In-memory stores and Python object
identity do not. Registration and live resource ownership remain local to the
process that constructed the app.

One app can serve many requests. Do not build a new app per request to give
each one its own workspace: register an environment factory such as
`LocalWorkspaceEnvironmentFactory`, which attaches each request to its own
prepared directory. See
`cayu guide docs/environment-factories#per-request-local-workspaces`.

Sessions stay in the session store until something deletes them, so a
long-running app calls `await app.delete_session(session_id)` once a session
has completed or failed.
It runs the same closure as `DELETE /api/sessions/{id}` and raises `ValueError`
for a session that can still run or resume. With `InMemorySessionStore` this
keeps memory bounded. See
`cayu guide docs/environment-factories#dropping-finished-sessions-from-a-shared-app`.

## Resume versus anatomical succession

Reconstructing an app and calling `resume(...)` keeps the same durable session.
The current application graph supplies the registered tools and policies, but
the session's existing transcript remains authoritative—including its original
system prompt. Changing `AgentSpec.system_prompt` does not silently rewrite that
history.

Upgrading the Cayu package changes only the session's `runtime` profile
component. Without an `ExecutionProfilePolicy`, the next `resume` of an existing
session adopts the new runtime and records a `session.execution_profile.decided`
event attributed to `cayu:runtime-upgrade-adoption`, so in-progress
conversations continue after an upgrade. Any other change still needs explicit
adoption. A configured policy decides runtime-only changes instead; one that
returns `ExecutionProfilePolicyAction.REJECT` keeps sessions on the build that
started them.

A turn that was mid-invocation when its process stopped is closed by the next
message under the new build: a lost model call is settled from its durable
record with an unknown outcome and its reservations charged in full, and a lost
`NONE` or `IDEMPOTENT` tool call gets the unknown-outcome result. A different
build never re-runs a call the previous build started. An `EXTERNAL` call keeps
its explicit reconciliation, which continues the original invocation and so
needs the build that started it, or an operator decision through a recovery
plan.

When a new agent body must inherit conversation history but install its current
prompt anatomy, create an explicit descendant instead:

```python
from cayu.execution_profiles import ExecutionProfileAdoptionIntent
from cayu.sessions import ForkExecutionProfileSelection, ForkSessionRequest, ForkSystemPromptPolicy
from cayu.approvals import ResolutionActor, ResolutionActorSource

events = [
    event
    async for event in app.fork_session(
        ForkSessionRequest(
            source_session_id="agent-v1-session",
            session_id="agent-v2-session",
            agent_name="agent-v2",
            copy_checkpoint=False,
            system_prompt_policy=ForkSystemPromptPolicy.CURRENT_AGENT,
            execution_profile_selection=ForkExecutionProfileSelection.CURRENT_CHILD,
            profile_adoption=ExecutionProfileAdoptionIntent(
                idempotency_key="agent-v2-session-profile",
                reason="Install the registered agent-v2 specialist execution profile.",
                requested_by=ResolutionActor(
                    subject="release-operator",
                    source=ResolutionActorSource.REQUEST,
                ),
            ),
        )
    )
]
```

This opt-in fork renders the current registered specialist prompt and current
workspace instructions, atomically replaces inherited system messages, and
preserves the selected non-system history. It records a durable
`PromptAnatomyTransitionReceipt` containing source/child prompt SHA-256 digests
and transition identities, plus source/child model identities and the successful
portability check, never prompt text. Before descendant creation the source
checkpoint records a durable transition intent, so a process restart can
continue the exact request. The source transcript stays unchanged. Exact
retries reuse the caller-selected destination ID when supplied; otherwise Cayu
derives one opaque parent-and-request-scoped ID. Both forms converge on the same
descendant and receipt.

Selecting `CURRENT_CHILD` is an explicit execution-profile adoption request.
The application's `ExecutionProfilePolicy` must authorize the current
registration's decision-bearing authority before the child is created, including
environment, hooks, tool policy, runner, credential, network, and external-effect
authority that is not part of the structural profile fingerprint. A provider
change always projects and preflights the complete portable transcript, even when
the model name is unchanged. Omitting `execution_profile_selection` instead
inherits the parent's effective durable profile and does not consult mutable
current registrations to choose a different child baseline.

Prompt succession currently requires `copy_checkpoint=False` and a concrete
registered environment. This is deliberate: a checkpoint or an unmaterialized
environment factory can contain body-specific execution state that the runtime
cannot prove compatible with the new prompt anatomy. Ordinary forks continue to
inherit the source prompt by default.

For a body upgrade that hopes to keep the exact session ID, compare the
persisted transcript's `system_prompt_messages_sha256(...)` with
`await app.current_prompt_anatomy_sha256(...)`. Only an equal digest proves the
new application graph would install the same prompt anatomy; otherwise fork.

## Application lifecycle boundaries

Keep these five responsibilities conceptually separate so a host makes its
operational effects explicit:

| Boundary | Meaning | What it does not imply |
| --- | --- | --- |
| Application construction | Call the factory and compose the process-local graph. | Active work has started or another process shares the app object. |
| Resource acquisition | Open or attach owned database, network, sandbox, or host resources. | Schemas are migrated or active services are running. |
| Administrative initialization | Explicitly perform migrations, recovery selection, seeding, or maintenance. | A long-running service owns the process. |
| Active-service startup | Explicitly start a server lifespan, worker loop, watcher, scheduler, or other active integration. | Other processes share this app object or its lifecycle. |
| Shutdown | `await app.aclose()` refuses new execution, waits for operations in flight, and drains this app's subsystems under one deadline. | Caller-supplied stores or providers are closed, or other processes have stopped. |

Construction and resource acquisition have no general protocol, so a configured
component can perform more than one responsibility in its constructor. In the
generated local project, for example, SQLite store constructors open their files
and ensure their schemas, while PostgreSQL stores connect lazily and only validate
the schema that `cayu storage migrate` applied; `cayu console`, `cayu inspect`, and
`cayu check` call the factory and therefore exercise that configured behavior. Keep module imports
inert, keep constructor effects bounded and documented, and leave active-service
startup and cleanup under the explicit host or process entrypoint that owns them.

Shutdown is one call. The host that built the app closes it, and hands over any
resources it wants closed with it:

```python
from contextlib import aclosing
from pathlib import Path

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.providers import ModelProvider
from cayu.storage import configured_database_url, open_application_stores


async def main(provider: ModelProvider) -> None:
    stores = open_application_stores(
        configured_database_url(), sqlite_path=Path("state/app.sqlite3").resolve()
    )
    # The app closes the provider and then the stores, but only after every
    # subsystem settled.
    app = CayuApp(
        session_store=stores.session_store,
        task_store=stores.task_store,
        owned_resources=(stores, provider),
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="your-model"))
    async with app:
        request = RunRequest(agent_name="assistant", messages=[Message.text("user", "Hi")])
        async with aclosing(app.run(request)) as events:
            async for event in events:
                print(event.type)
    outcome = app.shutdown_outcome
    if outcome is not None and not outcome.settled:
        print(f"shutdown {outcome.status}; stores kept open, retry app.aclose()")
```

`async with app:` calls `aclose()` on exit. `aclosing(...)` closes a stream you
stop reading early, so shutdown does not wait for it. The app closes
`owned_resources` in reverse order, each through its async `close()` or, as
model providers do, `aclose()`. Without `owned_resources`, close your own stores
and providers only once `app.shutdown_outcome.settled` is true. Do not
nest the app inside `async with stores:`, which closes them unconditionally. The
order, deadline, and outcome are specified in the runtime contracts.

## Process roles

| Role | Application ownership | Shared state | Automatic active services |
| --- | --- | --- | --- |
| One-off script | Calls the factory for its process. | Configured durable stores. | Only behavior explicitly invoked by the script. |
| Interactive console | Calls the factory once for the console process. | Configured durable stores. | None. |
| Server integration | Calls the factory for the server process. | Configured durable stores. | Only lifecycle behavior explicitly owned by the server integration. |
| Worker integration | Calls the factory for the worker process. | Configured durable stores. | Only worker behavior explicitly started by that process. |
| Test | Calls the factory for the test or fixture scope. | Test-selected stores. | None unless the test starts it. |

`cayu console`, `cayu inspect`, and `cayu check` use the declared factory for
operator workflows. `cayu serve` and `cayu worker` are shipped process-role
adapters that construct the same application through its declared factory.
One-off scripts should call that factory directly and own the lifecycle of any
active services they start; Cayu does not ship a `cayu script` command.

## Durable data

Generated projects build their session, task, and knowledge stores with
`open_application_stores(configured_database_url(), sqlite_path=...)` in
`configuration/storage.py`. The same code runs locally and in a deployment:

| Variable | Effect |
| --- | --- |
| `CAYU_DATABASE_URL` | `postgres://` or `postgresql://` selects PostgreSQL; an absolute `sqlite:///` URL selects that file. Unset selects SQLite at the project's absolute `sqlite_path` (`data/cayu.db`). |
| `CAYU_DATABASE_POOL_MAX` | Maximum connections in the one pool the PostgreSQL stores share (default 5). The Evals store that `cayu serve` and `cayu check` open uses its own pool of the same size. |
| `CAYU_DATABASE_DIRECT_URL` | Optional direct server address for the one task-admission `LISTEN` connection, kept outside the pool. Set it when `CAYU_DATABASE_URL` points at a transaction-pooling proxy such as PgBouncer, where `LISTEN` does not work. |
| `CAYU_REQUIRE_POSTGRES` | `1` makes every Cayu SQLite store raise at construction, so a deployment missing `CAYU_DATABASE_URL` fails at startup instead of writing local files. |

One PostgreSQL-backed application process opens at most `CAYU_DATABASE_POOL_MAX`
pooled connections plus the listener, and the Evals store's pool when a Cayu
command serves the project. Cayu CLI commands resolve `CAYU_DATABASE_URL` before
`[tool.cayu.session_store]`, so they inspect the same database the app uses.
The database keeps every session until something removes it: storage retention
is off by default, so schedule a policy with `run_storage_retention_worker` (a
`cayu worker` entrypoint) or `cayu storage prune --apply`. `cayu serve` logs a
warning at startup when the session store has grown past 1 GiB or 30 days with
no retention run in the last week. See `cayu guide docs/storage-retention`.

Keep application-owned durable records in the configured database. Application
tables may share it with their own table prefix; Cayu reserves `cayu_` for its
tables, so an application's own tables never collide with them. `data/` locally
and `/data` in a deployment hold files such as artifacts, uploads, and fixtures. Do not open SQLite files there for durable
application state: a deployment's `/data` may be a network filesystem, where
SQLite is slow and its WAL mode is unsupported. Deployments of applications with
automatic memory need `CAYU_MEMORY_EVIDENCE_KEY`, because the local
`data/memory-evidence.key` is git-ignored and never reaches a deployment. Cayu Cloud
sets it for each deployed Agent; any other deployment must set it to a stable secret.

### Where artifacts live

A generated project with the `artifacts` capability keeps them in a
`LocalArtifactStore`, whose folder depends on the host:

| Host | Agent and B2B presets | Coding preset |
| --- | --- | --- |
| `CAYU_DATA_VOLUME` is unset (a laptop, CI) | `data/artifacts` in the project | `.cayu/runtime/artifacts` in the project |
| `CAYU_DATA_VOLUME` names a persistent directory | `artifacts` in that directory | `.cayu/runtime/artifacts` in that directory |

Cayu Cloud sets `CAYU_DATA_VOLUME` to `/data` in the web process, the worker and
every schedule run, so they read the same artifacts and a deploy keeps them;
`cayu cloud data ls --application NAME artifacts` lists the files (for the coding
preset, `.cayu/runtime/artifacts`). Without a data volume a deployment's
artifacts stay inside its image's project folder: the next deploy starts without
them, and separate containers don't see each other's. The choice is
`configured_data_volume()` in `configuration/settings.py`, read when the app is
built. A volume the process can't write to fails the build of the app; it never
falls back to the project folder, where the next deploy would lose the files. Pass `build_app(artifact_store=...)` a store of your own, such as
`S3ArtifactStore`, to keep them elsewhere.

Sharing the folder does not share its locks. `LocalArtifactStore` orders
publication, pins, deletion and session closure only between processes on one
machine. When separate containers publish artifacts or delete sessions at the same
time, use a store whose exclusion spans them; `cayu check --deploy` names the case
(`cayu guide diagnostics#local-artifact-store-across-machines`).

## What the application database should not copy

Cayu already records how approvals, tasks, steps, deliveries, knowledge reviews
and model calls went. An application column that copies one of them is a second
record, and the two disagree whenever a worker dies between their writes: the
effect happened and Cayu recorded it, while the row still says `pending`, so a
retry has to guess. Before adding such a column, ask: if the worker dies after
the effect and before the next database write, which Cayu record says what
happened? When there is one, read it instead.

| Don't copy | Read instead |
| --- | --- |
| An approval's outcome | `app.read_tool_call_proposal(session_id)` for a proposed call; the session's `tool.call.approved` and `tool.call.approval_denied` events, which an `EventWatcher` reacts to; `app.get_human_attention_state(reference)` for one pending action |
| Task or run status | `app.task_store.load_task(task_id)` (`status`, `result`, `error`, `restart_history`); `app.session_store.load(session_id)` for a session's `status`; `run_once(app, request)` for a finished session's outcome |
| A step's result | `task_steps(step_store, task)`: `run(name, fn)` and `load(name)` |
| Delivery state, such as sending or sent | the result (`steps.load(name)`) and claim (`steps.claim(name)`) of `steps.act_once(...)`; the marker `comment_once` or `file_issue_once` wrote; a tool call's terminal event and its receipt. `app.inspect_tool_effect(...)` names an uncertain call for reconciliation; it does not say how the call went |
| A knowledge entry's review status | the entry's `status` (`pending`, `active`, `archived`) from `store.get_entry(entry_id)` or `store.list_entries(KnowledgeListQuery(statuses=[...]))` |
| Spend and token counts | `app.get_session_usage(session_id)`, `app.get_session_cost(session_id, pricing)` and `app.get_sessions_cost(query, pricing)` |
| A table of a job's session ids | label each session with the job (`RunRequest(labels={"job": job_id})`), query with `app.session_store.list_sessions(SessionQuery(labels={"job": job_id}))`, and delete with `delete_sessions` (`cayu guide references#host-started-helpers`) |
| A schedule's next run time, its last run, or its run history | `app.task_store.load_task_series(series_id)` of a `TaskSeries` for the timetable (`series`), whether it is `paused` and the occurrence queued next (`next_task_id`); and the occurrences' own tasks for what ran, listed with `cayu task list --metadata cayu_series_id=SERIES_ID` |

For a recurring `TaskSeries`, the transaction that ends an occurrence queues
the next one, so no loop or column has to keep the two in step; see
`cayu guide long-running#recurring-work-on-a-schedule`.

Keep in the application database what only the application knows: its own
records (orders, customers, choices a person made) and the ids that link them
to Cayu's records. A link names a record without saying how the work went, so
it can't go stale. Derive the id from the application's own key, such as
`task_id=f"order-{order_id}"`, and the link needs no column either.
`cayu guide lost-worker` shows these records carrying a rerun.

An outcome that has to outlive its session is the exception, because Cayu's record goes when
the session is deleted. Copy it before that, as "Keep an outcome after its session" in
`cayu guide long-running` shows.

## Console contract

`cayu console` constructs one console-local app and binds it as `app`. That name
is not a runtime registry or singleton. Opening the console does not start a
server lifespan, recovery, workers, watchers, schedulers, sessions, models, or
tools. Operations requested interactively may affect the same durable backends
used by other processes.

File-backed Cayu SQLite stores use WAL and a busy timeout, but SQLite remains
single-writer. Another process can still contend with a console write and raise
`database is locked`. Prefer a deployment-appropriate shared store such as
PostgreSQL when multiple active processes need sustained write concurrency.

## Dependency boundary

Generated production dependencies use `cayu[otel,postgres,server]`, so any project can
switch to PostgreSQL through `CAYU_DATABASE_URL`, run `cayu serve` in its
deployment, and export traces and counts over OTLP once `OTEL_EXPORTER_OTLP_ENDPOINT`
names a collector (`configuration/runtime.py` builds
`OpenTelemetryEventSink.from_environment()`). Non-service presets also set `[tool.cayu.serve].auth` to
`cayu.server.environment_auth:OPERATOR_BASIC_AUTH`, so a deployed `cayu serve`
authenticates operators with `CAYU_OPERATOR_USERNAME` and `CAYU_OPERATOR_PASSWORD`
and refuses to start without them. Interactive console support
is an explicit development extra such as `cayu[console]`; a production process
does not need to install REPL tooling merely because the project declares a
factory.

## Settings a person changes without a deploy

Declare the application's own settings with `ManagedSetting` instead of keeping
a settings table. The code's value is the default; on Cayu Cloud a person sets a
value from the portal, the API or the `cayu cloud` CLI, and it overrides the
default:

```python
from cayu.managed_settings import ManagedSetting


def declare_order_settings(app):
    app.declare_settings([
        ManagedSetting(key="sync_on_start", type="bool", label="Sync the catalog at startup",
                       default=True, applies="restart"),
        ManagedSetting(key="reply_tone", type="enum", label="Reply tone", default="plain",
                       choices=[{"value": "plain", "label": "Plain"},
                                {"value": "friendly", "label": "Friendly"}]),
        ManagedSetting(key="paused", type="bool", label="Pause new orders", default=False,
                       applies="live", env="ORDERS_PAUSED"),
    ])
```

Read a value with `app.managed_setting_value("app.paused")`, and where it came
from with `app.read_managed_setting(key)`: Cloud's value, then the `env`
variable's, then the default. `applies` says when a change takes effect:

- `restart`: read when the application is built; Cloud republishes the service
  when one changes.
- `next_session` (the default): read it when a session starts. The readers
  above return the latest value, not the one a session started with, so save
  the value with the session when it has to survive a pause and resume.
- `live`: read whenever the code asks. Use it only for a value that is safe to
  change while a session runs.

Agents, providers and environment factories declare theirs with `settings=` when
they are registered. Do not keep a settings table or a config file the
application reloads; the declaration and Cloud's value are the record. See
`cayu guide docs/managed-settings`.

### Hide a tool with a setting

When a setting turns an agent's tool off for a session, pass
`RunRequest(tool_capability_ceiling=ToolCapabilityCeiling(...))` instead of
registering a second agent or denying calls after the model asks for them:

```python
from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    RunRequest,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.managed_settings import ManagedSetting
from cayu.runtime import ExecutionProfileBehaviorIdentity, RequireFinalTool
from cayu.tools import ToolCapabilityCeiling


class RecordReview(Tool):
    spec = ToolSpec(
        name="record_review",
        description="Record the final review decision.",
        input_schema={
            "type": "object",
            "properties": {"decision": {"type": "string"}},
            "required": ["decision"],
        },
        effect=ToolEffect.IDEMPOTENT,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="record_review",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx, args):
        return ToolResult(content=f"Recorded decision: {args['decision']}")


class SendQuestion(Tool):
    spec = ToolSpec(
        name="send_question",
        description="Ask the requester one clarifying question before recording a review.",
        input_schema={
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
        effect=ToolEffect.IDEMPOTENT,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="send_question",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx, args):
        return ToolResult(content=f"Sent question: {args['question']}")


def register_reviewer(app: CayuApp) -> None:
    app.declare_settings(
        [
            ManagedSetting(
                key="questions",
                type="bool",
                label="Allow clarifying questions",
                default=True,
                applies="next_session",
                env="REVIEW_QUESTIONS",
            ),
        ]
    )
    app.register_agent(
        AgentSpec(
            name="reviewer",
            model="your-model",
            system_prompt="Review the submission and record your decision with record_review.",
        ),
        tools=[RecordReview(), SendQuestion()],
    )


def review_request(app: CayuApp, submission: str) -> RunRequest:
    allow_questions = app.managed_setting_value("app.questions")
    ceiling = None if allow_questions else ToolCapabilityCeiling(tool_names=("record_review",))
    final_tools = ("record_review", "send_question") if allow_questions else ("record_review",)
    return RunRequest(
        agent_name="reviewer",
        messages=[Message.text("user", submission)],
        tool_capability_ceiling=ceiling,
        loop_policies=(RequireFinalTool(final_tools),),
    )
```

Read the setting when the session starts and pass
`ToolCapabilityCeiling(tool_names=...)` with the permitted tool names, or `None`
when nothing is hidden. The ceiling lists what is allowed, not what is excluded,
so a tool registered later stays hidden until it is added to that list. Cayu
stores the ceiling with the session; a later `ResumeRequest` can narrow it, but
never widen it.

Keep instructions about an optional tool in that tool's own `description` or in
the run's first message, rather than in `AgentSpec.system_prompt`, so one
registered agent serves both modes without describing a tool the model cannot
see. Register a second agent instead when the two modes really are different
agents with different roles, models or prompts.

When `RequireFinalTool` (from `cayu.runtime`) lists several tools, pass the run
one that omits any hidden tool: its reminder names every tool on the list, so
leaving a hidden tool in it would ask the model to call a tool it was never
offered.

Hiding a tool and asking a person before a call are different controls. Use a
capability ceiling when the session must not offer the tool at all; use an
approval policy when the model should still propose calls for a person to
approve or deny (`cayu guide long-running#approval-before-a-side-effect`).

## Usage and cost

Read token usage and cost from Cayu instead of computing them in the
application. In Python, call `await app.get_session_usage(session_id)` and
`await app.get_session_cost(session_id, pricing)`. Over HTTP, use
`GET /api/sessions/{session_id}/usage`, `GET /api/sessions?include=usage` for a
page of sessions, and `POST /api/sessions/{session_id}/cost`; `GET /api/contract`
lists these paths under `accounting`. Usage reads are incremental in every
built-in session store, and the HTTP usage endpoint supports `ETag` and
`If-None-Match`, so a UI can poll it cheaply.

Do not fold raw `model.completed` events to compute tokens or cost. That misses
cache counters, auxiliary provider attempts, hosted-tool usage, and price-book
rules, and it rereads the whole event history on every refresh.

For every session an `EventQuery` selects, such as all sessions with one label,
`await app.get_sessions_cost(query, pricing)` prices them in one snapshot:
`totals` for the set and `session_totals` for each session, with counters for
steps that had no usage or no price.

## Anti-patterns

Avoid these shapes:

- a module-global `CayuApp` used as shared application state;
- calling `build_app()` during module import;
- starting migrations, recovery, workers, watchers, schedulers, models, or tools
  as an import side effect;
- summing `model.completed` event payloads to show tokens or cost; and
- treating the console-local `app` binding as a runtime-wide registry.

## Verify the contract

For a generated project, verify the public boundary rather than exact prose:

```bash
cayu inspect --json
cayu check --fail-on warning --json
pytest
```

Project tests should prove that importing `app.py` does not construct the app,
two factory calls return distinct `CayuApp` objects, and `[tool.cayu].factory`
resolves to that callable. These checks prove structure and deterministic runtime
behavior; they do not claim live provider, environment, or service verification.
Use `cayu guide applications` for the generated placement convention,
normalized plan, generator compatibility, and declared-layout diagnostics.
Use `cayu guide app-ui` ([source](app-ui.md)) before building a browser UI
over sessions: it covers the served `client.js`, polling rules, read-only GET
handlers, and the idle-tab budget for the server integration role.
