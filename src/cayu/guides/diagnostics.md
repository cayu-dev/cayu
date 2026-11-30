# Cayu project diagnostics

`cayu check` renders these stable findings from the public application manifest.
Run the correction, then rerun `cayu inspect --json` and `cayu check --json`.
Three sections cover runtime behavior instead of check findings:
[execution-profile-mismatch](#execution-profile-mismatch) explains the error a
resumed session raises after the agent's code changed, and
[request-cost](#request-cost) covers what a running server spends on each HTTP
route and how to check it. [system](#system) shows the running agent's declared deployment kind and setup.

## scaffold-import-removed

`SCAFFOLD_IMPORT_REMOVED` identifies an outdated `from cayu import ...` or
`from cayu.runtime import ...` statement in a declared project or an explicitly
imported local helper. The finding includes the source line and replacement
import, preserving any local alias. Update every reported import, then rerun
`cayu check --json`. Cayu does not import the application while these findings
remain, including when a tag filter would otherwise hide them.

Installed packages also report replacement imports when a removed name is
accessed directly. These known removed routes raise `ImportError`; unknown
attributes retain `AttributeError`. No removed route loads its former object.

## memory-evidence-key-unset

`MEMORY_EVIDENCE_KEY_UNSET` is informational: `CAYU_MEMORY_EVIDENCE_KEY` is unset
and `data/memory-evidence.key` doesn't exist, so `cayu check` or `cayu inspect`
built the application with a throwaway memory evidence key. Describing the app
and reading its task store derive no evidence, so these commands don't need the
real key. `cayu check --json` lists the finding with its other diagnostics.
`cayu inspect --json` adds a `diagnostics` list holding it to its output, also
with `--retry-key` and `--fenced-tasks`, and `cayu inspect --table` prints it as
a note on stderr. Commands that run the Agent store memory evidence and need a
real, stable key; `cayu eval run` lends one only to a fresh local store, as
`memory-evidence-key-required` below describes. `cayu new` creates the file,
but it is git-ignored, so a fresh checkout such as a CI job has none. The root
`conftest.py` of a project made by `cayu new` then gives the tests a throwaway
key for the pytest run. In a project without that conftest, tests that build the
app fail there with "automatic memory requires CAYU_MEMORY_EVIDENCE_KEY"; set
`CAYU_MEMORY_EVIDENCE_KEY` in CI to a throwaway value of at least 32 bytes
before the tests, for example the output of
`python -c 'import secrets; print(secrets.token_urlsafe(48))'`. Under
`cayu check --deploy` the finding also says a deployment needs its own stable
key: Cayu Cloud sets it for a deployed Agent; elsewhere, store one as a secret.

## memory-evidence-key-required

`cayu eval run` runs the Agent, and with automatic memory it writes recall
evidence fingerprinted with the memory evidence key into the project's store:
the database `CAYU_DATABASE_URL` names, or else `data/cayu.db`, the same one the
app, `cayu session` and `cayu serve` use. So in a project made by `cayu new`
with the `memory` capability, when `CAYU_MEMORY_EVIDENCE_KEY` is unset and
`data/memory-evidence.key` doesn't exist, as in a fresh checkout or a CI job:

- If `CAYU_DATABASE_URL` is unset and the local SQLite database doesn't exist
  or holds no sessions yet (as when `cayu check` just created it), no evidence
  depends on a key, so `cayu eval run` lends a throwaway key for this run only.
  It says so on standard error, and a direct suite's result records
  `"cayu_memory_evidence_key": {"source": "throwaway"}` in its `metadata`. With
  `--processes`, the key reaches every worker process through the environment,
  so they all use the same one. If the run stores sessions in the local
  database, it says that too: later runs without a key refuse to use it.
- Otherwise it refuses before loading the eval target and exits 2: when
  `CAYU_DATABASE_URL` is set, when the local database holds sessions or recall
  evidence, or can't be read. In `--json` output the error code is
  `MEMORY_EVIDENCE_KEY_REQUIRED`, and the message names the store. Records
  written with a throwaway key could never be verified by a later run, so set
  `CAYU_MEMORY_EVIDENCE_KEY` to the key that store was written with. In CI, keep
  it as a secret and set it before `cayu eval run`.

With a real key, nothing is lent, and the result's `metadata` records
`"source": "environment"` or `"source": "project_file"`. A corpus run
(`--corpus`) gets the same key and refusal, but its result has no free-form
metadata, so only standard error says a key was lent.

## human-review-keyring-missing

`HUMAN_REVIEW_KEYRING_MISSING` is informational: project source imports
`ToolArgumentReview`, but this run has no public authority alias keyring and the
loaded app has no human review policy (an app usually skips the policy when the
keyring is missing, because `CayuApp` refuses a `ToolArgumentReview` without
one). In such a run an approver sees each approval's title, tool name and any
question, but none of its arguments: the inbox reports
`arguments_unavailable_reason: no_review_policy`, and the approval is decided
without a `review_reference`. With the keyring, the approver reads the listed
arguments in the protected review and decides with its reference, as a
deployed Agent does (Cayu Cloud sets the keyring). To see the review locally,
run `cayu keys generate --env-file .env` once and start the app with
`uv run --env-file .env ...`. A database opened with a keyring keeps requiring
it, so keep using the same keys.

## human-review-purpose-missing

`HUMAN_REVIEW_PURPOSE_MISSING` warns that the app's human review policy has no
`dashboard_purpose`. With a policy configured, settling an approval or a
question needs the `review_reference` of a protected review, and a review is
requested for a purpose the policy's `authorize()` accepts. An Agent's own app
learns that purpose from `GET /api/app` (`human_review_purpose`, also
`getAppInfo()` in client.js); without one it can only show those items
read-only. The Developer dashboard can still decide them when its runtime
config sets `humanReviewPurpose`. Give the policy a `dashboard_purpose`
property, as `ToolArgumentReview` does.

## dashboard-source-version-mismatch

`DASHBOARD_SOURCE_VERSION_MISMATCH` warns that a Developer dashboard made with
`cayu dashboard eject` (found by its `cayu-dashboard-source.json`, in the project
root or up to two folders below it) came from another Cayu release than the
installed one. Its `npm run check:api` fails until the source matches the
installed release, and its build follows the server contract of the release it
came from. Run `cayu dashboard upgrade DIRECTORY` (add `--dry-run` to see the
plan first): files the project didn't edit take the release's version, edited
files are kept, and an edited file the release also changed gets the release's
version next to it as `FILE.cayu-VERSION` to merge by hand. Then run `npm ci`
and `npm run check:api` in the dashboard. When the dashboard came from a newer
Cayu, install that Cayu instead; the upgrade refuses to go backwards.

## session-store-alias-keyring-required

`SESSION_STORE_ALIAS_KEYRING_REQUIRED` means the application factory could not
open its session store because the store has used a public authority alias
keyring and the environment doesn't set one. The finding names the database,
the key IDs it recorded and when the keyring was first used (stores record that
time from schema revision 150 on). The project's code is not at fault, but the
checks that need the loaded application did not run.

Set the same `CAYU_PUBLIC_AUTHORITY_ALIAS_ACTIVE_KEY_ID` and
`CAYU_PUBLIC_AUTHORITY_ALIAS_KEYS` the database was used with; `cayu keys status`
shows what the database recorded and whether the environment matches. If it's a
local development database whose keys are lost, `cayu storage reset-aliases`
drops its alias data after a confirmation (it refuses PostgreSQL and any file
outside the project's `data/` directory).

## task-event-retry-policy-undeclared

`TASK_EVENT_RETRY_POLICY_UNDECLARED` is an advisory source finding: a worker
sets `execution_timeout_s`, while a `TaskCreate` for the same literal type has
neither `retry_policy` nor `retry_key`. A task timeout cannot stop a sweeper
from creating a new task for the event. Choose an event policy from the
application's requirements; see `cayu guide long-running#event-retry-policy`.
The check does not infer event identity, require a particular deadline, or
change runtime behavior. Dynamic calls and policies passed through `**kwargs`
are not analyzed. A creation that is never retried needs no event budget.

## run-deadline-asyncio-timeout

`RUN_DEADLINE_ASYNCIO_TIMEOUT` is an advisory source finding: `asyncio.timeout`,
`asyncio.timeout_at` or `asyncio.wait_for` wraps an agent run (`app.run`,
`app.resume`, `run_to_completion`, `send_turn` or `run_once`). Give the run its
own limit instead, `RunRequest(execution_deadline=ExecutionDeadline.after(s))`
or `RunLimits(max_elapsed_seconds=...)`, so Cayu ends the session at a recorded
limit; bound a whole task handler with `run_task_worker(execution_timeout_s=...)`.
See `cayu guide long-running#time-limit-for-worker-runs`. Only a run awaited in
the timeout's own body is reported, not one inside a function it defines.

## budget-unpriced-allowed

`BUDGET_UNPRICED_ALLOWED` is an advisory source finding: a Cayu budget limit
sets `allow_unpriced=True`, so a model its price book doesn't price runs
uncapped. Price the model with
`default_price_book().with_prices(ModelPrice.fixed(...))`, and use
`BudgetLimit(scope="causal", key=...)` for one cap over a job and its helper
sessions. See `cayu guide references#cost-control`.

## approval-self-resolved

`APPROVAL_SELF_RESOLVED` is an advisory source finding: a `ToolApprovalRequest`
that approves is resolved by a `ResolutionActor` with a system source or a
subject written into the code, so the application answers its own approval
pause. The actor is followed from `resolved_by`: inline, a name assigned in the
same function or module, or a module function that returns it. When a person
allows the effect before the run, record it with a tool authorization grant or
`PreauthorizedToolCallPolicy`, so the policy allows that call and no pause is
created; see
[tool authorization grants](../../../docs/tool-authorization-grants.md#preauthorizing-one-exact-call).
A person's decision relayed with their own identity, and a system actor that
only denies (an approval deadline), are not reported.

## worker-single-process-required

`WORKER_SINGLE_PROCESS_REQUIRED` is a `cayu check --deploy` error: the `[worker]`
command in `cayu-cloud.toml` would start more than one process, but its worker
passes `reconcile_abandoned_after_s` to `run_task_worker`, which declares it the
only worker for its tasks. Each process would exit at startup with
"reconcile_abandoned_after_s requires a single worker process", and the
platform would restart the worker into the same error. The check resolves the
count as `cayu worker` does: `--processes`, then `CAYU_WORKER_PROCESSES` in
`[env]`, then `[tool.cayu.worker_processes]`, then one process per CPU. Since
it can't know how many CPUs the worker gets where it runs, it treats one per
CPU as several. Pin the worker to one process: add `--processes 1` to the
command (`cayu worker NAME --processes 1`), or set `NAME = 1` in
`[tool.cayu.worker_processes]` when neither the flag nor the environment sets
a count. `--reconcile-abandoned-after-seconds` and `--until-idle` already run
one process.

The check reads the worker's entrypoint module without importing it: the
entrypoint function and the functions of that module it calls by name. It sees
the option as a keyword argument or a dictionary key whose value can't be
`None`: a number, arithmetic on numbers, `int(...)` or `float(...)`, or a name
the module assigns once at top level to one of those. A value known only at run
time, such as a parameter or a setting, may be `None`, which turns recovery off,
so it isn't counted. Options passed from another module, and Cloud secrets such
as a `CAYU_WORKER_PROCESSES` set with `cayu cloud env set`, aren't seen.

On Cloud, one process per CPU isn't one process for a `cpu_millis` of 1000 or
less: the worker's size isn't always a CPU limit on its container, so it can
see more CPUs than its `cpu_millis`, and a worker with `cpu_millis = 1000` and
`memory_mb = 2048` has started two. The check doesn't rely on `cpu_millis`.

## worker-command-invalid

`WORKER_COMMAND_INVALID` is a `cayu check --deploy` error: `cayu worker` would
refuse the `[worker]` command in `cayu-cloud.toml` before running anything,
for example because it names a worker `[tool.cayu.workers]` doesn't declare,
passes an option `cayu worker` doesn't take, combines several processes with
`--reconcile-abandoned-after-seconds`, or `[tool.cayu.worker_processes]` holds
something other than a count from 1 to 256 or `"auto"`. The message is the
error `cayu worker` would print. Fix the command or the configuration it names.

## app-no-agents

`APP_NO_AGENTS` means the factory returned an app with no registered specialist.
Register an `AgentSpec` with `CayuApp.register_agent()`.

## agent-generated-tracer-bullet-unfinished

`AGENT_GENERATED_TRACER_BULLET_UNFINISHED` means a generator left the agent's
explicit authoring-state marker in place. The generated prompt, placeholder
tool behavior, runtime test, and scripted trajectory are a runnable wiring
proof, not evidence that the requested domain behavior is complete.

Replace the domain system prompt, tool schema and implementation, runtime test
inputs and assertions, and trajectory eval behavior and assertions. For a
scaffold updated by `cayu generate tool`, change `_AUTHORING_STATE` to `None`
inside the generated agent-config region. For `cayu generate slice`, remove
`authoring_state=AgentAuthoringState.UNFINISHED_GENERATED_TRACER_BULLET` and
the unused import from the generated agent module. Verify with
`cayu inspect --json && cayu check --fail-on warning --json`.

The marker is an author assertion, not source analysis: Cayu does not scan
Python or prose for words such as `sample`, `echo`, or `tracer bullet`, and an
absent marker does not prove domain correctness.

## model-setting-deprecated

`MODEL_SETTING_DEPRECATED` means an agent still chooses its model with
`model_setting()`, which is deprecated. Declare a model slot with
`app.require_model(SLOT, default=MODEL)`, register the agent with
`model_slot=SLOT`, and drop `model_setting()` from its settings. Until then the
agent uses a model slot named after it (`_` as `-`) whose default is its own
model, and Cayu Cloud moves the stored setting to that slot's binding. Verify
with `cayu check --fail-on warning --json`.

## agent-provider-not-found

`AGENT_PROVIDER_NOT_FOUND` means an agent's explicit provider is absent, or no
model-pattern/default provider can resolve the agent. Register the named
provider, correct `provider_name`, or define an unambiguous default route.

## agent-provider-ambiguous

`AGENT_PROVIDER_AMBIGUOUS` means more than one registered provider pattern
matches the agent model. Make patterns disjoint or set the agent's
`provider_name` explicitly.

## agent-environment-not-found

`AGENT_ENVIRONMENT_NOT_FOUND` means an agent was registered with
`register_agent(..., environment_name="NAME")`, but no environment named `NAME`
is registered, so a new run of that agent fails before it starts. Register the
environment, correct the name, or pass `NO_ENVIRONMENT` to run the agent
without one.

## agent-workflow-tool-not-registered

`AGENT_WORKFLOW_TOOL_NOT_REGISTERED` means an agent's explicit
`workflow_tool_names` contract names a tool that is not registered for that
same agent. Use the exact registered name, update the machine-owned tool-name
source after a rename, or register the intended tool. Cayu checks this explicit
contract and does not parse arbitrary natural-language prompt text.

## agent-workflow-workspace-not-registered

`AGENT_WORKFLOW_WORKSPACE_NOT_REGISTERED` means a registered file tool named in
`workflow_tool_names` has no structurally available workspace. Register a
static environment with a workspace, or an environment factory that supplies
one per session.

## agent-workflow-runner-not-registered

`AGENT_WORKFLOW_RUNNER_NOT_REGISTERED` means `exec_command`, `run_check`, or
another runner-backed workflow tool is registered and named in
`workflow_tool_names`, but no runner is structurally available.
Register a static environment with a runner, or an environment factory that
supplies one per session.

## agent-workflow-command-policy-not-registered

`AGENT_WORKFLOW_COMMAND_POLICY_NOT_REGISTERED` means an agent explicitly
declares `exec_command` or `run_check` as part of its workflow but the
registered command tool has no `CommandPolicy`. `RunCheckTool` rejects that
configuration during construction; attach a deny-by-default policy such as
`ProcessCommandPolicy`. Inspection reports only the policy type, never its
allowed executables, directories, environment values, or other policy data.

## external-tool-unguarded

`EXTERNAL_TOOL_UNGUARDED` means a tool declaring `ToolEffect.EXTERNAL` is under
a policy that can allow that specific tool without an enforcing boundary. The
diagnostic reports the effective per-tool coverage rather than trusting the
policy class name. Register an enforcing policy. Use
`AlwaysRequireApprovalToolPolicy(tools=[...])` when a human must authorize
execution, and include the external tool's actual name in its scope. Naming the
tool in an explicit allowlist (`StaticToolPolicy(allow=[...])`) is a deliberate
authorization and satisfies this check. The built-in `ask_user` tool always
pauses for the user before anything happens, so it is never reported.

## external-tool-coverage-unknown

`EXTERNAL_TOOL_COVERAGE_UNKNOWN` means an external-effect tool uses a custom or
otherwise unrecognized policy whose behavior Cayu cannot verify statically.
This is an error, and there is no acknowledgment that silences it: use a
statically describable enforcing policy, or have the policy name the tools whose
decision the application owns (below). To add application validation, compose
`GuardedToolPolicy(guards=(app_guard,), then=AlwaysRequireApprovalToolPolicy(...))`.
Each guard returns `None` or a denial; invalid results and exceptions deny, so a
guard cannot bypass the downstream enforcement. Cayu derives coverage from the
exact downstream built-ins without calling guards or probing application stores.
Overriding policy subclasses and unknown downstream policies remain unknown.
Declare a behavior identity on custom guards for portable recovery; coverage is
not a self-attestation and does not prove the guard's application logic.
A custom policy is reported once per agent, naming every external tool it
decides. To keep the custom logic for one tool only, route that tool to it with
`ToolPolicyRouter({"merge_pull_request": MyPolicy()}, default=...)`: each tool's
coverage then comes from its own route, so only the routed tool stays unknown.
A setting-driven decision needs no custom policy at all: see
`tool-policy-setting-invalid`.

When the application itself owns the decision, for example a policy that
allows a send only after checking a permission the application stored, name the
tool in the policy's `application_owned_tools`, as described in
`external-tool-application-owned`. That is a declaration, not a waiver: only the
tools it names leave this error.

## external-tool-application-owned

`EXTERNAL_TOOL_APPLICATION_OWNED` is information. A custom `ToolPolicy` decides
an external-effect tool and names it in `application_owned_tools`:

```python
class SendPermissionPolicy(ToolPolicy):
    application_owned_tools = frozenset({"send_email"})

    async def authorize(self, request: ToolPolicyRequest) -> ToolPolicyResult:
        ...
```

Cayu enforces whatever the policy returns, as for any policy, but cannot see why
it allows a call, so coverage stays `unknown` and the report names the policy
and the tools. The declaration must be an exact set of tool names; anything else
declares nothing. It is read from the policy that decides the tool, through
`ToolPolicyRouter`, `GuardedToolPolicy`, `ApprovalFloorToolPolicy` and
`ToolAuthorizationGrantPolicy`, so routing one tool to the application's policy
keeps the rest under Cayu's policies. Like an explicit allowlist, it is an
in-process fact: a manifest read back from JSON reports the tool as
`EXTERNAL_TOOL_COVERAGE_UNKNOWN`. Keep the application's authorization tested,
since nothing in Cayu checks its rules.

## tool-policy-setting-invalid

`TOOL_POLICY_SETTING_INVALID` means a tool is decided by `SettingToolPolicy`, but
the policy can't map the setting it reads: the setting isn't declared, it is
neither an `enum` nor a `map_setting` with `value_choices`, a map setting has no
`key_argument` (or an enum has one), `decisions` doesn't map the setting's
choices exactly, or `key_argument` isn't a string property of the tool's input
schema. At run time such a call gets the policy's `otherwise` decision (deny or
approval), never an allow. Declare the setting with `app.declare_settings(...)`
or `register_agent(settings=...)` and map every choice.

## tool-policy-setting-allows

`TOOL_POLICY_SETTING_ALLOWS` is information: it says which values of the setting
let the tool run without approval, for example "merge_pull_request runs without
approval when app.merge_modes is auto for its repository". Whoever can change
the setting in Cayu Cloud, or in the `env` variable it falls back to, decides
that. A `live` setting is read each time a call is authorized; a `next_session`
one when a session starts, and the session keeps that value while it runs and
when it resumes.

## tool-policy-setting-default-allows

`TOOL_POLICY_SETTING_DEFAULT_ALLOWS` means that with nothing configured, the
setting's declared default lets an external-effect tool run without approval.
Give the setting a default that requires approval or denies, so a new
deployment starts closed.

## tool-approval-validity-rule

`TOOL_APPROVAL_VALIDITY_RULE` is informational. It names each required-field or
required-allowlist rule configured under `REQUIRE_APPROVAL`. Missing, empty or
wrongly typed arguments are always denied, including when an earlier rule would
request approval. Approval applies to authority violations of well-formed calls.
Correct the arguments and submit a new call; an approver cannot supply them.
Inspect these rules with `cayu check --json` and `cayu inspect --json`.

## tool-input-schema-unconstrained

`TOOL_INPUT_SCHEMA_UNCONSTRAINED` means a registered tool exposes `{}` as its
input schema. That is valid JSON Schema, but it accepts every JSON value and
does not teach the model which arguments to send. Declare the expected object
properties, required fields, and `additionalProperties` behavior in
`ToolSpec.input_schema`. If a tool derives its schema dynamically, override the
public `Tool.schema` property; Cayu treats that property as authoritative when
the tool is registered.

## tool-terminal-payload-unbounded

`TOOL_TERMINAL_PAYLOAD_UNBOUNDED` means an application's own tool declares no
`ToolSpec.max_terminal_payload_bytes`. Cayu reserves the declared size of each
deferred tool round from terminal publication capacity shared by every session
in the process (`ToolExecutionConfig.tool_terminal_staged_capacity_bytes`,
512 MiB by default). Each call to a tool without a declaration reserves the
largest terminal result Cayu can store, 1,984 KiB, so fewer rounds fit at once
and, under heavy concurrent load, rounds wait for capacity and can reach the
admission deadline (`ToolExecutionConfig.tool_round_admission_timeout_seconds`,
600 seconds by default), which fails them with
`ToolRoundAdmissionTimeoutError`. Set `max_terminal_payload_bytes` to the
largest result the tool returns, at most 1,984 KiB; a smaller bound than 64 KiB
reserves 64 KiB. A result larger than the declaration fails as
`invalid_tool_output` instead of being published, so keep the tool's own output
caps inside it. Cayu also logs a warning when the tool is registered. Built-in
tools and MCP tools are not reported.

## tool-knowledge-store-unavailable

`TOOL_KNOWLEDGE_STORE_UNAVAILABLE` means an agent has `list_knowledge`,
`search_knowledge`, `read_knowledge` or `remember_knowledge`, but the
environment it runs in by default has no knowledge store, so every call fails
with `missing_knowledge_store`. A tool call gets its knowledge store and access
scope from its environment, not from `CayuApp(knowledge_store=...)`. Pass
`knowledge_store=` (and `knowledge_access_scope=` when the store has no bound
scope) to the `Environment` or the factory: `DockerCodingEnvironmentFactory`,
`BrokeredSandboxCodingEnvironmentFactory` and `CodingBackend.factory_for` take
both, and so does `register_coding_environment`, where
`inherit_app_knowledge=True` uses the app's store and exactly its scope. The check
covers concrete environments and factories that report
`configured_knowledge_store`; an agent registered with `NO_ENVIRONMENT`, or in
an app with no environment, is reported too. Cayu logs the same warning when
the agent is registered and its environment is already registered.

## tool-proposal-only-exposed

`TOOL_PROPOSAL_ONLY_EXPOSED` means a tool registered with
`register_agent(..., proposal_tools=[...])` is also named by the agent's
`StaticToolExposurePolicy`. A proposal-only tool is never offered to the model:
only `app.propose_tool_call` (or `cayu tools propose`) raises it, and the runtime
admits the call only when it matches the proposal session's own record. An
exposure policy that names it fails each model step like one naming an
unregistered tool. Drop the tool from the policy, or register it with `tools=`
if the model should call it. `cayu inspect --json` shows
`"offered_to_model": false` on every proposal-only tool. Being proposal-only is
not a guard: the tool's policy coverage is checked like any other tool's.

## tool-input-schema-runtime-unsupported

`TOOL_INPUT_SCHEMA_RUNTIME_UNSUPPORTED` means the registered schema is not a
locally resolvable Draft 2020-12 schema, or it declares a different `$schema`
dialect. Runtime keeps the prior tool-owned argument validation instead of
denying every call. Update the schema to Draft 2020-12 and inline external
references to enable runtime validation. No remote schema URLs are fetched. Run
`cayu check --json` to verify the repair.

## public-service-development-mode

`PUBLIC_SERVICE_DEVELOPMENT_MODE` means the maintained public-service factory
was assembled with its explicit local-development profile. Development access
may accept caller-selected test identities and an open Developer dashboard mount, so it is
restricted to `cayu serve --dev` on a loopback listener. Build the same service
factory with `mode="production"` before deployment.

## evals-project-identity-not-configured

`EVALS_PROJECT_IDENTITY_NOT_CONFIGURED` means automatic Evals assembly cannot
derive a stable project identity. Add a valid PyPA distribution name under
`[project]` in `pyproject.toml`; Cayu normalizes runs of `.`, `_`, and `-` to a
single lowercase `-`. This warning does not disable an explicitly supplied
`EvalsConfig`.

Verify with `cayu check --json`.

## evals-project-store-not-configured

`EVALS_PROJECT_STORE_NOT_CONFIGURED` means production project serving cannot
select durable Evals storage. Configure SQLite or PostgreSQL under
`[tool.cayu.session_store]`, or set `CAYU_DATABASE_URL`. Production does not
create a database merely to clear the warning. Explicit trusted-local
`cayu serve --dev` may use the project-local `data/cayu.db` default.

Connection strings and paths are excluded from the finding. Verify with
`cayu check --json` in the intended deployment environment.

## evals-service-factory-context-migration-required

`EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED` means a maintained service
factory still uses the older signature and therefore cannot carry Cayu's
framework-owned Evals project context to `create_agent_service(...)`. The
service remains compatible and starts normally; only automatic project
assembly is unavailable through that factory.

Run `cayu generate service-context --dry-run`, review the proposed edit, then
run `cayu generate service-context`. The command modifies only the recognized
previous generated form. If it reports `manual_action_required`, add an
optional keyword-only `project_context: ProjectControlPlaneContext | None =
None` parameter and pass it unchanged as `project_context=project_context` to
`create_agent_service(...)`. Verify with `cayu check --json`.

## public-service-product-access-unsafe

`PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE` means the maintained product API uses a
development or fail-closed placeholder access adapter rather than configured
production authentication. Configure `AuthenticatedProductAccess` so its
server-side dependency returns a trusted `ProductPrincipal`. Tenant identity
must not come from the product request body, query, Cayu labels or metadata,
model output, or tool input. For OIDC/JWT bearer tokens,
`OidcBearerAuth(...).product_dependency(tenant_claim=...)` takes both from the
verified token and rejects a token without the tenant claim.

A fail-closed placeholder is what a maintained factory builds when the settings
that configure its authentication are missing or invalid, as on a fresh local
checkout. `PlaceholderProductAccess(settings=(...))` names those settings, and
the finding lists them. `cayu check --deploy` and `cayu serve` report a
placeholder as an error. A plain `cayu check` reports it as information, so a
fresh checkout passes `cayu check --fail-on warning` before any credential exists.
Development access and every other unsafe configuration stay errors there too.

The placeholder also records why it was chosen, as `reason`: `"unset"` (the
default), `"malformed"` when a setting is present but invalid, such as
`PRODUCT_AUTH_TOKENS_JSON` that isn't a JSON object of valid tokens and
principals, or `"reused"` when the operator token is also a product token. The
finding carries it in `parameters.reason`. Only an unset placeholder is
information in a plain `cayu check`; a malformed or reused setting is an error in
every check, so a typo shows up before deploy. The finding names the setting and
what is wrong with it, never its value.

## public-service-operator-access-unsafe

`PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE` means the separately mounted `/cayu/`
Developer dashboard uses `OpenAccess` or a fail-closed placeholder because
production authentication is missing or invalid. Configure
`AuthenticatedAccess` for production. Dashboard authentication protects the raw
Developer dashboard; it does not make that surface customer-facing or tenant-scoped.
`PlaceholderOperatorAccess(settings=(...))` names the settings a deployment provides,
and an unset placeholder is information outside `--deploy`, as for the product API
above. A malformed or reused operator token stays an error.
`OpenAccess` stays an error in every check.

## public-service-identity-store-not-durable

`PUBLIC_SERVICE_IDENTITY_STORE_NOT_DURABLE` means the public-to-private identity
mapping declares development-only process state. Use durable application-owned
storage that atomically reserves idempotency identities and performs
tenant-qualified resource lookup before any Cayu operation. Cayu session IDs,
task IDs, labels, and metadata are not product authorization state.

## public-service-session-store-not-durable

`PUBLIC_SERVICE_SESSION_STORE_NOT_DURABLE` means the maintained service uses a
development-only, read-only, or unverified Cayu session store. Public-service
sessions must survive process restarts and accept runtime writes, so configure
a built-in durable `SessionStore` or a custom store that explicitly declares
`service_durability = RuntimeStoreDurability.DURABLE` after its durability
contract is verified.

## public-service-task-store-required

`PUBLIC_SERVICE_TASK_STORE_REQUIRED` means the maintained public service's
`CayuApp` has no task store, so it cannot bind and run the private task identity
reserved by the application-owned product mapping. Configure a durable
`TaskStore` before deployment.

## public-service-task-store-not-durable

`PUBLIC_SERVICE_TASK_STORE_NOT_DURABLE` means a task store is configured but it
is development-only or has not declared verified durability. Configure a
built-in durable `TaskStore` or a custom store that explicitly declares
`service_durability = RuntimeStoreDurability.DURABLE` after its durability
contract is verified.

These findings apply only to the inspectable service returned by Cayu's
maintained factory contract. The check intentionally reports host-owned routes
outside that contract as unverified; it does not scan arbitrary ASGI source or
claim to prove its authorization behavior. Run the generated assembled-app
suite with `pytest -q tests/test_public_service_security.py` in addition to the
deployment check.

Tool implementations must also declare `run` with `async def`. Cayu validates
that contract during agent registration so a synchronous implementation fails
before a session starts.

Inspection and checks are structural. Clearing all diagnostics does not prove a
provider credential, remote service, sandbox, network path, or deployment is
live. The manifest reports `has_system_prompt` but never prompt text; its
fingerprint records prompt presence, not prompt contents. A prompt edit between
two non-empty values therefore needs a runtime test or eval for verification.

## execution-profile-mismatch

`ExecutionProfileMismatchError` is a runtime error, not a `cayu check` finding.
A session records an execution profile on its first run: a digest and an
identity kind for each class of component (tools, policies, provider, model and
so on). Every later resume or continuation rebuilds the profile from the
current code and compares the two. When they differ, Cayu refuses before any
model call, tool call or other governed work. This happens most often while
you edit code and rerun against the same local store.

### Reading the message

The first line lists the changed component classes. The `What changed` lines
show, for each class, how the stored and the current profile identified it:

- `declared`: the components declare an `ExecutionProfileBehaviorIdentity`.
- `structural`: Cayu identifies them from their configuration, as it does for
  built-in providers, built-in policies and tool descriptors.
- `opaque`: at least one component has no declared identity, so Cayu can only
  identify it within one process and one `CayuApp` instance. A request loop
  policy without a declared identity is identified per policy object.
- `unavailable`: the identity could not be resolved.

| Stored → current | What it usually means |
| --- | --- |
| `opaque` → `opaque` | Nothing may have changed. An undeclared component never matches in a new process or `CayuApp` instance. Declare an identity and start a new session. |
| `declared` or `structural` → `opaque` | A component without a declared identity was added, or a declaration was removed. |
| `opaque` → anything else | The stored baseline can't be matched by any later process. Declaring an identity now doesn't repair it; start a new session or adopt. |
| `declared` → `declared` | A real change: a declared name or version changed, or a component was added, removed or reconfigured. |
| `structural` → `structural` | A real change in configuration, such as a tool's description or schema, a budget limit, or the model. |

Stored profiles keep one digest per class, so the message can't name the
individual tool, policy or version that changed. `error.differences` carries
the same evidence as data: `component_class`, `category`, `expected_strength`
and `candidate_strength`. `error.boundary` is `"resume"` for an ordinary resume
with nothing pending, `"continuation"` when pending work had to continue under
its recorded profile, or `None` when unknown.

To see the same comparison before resuming, run
`cayu execution-profile compare SESSION_ID` in the project. It builds the
application, compares the stored profile with the current one class by class,
prints the same explanation, and exits 3 when the session would not resume.
It builds the current profile the way Runtime does at the session's next
boundary. For pending work it restores the run settings recorded with the
approval, user input or tool round, such as `thinking` and budget limits. At a
resume boundary, resume inherits `max_steps`, `limits`, `retry_policy` and
`structured_output` from verified admitted settings, including when the first
provider request failed. The comparison uses those same settings. A finished
interaction does not inherit request `thinking` or `budget_limits`; those classes
are listed under "not compared" with the reason instead of as a change. An
ordinary-turn `tool_completion` policy must still be supplied explicitly. Request `loop_policies` are
never stored, so `invocation_policies` is not compared when the session used
them. The command runs in a new process, so classes with opaque identity
always show as changed there. That includes request `loop_policies` without a
declared identity: no later call can match them, so the command predicts the
rejection instead of listing them as not compared. If the session's agent,
provider or environment is no longer registered, for example after a rename,
the command fails with `REGISTRATION_MISSING` and the registry error the
continuation would raise; register it under the recorded name again.

### Fix the cause

Tools. Give every custom tool a declared identity in its `ToolSpec`, as
`cayu generate tool` does, and bump `behavior_version` when its behavior
changes:

```python
from cayu.runtime import ExecutionProfileBehaviorIdentity

lookup_identity = ExecutionProfileBehaviorIdentity(
    name="lookup", behavior_version="1", implementation_version="1"
)
```

Adding, removing or redescribing a tool changes the session's tool authority,
so a changed tool set needs a new session or adoption.

Policies and hooks. A custom `LoopPolicy`, `ToolPolicy`, `CommandPolicy` or
`RuntimeHook` without a declared identity is opaque. Override its
`execution_profile_identity` property. Built-ins such as `RequireFinalTool`
already declare one. Request `loop_policies` on `RunRequest` and
`ResumeRequest` are part of the session's profile, so pass the same policies on
every run and resume of the session, including in each simulated process of a
test. A request loop policy used together with profile adoption must also
return a stable `adoption_replay_identity`:

```python
from cayu.runtime import ExecutionProfileBehaviorIdentity, LoopPolicy

class CompletionCheck(LoopPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="completion-check", behavior_version="1", implementation_version="1"
        )

    @property
    def adoption_replay_identity(self) -> str:
        return "completion-check:1:1"
```

Provider. Built-in providers and a `ScriptedModelProvider` built from
positional event batches keep the same identity in every process.
`ScriptedModelProvider(response_factory=...)`, provider subclasses and custom
`ModelProvider` classes are opaque unless they override
`execution_profile_identity`. In a test that simulates several processes with
several `CayuApp` instances on one store, build the provider the same way in
each one:

```python
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent

def scripted_provider() -> ScriptedModelProvider:
    return ScriptedModelProvider(
        [[ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]]
    )
```

Provider options, thinking and failover settings are part of the profile too
(`provider_request_policy`).

Model. `provider_target` means the agent now resolves to a different provider
or model than the session uses. Register the same provider name and model, or
switch explicitly with `ResumeRequest(..., target=ModelTarget(provider_name=...,
model=...))`, which Cayu adopts at a clean resume boundary.

Cayu itself. `runtime` means the Cayu version or build changed. When it is the
only change and no `ExecutionProfilePolicy` is configured, resume adopts it
automatically at a clean boundary.
The same holds when the only other change is `provider_adapter` going from
opaque to structural for a built-in provider that an earlier Cayu build could
identify only per process, such as `GatewayProvider`.

The environment identity pins a `LocalArtifactStore`'s `store_id`, not its
directory, so every container that runs the same application agrees on it.

Other components. Custom environments, runners, environment factories and
context policies declare `execution_profile_identity` the same way. Structural
settings such as budget limits, structured output, `max_steps`, run limits and
egress must match the stored session.

### Next steps

Start a new session when the change is real or the baseline is opaque:
`app.run(RunRequest(agent_name=..., session_id="<new id>", messages=[...]))`.

To keep the session instead, adopt the current profile at a clean resume
boundary, meaning the previous interaction finished and nothing is pending.
Adoption needs two things: an `ExecutionProfilePolicy` on the `CayuApp` that
returns `adopt` for explicit requests, and a `ResumeRequest` that carries
`profile_adoption`. Without a configured policy, every adoption request is
rejected with `ExecutionProfileAdoptionRejected`. This policy adopts any
explicit request, which suits local development; in production, check
`request.intent.requested_by` and `request.changed_component_classes` before
adopting:

```python
from cayu import CayuApp, Message, ResumeRequest
from cayu.approvals import ResolutionActor, ResolutionActorSource
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionIntent,
    ExecutionProfileAuthorityDecision,
    ExecutionProfilePolicy,
    ExecutionProfilePolicyAction,
    ExecutionProfilePolicyRequest,
    ExecutionProfilePolicyResult,
)

class AdoptExplicitRequests(ExecutionProfilePolicy):
    @property
    def identity(self) -> str:
        return "my-app:adopt-explicit-requests:v1"

    async def decide(self, request: ExecutionProfilePolicyRequest) -> ExecutionProfilePolicyResult:
        if request.intent is None:
            return ExecutionProfilePolicyResult(
                action=ExecutionProfilePolicyAction.REJECT,
                reason="The profile changed and no adoption was requested.",
            )
        return ExecutionProfilePolicyResult(
            action=ExecutionProfilePolicyAction.ADOPT,
            reason=request.intent.reason,
            authority_decision=(
                ExecutionProfileAuthorityDecision.AUTHORIZED
                if request.authority_review_required
                else ExecutionProfileAuthorityDecision.NOT_REQUIRED
            ),
        )

async def adopt_current_profile(app: CayuApp, session_id: str, key: str) -> None:
    async for event in app.resume(ResumeRequest(
        session_id=session_id,
        messages=[Message.text("user", "Continue with the updated agent.")],
        profile_adoption=ExecutionProfileAdoptionIntent(
            idempotency_key=key,
            reason="Local development: adopt the edited agent code.",
            requested_by=ResolutionActor(subject="developer", source=ResolutionActorSource.REQUEST),
        ),
    )):
        print(event.type)
```

Pass the policy as `CayuApp(..., execution_profile_policy=AdoptExplicitRequests())`
and call `adopt_current_profile(app, session_id, "adopt-1")`. Use a new
idempotency key for each adoption; reusing a key with a different request
fails. Adoption records a durable `session.execution_profile.decided` event
with your reason and actor. If the adopted profile is still opaque, the next
process or `CayuApp` instance mismatches again, so declare identities first.

When `error.boundary` is `"continuation"`, the session has pending work, such
as an approval, user input, a tool round or an unfinished invocation, and that
work must continue under the profile it started with. Restore the previous code
or identities and finish the pending work, then adopt on a later resume, or
start a new session. Cayu never adopts a changed profile on its own, apart from
the runtime-only and explicit `ModelTarget` cases above.

A pending tool approval is the exception: it can adopt the current profile as
it is settled, so an upgrade doesn't strand it. When only Cayu changed and no
`ExecutionProfilePolicy` is configured, approving or denying adopts the new
runtime on its own, as a resume does. For any other change, pass
`profile_adoption` on the `ToolApprovalRequest` (or in the body of
`POST /api/inbox/{id}/settle` or `POST /api/tool-approvals/resolve`), and the
policy decides as it does for a resume. Before the approval is claimed, Cayu
checks each paused call again against the current tool and `ToolPolicy`, with
the paused round's own run context: a call that was allowed must still be
allowed, and the approved call must be allowed or need exactly the approval it
got. Anything else raises `ToolApprovalProfileAdoptionRefused`; the approval
stays pending and no tool runs, so deny it and let the agent propose the call
again. The inbox reports a settle that needs adoption as a 409 with code
`profile_changed`.

One change can't be adopted at all: adding, removing or redescribing one of the
agent's tools. The paused round froze the tools the model saw, and approving
continues that round, so approving with `profile_adoption` raises
`ToolApprovalProfileAdoptionRefused` before any policy runs (without it, the
ordinary mismatch above is raised). Approve such calls with the application
version that proposed them before you deploy the new tool set.

A denial always settles. When the round can't continue under the current
profile, whether the change can't be adopted or no policy adopts it, denying
ends the session instead of continuing it. Nothing runs: Cayu records
`tool.call.approval_denied` with the person and reason, removes the round from
resumable work, and fails the session with `error_type: "SessionAbandoned"` and
`reason: "tool_approval_denied_after_profile_change"`. The session can't be
resumed; fork it to continue its conversation. Repeating the same denial replays
those events. This needs a session with no environment binding and no task of
its own (a `propose_tool_call` proposal, for example); for any other session the
mismatch is still raised. A denial after the session's execution deadline passed
ends the session the same way, with `reason: "tool_approval_denied_after_deadline"`,
instead of raising `ExecutionDeadlineExceeded`.

```python
from cayu.approvals import ToolApprovalRequest

async def approve_across_upgrade(app: CayuApp, approval: ToolApprovalRequest, key: str) -> None:
    adopting = approval.model_copy(update={"profile_adoption": ExecutionProfileAdoptionIntent(
        idempotency_key=key,
        reason="Deployed the new bug-filing tool.",
        requested_by=ResolutionActor(subject="signer", source=ResolutionActorSource.REQUEST),
    )})
    async for event in app.resolve_tool_approval(adopting):
        print(event.type)
```

## request-cost

A running Cayu server records the cost of every request: method, route
template, status, wall time, CPU time, and response size, keyed by a hashed
client. It is on by default under `cayu serve` and for local development
(`ServerConfig.local_development()`, or `mount_cayu` with `OpenAccess`). With
`mount_cayu`, pass `observe_host_requests=True` to also time the host app's
own routes, such as the `/api/...` routes your UI polls. Records stay in memory
only and never include raw paths, IDs, query values, cookies, or credentials.

A slow request is cheap to miss locally: on a laptop with a handful of records,
a 300 ms handler polled every 2 seconds looks fine, but in production it can
use a third of a 0.5 vCPU web process for one idle tab and grow with every job
stored. The server logs these warnings, once per condition:

- `cayu.server.slow_request`: a GET route's median time went over 250 ms.
- `cayu.server.growing_cost`: a GET route keeps getting slower as it is called,
  which usually means it reads all stored history on each call.
- `cayu.server.hot_poll`: one client called the same GET more than 12 times a
  minute for over 2 minutes and mostly got the same response back. See
  `cayu guide app-ui` for polling alternatives.

The request log (`cayu.server.request`) has one line per finished request with
its route template, status and duration, and a warning for a request still
running after 5 seconds, so one that never answers still shows up. `cayu serve`
writes it in place of uvicorn's access log; on Cayu Cloud, read it with
`cayu cloud service logs --application NAME --process web`, and find stalled
requests with `--grep "still running"`. Change the threshold with
`[tool.cayu.serve].long_request_seconds`.

### Leave it idle, measure, fix

Check the cost of an open page before calling UI work done:

1. Start the app (`cayu serve --dev`, or your own server with `mount_cayu`).
2. Open the UI in a browser and leave it idle for 60 seconds.
3. Measure the idle cost against a budget, for example 1% of a 0.5 vCPU web
   process:

   ```bash
   cayu diagnostics requests --since 60s --budget-idle-cpu 0.01 --vcpu 0.5
   ```

   Add `--server-url http://127.0.0.1:8000/cayu` when Cayu is mounted at
   `/cayu` by `mount_cayu`. The command prints requests per minute, p50/p95
   wall time, CPU seconds per minute, and the share of `--vcpu` for each route,
   highest CPU first. It exits 1 when the budget is exceeded and 2 when it
   cannot read the summary. Use `--json` for machine-readable output.
   For an Agent on Cayu Cloud, pass `--application NAME` instead of
   `--server-url`: the CLI reads the Agent with your `cayu cloud login`, as
   `cayu session --application` does, which needs a developer or admin role
   for the Agent. Its per-route p50 and p95 are the time spent in the Agent,
   so a round trip much slower than them was slowed down outside it. When the
   time goes to the Agent's database, `cayu cloud service database
   --application NAME` shows its round trips, PgBouncer's query times and
   waits, and the shared instance's CPU and CPU credits.
4. Fix the top route and repeat until the command exits 0. Typical fixes: poll
   less often or stop polling a hidden tab, return 304 Not Modified when nothing
   changed, push changes over a stream, and make GET handlers read only recent
   or changed records instead of rebuilding everything per request.

The same summary is available to dashboard users at `GET /api/diagnostics/requests`
(protected like the rest of the Developer dashboard) and can be added to a support
bundle with `cayu doctor --bundle cayu-support.zip --requests-from SERVER_URL`.

CPU time is process CPU shared out across the requests running at the same
time, so work running in the background during a request, such as an agent
run, is charged to it. Measure idle cost while no agent work is running.
Timing adds about 15 microseconds of CPU per request (measured on an Apple M1
Pro with Python 3.14), under 0.1% of one CPU at 50 requests per second.

## EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL

A registered tool or model provider has no stable execution identity. Its eval
baselines can compare within the same agent instance, but cannot prove unchanged
behavior after a restart or deploy. The warning names each affected component.

For tools, set `ToolSpec(execution_profile_identity=ExecutionProfileBehaviorIdentity(...))`.
For providers, return that declaration from the provider's
`execution_profile_identity` property. Import `ExecutionProfileBehaviorIdentity`
from `cayu.runtime`; supply a stable `name`, `behavior_version`, and
`implementation_version`. Keep versions stable for identical implementations;
update them when their respective contracts change. Then run and approve a new
baseline. Existing undeclared baselines are not retroactively repaired, and
other compatibility checks still apply.

Verify with `cayu check --json`. The warning does not block the default check;
`--fail-on warning` treats it as a failure. Source import-safety checks still run
before the agent is loaded. Names come from booted registration evidence;
loading a serialized manifest alone cannot establish this diagnostic.


## system

Use `cayu diagnostics system --server-url http://127.0.0.1:8000` to inspect
deployment kind, name, access and versions. Add `--json` for the full protected
System snapshot, or select a Cloud agent with `--application AGENT` instead of
`--server-url`. The command requires full access; it cannot infer setup from an
offline database. A nested Developer dashboard uses its mount URL.

Deployment kind is explicit startup metadata: local, Cloud or embedded. For a
Cloud web process use `cayu serve --deployment-kind cloud`; generated Cloud
manifests include it. Custom service factories forward the existing project
context or declare the matching kind through `create_agent_service()`. Names and
credentials do not determine kind, and changing kind does not change access.
