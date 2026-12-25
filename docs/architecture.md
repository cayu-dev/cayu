# Cayu Architecture

This design/maintainer document covers Cayu's Python agent framework and its integrated runtime. It records architecture decisions and intended direction; it is not a complete end-user guide.

Cayu is a Python runtime for long-running agents: durable sessions that survive restarts and redeploys, human approval before side effects, spend caps enforced before each model call, and multi-agent collaboration. It is open source.

The framework provides model adapters, context and memory, tools, integrations,
workspaces, multi-agent coordination, verification and evals. Applications
assemble these components into a domain-specific harness. The integrated runtime
executes that harness, records progress and governs continuation and recovery.

The runtime should run locally, on a VPS, in Docker, in ECS, or in any other standard execution environment. Hosted deployments should be adapters around the runtime, not a requirement for using it.

Cayu executes application-owned agents directly. `SessionEngine`,
`ModelStepExecutor`, and `ToolRoundExecutor` own the agent loop; provider
adapters translate model APIs into Cayu's provider-neutral contracts; durable
events record execution; and the optional OpenTelemetry sink projects those
events into traces. Claude Code and other coding agents may author a Cayu
application. The Claude Agent SDK and other coding-agent runtimes are not
runtime dependencies or sources of execution authority.

## Core Decisions

- Repo/package/CLI name: `cayu`
- Language: Python for v1
- Cayu repository structure: horizontal by subsystem
- Generated user projects: Rails-like default layout, vertical domain modules allowed
- CLI: developer/admin utility, not the primary product interface
- Dashboard: optional viewer over runtime events and session storage
- MCP: interoperability layer, not the required custom tool model
- Runtime model: separate agent, environment, and session concerns

MCP tools should enter the runtime as normal Cayu tools through adapters. That keeps
external servers under the same policy, approval, event, and transcript model as native
Python tools while preserving MCP as an interoperability boundary.

## Dependency Direction

```text
core
  providers -> core
  artifacts -> core
  runners -> core
  workspaces -> core
  storage -> core
  vaults -> core
  proxies -> vaults + core
  egress -> proxies + vaults + core   (Docker adapter also uses runners)
  mcp -> core
  environments -> artifacts + workspaces + runners + vaults + proxies + mcp
  runtime -> core + providers + artifacts + runners + workspaces + storage + vaults + proxies + mcp
  workflows -> core + runtime
  cli -> runtime + project scaffolding
  dashboard -> runtime API / event store
```

`core` should stay small and stable. It defines events, messages, agents, tools, the abstract workflow contract, and shared value objects.
`workflows` contains orchestration-as-code helper primitives layered above the runtime; it may depend on runtime session/event contracts, but runtime should not depend on workflow helpers.

## HTTP route ownership

`server/routes.py` composes the HTTP routers and owns the durable eval worker
lifespan. `server/_captured_evaluation_routes.py` owns target catalog and captured
evaluation preview, save, export and launch. Its separate launch registrar keeps
durable launch conditional on an eval runtime and preserves route order. Launch
reuses the current-candidate validator shared with save/export and composes the
existing promotion, scoring and run-admission functions. Reviewed captured
evidence is published before a fresh run is admitted; accepted retries reuse
the stored run and result record before renewed execution-profile checks.

`server/_memory_report_routes.py` owns memory experiment report
readback, exact stored-result and execution-profile validation, construction,
and JSON/HTML responses. Its registrar receives the bounded report router,
eval store, runtime target registry, and shared authentication dependency.

The specialized report route class retains authentication before parsing,
private request byte limits, redacted errors, cache headers, and request-schema
publication. Both composition and report handlers use `server/_http_json.py`
for the same parsed-body identity and JSON validation/rendering helpers. For
each published result, the owner reads the run, result, and run again before
accepting evidence, so a changed durable run cannot produce a report from
inconsistent readback.

`server/_judge_calibration_routes.py` owns fixed-evidence calibration preview,
judge execution, durable report publication and retrieval. It receives the
bounded eval router, runtime store and target registry, and shared auth
dependencies. Each registration creates its own striped run-ID locks; a
calibration checks for a stored run, validates current judge authority, executes
trials and saves the report while holding its lock. Repeated requests reuse
the stored report, and conflicting definitions retain their existing rejection.
The eval worker lifespan remains in router composition.

`server/_suite_authoring_routes.py` owns authored suite preview, save, catalog,
detail and download. Its registrar receives the bounded eval router, runtime
store, target registry and shared auth dependencies. Authoring diagnostics check
current judge authority, public material and exact scenario references; repeated
scenario revisions share one read, with at most 16 reads in flight. Authoring
reads and run launch use the same suite revision loader to enforce persistence
support, private storage errors and current target visibility.

`server/_suite_launch_routes.py` owns authored-suite launch preview and start,
with explicit store, registry and shared authentication inputs. It composes
the existing selection, scenario preflight, execution-profile, exposure and
admission functions. Preview prepares at most 16 scenario cases concurrently.
Fresh launches prepare every part and publish all derived corpora before
ordered admission. Complete retries reuse the admitted runs; partial retries
retain the same request identity and require current launch readiness before
continuing. Cost-budget narrowing remains with this workflow. Other launch
families and the eval worker lifespan retain their current owners.

`server/_scenario_routes.py` owns scenario preview, save, catalog,
detail, download, artifact fixture preparation and launch. Authoring and launch share
the scenario revision loader and preflight boundary with explicit store and
target-registry inputs. Fixture preparation checks the reviewed revision,
copies the selected retained bytes into an environment fixture, clears that
temporary artifact selection and checks readiness against the updated scenario.
It returns the new scenario revision without saving it. Separate authoring and
launch registrars preserve route order and compose existing library functions.
Launch preserves the reviewed binding, exact execution profile and execution
bounds, publishes the derived corpus before admission, and replays accepted
requests before renewed readiness checks. Router composition retains the shared
bounded/auth boundary and the durable eval worker lifespan.

`server/_corpus_routes.py` owns corpus import, catalog, detail, download,
suite/case browsing and launch. Its registrars receive the bounded router, store,
target registry and shared auth dependencies, and compose the existing corpus
validation, serialization and storage operations. Catalog reads and run creation
share one revision loader that enforces current target visibility and private
storage errors. Separate management and launch registrars preserve route order.
Launch uses the shared JSON, invocation, request binding, retry, execution-profile
and admission functions. Accepted retries return before renewed readiness checks;
fresh runs validate profiles and execution bounds before admission.
Router composition retains the shared bounded/auth boundary and worker lifespan.

`server/_evaluation_run_routes.py` owns durable run listing, detail, scenario
approval, cancellation, results, report downloads and comparisons. It receives
the bounded router, store, target registry, optional result catalog and shared
auth dependencies. Run visibility is checked before result loading, and the run
is reloaded after publication becomes visible. Reporting and comparison compose
the existing library functions. Router composition registers the evaluation
route families and retains the worker lifespan.

`server/_eval_run_admission.py` owns the shared HTTP invocation, request identity,
retry lookup, execution-profile preparation and durable admission functions.
Corpus, authored-suite, scenario and captured-session launch handlers compose
these functions with explicit store or registry inputs where required. An
accepted retry is resolved before preparing new work. Fresh work retains the
published and effective profile checks, execution bounds and target redaction
before persistence. Each step remains separately callable; family-specific
preflight, publication and budget narrowing stay with the launch handlers.

## Runtime Shape

```text
RunRequest
  -> SessionStore creates session
  -> Environment provides execution context
  -> Agent runtime streams provider/tool events
  -> EventSink emits to terminal/dashboard/webhook
  -> SessionStore persists append-only event log
```

Every important action should produce an event. Events are the shared contract for debugging, dashboards, hosted integrations, replay, and tests.
Event identity fields such as agent, environment, workflow, and tool should be top-level event fields so event stores and dashboards can index them without parsing payload JSON.

Runtime inputs are copied at runtime boundaries. Runtime code should depend on explicit registration and validated contract objects, not on later mutation of user-owned Python objects.

JSON-like contract fields should remain portable across local, hosted, and remote execution. They should contain JSON-compatible values only, without Python-specific object identity, circular references, or special numeric values such as NaN and Infinity.

### Runtime ownership

`CayuApp` is the stable public façade and composition root. It validates public
requests, owns registrations and configuration, constructs the runtime
collaborators, and delegates execution. Deep runtime modules do not import or
accept the complete application object.

`_application_registration.py` owns validation of agent/environment declarations
and provider model patterns, registered-tool validation and copying, and tool
descriptor construction. These functions take explicit inputs and can be used
without loading `CayuApp`. Agent registration, MCP refresh and public inspection
compose the same functions through the registry described below. Environment
and provider registration also reuse these validators.

`ApplicationAgentRegistry` owns agent declarations, their thinking-source
metadata, MCP source claims and the lock used to publish refreshed catalogues.
It also releases static and refreshable MCP sources after in-flight work drains,
and tracks notification refreshes still settling after release.
Registration claims every source before publishing the agent; refresh validates
every affected agent before replacing the shared catalogue. It composes the
registration validators above. `CayuApp` captures the public registration site,
supplies configuration defaults and keeps application admission around refresh.
The registry shares the application admission gate so shutdown prevents new MCP
claims and waits for admitted work before releasing existing claims. Notification
refreshes enter through that same admission boundary. Manifest and
isolated replay readers use the registry's current publication; replay installs
its isolated declarations without claiming live MCP sources. The registry can
also be composed directly without importing the application or execution
controllers by supplying an admission gate and its other explicit dependencies.

`ApplicationProviderRegistry` owns validated provider declarations, the default
provider and model-pattern matching. Registration snapshots routing patterns,
usage dialect and secret-free execution identity while retaining the live
provider for execution. `CayuApp` supplies the public registration provenance
and delegates registration and lookup. Manifests and scaffolding read the
registry; manifests use its matching rules when describing ambiguous routing.
Isolated replay installs copied declaration maps with recorded providers while
preserving admitted identities and the default. The registry composes directly
with a secret redactor, without importing application or execution controllers.

`ApplicationEnvironmentRegistry` owns environment and factory declarations,
explicit default selection, artifact-store identities and the session-closure
inventory built from those declarations. Both registration paths validate the
prospective closure coordinator before publishing any environment, artifact
store or default. Shared artifact stores remain deduplicated by identity;
qualified closure adapter identities and knowledge-before-artifact ordering
are preserved. Metadata inspection copies declarations without materializing
factories. The component composes directly with a session store, redactor,
clock, optional knowledge store and closure adapters. `CayuApp` supplies those
dependencies and public registration provenance. Runtime materialization,
idle-resource release and shutdown keep their existing owners.

`_application_task_creation.py` owns task creation and work-contract publication
and lookup. Its operations take explicit task-store, session-store and redactor
dependencies, without importing the application or execution controllers. They
validate requests, resolve invocation provenance and authenticate store results,
including exact contract identity and scheduled creation replay. Ordinary tasks
remain usable without work contracts. Contract-bound mutations reuse the existing
cancellation-quiescent store boundary; native transactions and scheduling keep
their existing owners. `CayuApp` retains the public signatures and lifecycle
tracking and releases request references before awaiting the operation so
rejected sensitive input is not retained in its traceback.

`_application_context_views.py` owns completed-view publication, ownership
transitions, selection and authenticated readback. Its functions receive the
session store, participant coordinator and session-identity resolver explicitly.
Publication composes the existing historical projection and resource owners;
views without resources need no environment or agent resolvers. Native stores
retain snapshot capture, exact replay and transaction checks. `CayuApp` supplies
registrations and projection hooks and keeps lifecycle tracking around each
complete operation. The component can be used without constructing an application
or loading execution controllers.

`runtime/_event_watcher_delivery.py` owns watcher batch paging, claims, cursor
reconciliation and result collection. `dispatch_event_watchers` composes explicit
store resolvers, redaction and event projection with `EventWatcherSupervisor`,
which owns each renewable delivery and retained cleanup. Store resolvers preserve
lookup timing across awaits. Batch dispatch and supervision can be used without
an application or execution engine. `CayuApp.run_event_watchers` supplies those
parts and retains public admission; application drain/shutdown keeps resource
ownership until retained deliveries settle.

`_application_accounting.py` owns session and causal-budget usage/cost readback
with explicit session-store, identity-resolution and identifier-projection
dependencies. It composes native accounting snapshots, session pagination and
the existing pricing aggregation. Stores retain incremental reads and sequence
boundaries; pricing rules retain their existing owner. `CayuApp` keeps the public
reporting methods and lifecycle tracking. HTTP usage responses compose the same
snapshot and projection functions, retaining generation/sequence evidence for
ETags without calling private application reporting helpers.

`_application_attention.py` decides which human-attention handoff a `CayuApp` owns:
one passed in code, else one configured by `CAYU_ATTENTION_HANDOFF_URL` and
`CAYU_ATTENTION_HANDOFF_TOKEN`, unless the application composes the handoff's sink
itself. `CayuApp` binds it as the last step of construction and exposes it as
`human_attention_handoff`; the server runs its repair loop.

```text
CayuApp
  -> RuntimeEventWriter
  -> SessionControl
  -> RunLimitController
  -> EnvironmentLifecycle
  -> ModelStepExecutor
  -> ToolRoundExecutor
  -> DurableSubagentCoordinator
  -> RecoveryOwnership
  -> SessionFinalization
  -> PendingToolRoundRecovery
  -> ModelCompletionRecovery
  -> ExecutionProfileClassifier
  -> SessionFork
  -> SessionPreparation
  -> SessionInterruptionCleanup
  -> SessionInterruption
  -> SessionEngine
  -> WorkAttemptExecution
  -> IncompleteSessionRecovery
  -> RecoveryCoordinator
  -> SessionRecovery
  -> WorkAttemptCoordinator
  -> QueuedDispatchCoordinator
```

`SessionEngine` owns execution, queued-message delivery and model/tool loop
decisions. Its before-stop policies and model-step limit stop, and the pure
helpers its run, resume and turn loop read, live in `runtime/_session_run/`.
`SessionRecovery` owns
startup recovery, abandoned-run recovery, and public resume orchestration above
the engine. Resume prepares and validates its inputs before recovery, retains its
budget snapshot, then enters execution after recovery settles.

`SessionFork` owns independent child creation: source admission and expired-owner
fencing, prompt succession, profile selection, atomic publication, cancellation
settlement and exact replay. `CayuApp` composes it directly and retains public
request authority, secret detachment and event projection. The fork owner imports
without the application or session engine and uses the existing native store
transactions. A committed child's exact replay can survive deletion of its parent.

`ExecutionProfileClassifier` owns the reuse, adoption and authority decisions shared
by fork and resume. Session discovery initialization and validation live in
`_session_tool_discovery`; ordinary task admission lives in
`_task_execution_admission`. Each entrance calls these shared parts at its existing
admission and publication boundaries.

`RecoveryCoordinator` owns paused continuations and manual outcome reconciliation.
The invocation settings a continuation restores from its pending record are pure
functions in `runtime/_manual_recovery/effective_settings.py`.
`IncompleteSessionRecovery` owns incomplete-session inspection and repair;
`ProviderDispositionRecovery` settles accepted provider decisions and their exact
continuations. These owners call the engine's execution operations directly.
`RecoveryAdmission` owns the shared claimed transition and cleanup handoff.
The engine has no dependency on these continuation coordinators.

Compaction lives in `runtime/_compaction/`. `SessionCompaction` owns explicit
compaction: admission, session-operation claims and heartbeats, provider dispatch,
budget settlement, checkpoint publication, and replay. The engine retains request
preparation, participant authorization, and the public event-stream boundary.
`AutomaticCompaction` supplies stores, accounting, event publication, and retained
write ownership. Its `AutomaticCompactionRun` owns each context build's compactor
dispatches and completion evidence, including overflow recovery and cancelled
builds. Both entrances use the same dispatch-identity ledger; explicit compaction
retains its operation step, while each automatic provider call gets an independent
model step that can be settled without completing the assistant turn.

The entrances keep their distinct durable authority: explicit compaction uses a
session-operation claim; automatic compaction uses model-completion stages,
including the existing borrowed-stage path after context overflow. The package's
recovery functions validate saved compaction accounting and reject promoted
completions without a durable context checkpoint. Generic stage recovery retains
stage validation and promotion. Application drain and shutdown wait directly on
both compaction owners. These parts import without the application, session
engine, model-step executor, or model-completion recovery coordinator.

`RecoveryOwnership` owns one claim-worker registry, lease renewal, and supervised
cleanup. Live execution, continuation recovery, and terminal finalization share
that instance. Borrowed claims retain their original owner and worker lifetime.
`TerminalEvidenceReader` inspects evidence without acquiring ownership;
`TerminalEvidenceFinalization` composes it with the shared claim owner.
`SessionFinalization` owns interruption, limit stops, interaction terminal
transitions, and abandoned-run finalization. `TerminalEventPublication` owns
terminal event replay and hook delivery. These parts can be imported without
the application, execution engine, or continuation coordinators.

`WorkAttemptCoordinator` owns application work-attempt admission, execution
claim checks and renewal, recovery, and proposal publication. It owns one
process-local execution identity and refreshes it after a process fork. TaskStore
retains durable claim and receipt authority. `WorkAttemptExecution` owns runtime
admission, execution election, interaction-start handoff, invocation closure and
exact release/recovery evidence behind the coordinator's `WorkAttemptOperations`
interface. It enters the ordinary turn loop through one typed execution callable;
admission, replay and settlement do not require the concrete session engine.
`CayuApp` supplies current-store access, run defaults, public-session resolution
and the checkpoint guard, and keeps admission/tracking and request detachment at
its public entrances. The verified worker can still acquire an acknowledged
recovery claim, maintain its heartbeat, and resume recovery separately. The
coordinator can be composed without importing the application or concrete engine;
its collaborators provide execution, recovery, and checkpoint contracts.
The verified worker uses `CayuApp.work_attempt_execution`, a typed interface to
the same execution instance, for admitted-attempt settlement and evidence reads.

`SessionPreparation` is shared by ordinary runs and work-attempt admission. It
resolves model routing, validates task authority and tool grants, and freezes
prompts, budgets and execution profiles before session creation. It retains the
stores and runtime collaborators supplied at composition. Interaction-start
events and work-attempt source fingerprints use shared lower-level constructors,
so ordinary execution and governed admission retain the same durable identities.

`SessionTaskLifecycle` owns linked-task attachment, continuation authority,
completion and setup-failure settlement, and exact failed-task replay/recovery.
Application, execution and recovery callers compose the same instance with the
captured session/task stores and existing publication collaborators. Its operations
do not import or call the session engine.

`SessionOutcomePublication` sequences successful completion, completion-critical
workspace finalization, approval/input/foreground pauses and ordinary failures.
It composes the existing interaction finalization, terminal-event/hook publication,
environment and task owners. The engine supplies current runtime bindings at the
outcome boundary and shares only its invocation-local session/task progress, so
updates remain visible across streamed events and exceptional exits. Turn
scheduling, deferred transcript materialization and cancellation supervision stay
with their existing owners. Deferred transcript materialization is supplied as an
explicit operation; outcome publication retains no engine reference.

`SessionInterruptionCleanup` settles durable interruption, closes pending tool
rounds and supervises finalizer awaits. It retains the original failure, later
control signals and task cancellation counts while cleanup finishes. Authenticated
provider and billing cancellation detachment lives with this owner and is shared
by execution and recovery. The component uses the captured store and existing
finalization, recovery and tool-round owners without importing the engine.

`SessionInterruption` owns explicit stop requests, including active-run handoff,
offline provider cancellation, approval/input supersession and exact interruption
replay. It composes the existing session control, terminal evidence, finalization
and publication components directly. The application routes public stop requests
to this owner and retains request authority and event projection. The background
interruption coordinator owns cascade status and marker clearing alongside its
existing durable claim, renewal, failure and completion operations. These paths
do not require the session engine. Ordinary run/resume admission, turn scheduling
and run-fence lifetime remain with execution.

`QueuedDispatchCoordinator` owns the session side of durable queued dispatch:
request preparation, frozen profile and session-instance validation, execution
or exact terminal replay, settlement classification, and receipt acknowledgement.
`TaskStoreDispatcher` retains queue leases and task terminalization; session stores
retain atomic checkpoint mutations. `SessionEngine` provides profile resolution
and execution, and `DurableSubagentCoordinator` retains prepared-child authority.
The coordinator takes explicit collaborators and can reconcile persisted queue
receipts without importing the application or concrete engine. `CayuApp` composes
these parts and keeps dispatch admission and stream cleanup at its entrance.

`ProviderOperationCancellationOwner` owns durable provider cancellation claims,
lease renewal, cancellation evidence, accounting handoff and exact claim release.
Live execution and recovered interruption share this owner through
`ModelStepExecutor`. It composes the existing `ProviderOperationCancellationLifecycle`,
which retains process-local task admission, deduplication and shutdown ownership.
The durable owner receives explicit store, event writer, budget controller and
recovery-context reader dependencies. The reader validates the stage on each use;
the owner does not cache authority or change backend transaction boundaries.

`ProviderOperationRecoveryOwner` owns exact start recovery, reconnect/retrieval,
saved stream-progress reconciliation and recovered completion publication. Live
execution shares its progress publication boundary and the same cancellation
owner. Completion contracts, completion delivery, stream validation/event
projection and hosted tool-discovery preparation live in independent runtime
modules used by both execution and recovery. Consumers import these parts from
their owning modules; the executor composes the operations and retains the
imports it uses. The executor wires the recovery owner's store, event writer,
run-limit controller, redactor, clock and cancellation owner. Live retry decisions
remain with the executor.

`ProviderOperationStartOwner` owns background-provider dispatch, exact start
identity publication, bounded cancellation settlement and late acknowledgement
reconciliation. It shares the existing cancellation lifecycle and retains its
late reconciliation tasks. Run-local admission, notification consumption and
context-exposure callbacks preserve the caller's authority; the start owner
orders these boundaries around dispatch and publication. Its per-attempt state
records observed effects even when startup raises or closes, so the executor's
stream cleanup retains the exact operation, stream and durable-identity status.

`LiveModelAttempt` owns one live model attempt from provider-stream consumption
through response construction, cancellation cleanup and completion publication.
It composes the existing startup, cancellation and recovery owners with explicit
store, event writer, session control, redactor and clock dependencies. Run-local
authority callbacks preserve their dispatch and publication order. The model-step
executor delegates the complete attempt and retains request preparation,
observation and retry/failover scheduling. `ModelStepRun` selects the context policy
and delegates compaction and context-outcome publication to `AutomaticCompactionRun`.
Live authority validation and budget-stop decisions remain at the model entrance.

`TerminalEvidenceFinalization` owns terminal-evidence inspection and crash repair,
as well as live claim transfer, exact renewal, heartbeat-monitored preparation and
streamed completion. Recovery and the engine share one instance. It uses
`RecoveryOwnership`'s claim supervisor, cleanup supervisor and worker registry, so
closing an observer cannot release a claim while its work is still active. Repair
retains exact event identity, redaction and marker cleanup. Approval/round checks
come from `_approval_support.py`; user-input authority remains with its evidence owner, and recovery claim
acquisition remains with `RecoveryOwnership`. Shared claim records live in `_recovery_claims.py`.

Request and interrupted-run lifetimes in `_terminal_finalization_lifetime.py` own
preparation, claim handoff, heartbeat shutdown and settlement. They reuse
SessionControl's task-bound handoffs and select execution under the existing
supervisor. Borrowed work runs inside its original recovery worker and cannot
release that worker's claim. `SessionFinalization` supplies interruption policy and terminal publication;
the lifetime supplies the session authenticated by its final renewal.
Evidence inspection and claimed crash repair remain independently usable.

`ToolRoundExecutor` delegates ordinary tool-round publication to
`DurableToolRound`. The owner reserves capacity for private terminal stages before
dispatch, retains the round's lifecycle evidence, and publishes staged results in
model order after secret scopes are sealed. It then commits the transcript and
checkpoint together, retaining the exact request for acknowledgement-loss replay.
The execution caller supplies policy decisions, tool execution and result hooks.
It does not prepare the final publication request or manage individual stage
leases. Closing the ordinary publication stream closes its active terminal hook
stream before returning.

`ToolInvocation.execute()` in `runtime/_tool_invocation/invocation.py` owns one
call from admission through terminal delivery. Ordinary rounds and recovered
approval/input continuations drive the same instance. Its stream preserves
started events, runner and proxy evidence, hook events and the terminal outcome.
The existing low-level tool runner retains outcome classification and process
isolation; it also remains usable independently of the invocation owner.

The invocation composes independently usable components in
`runtime/_tool_invocation/`. `ToolInvocationHooks` owns before/after hook execution
and safe hook evidence. `ToolTerminalPublisher` owns result limits, projection,
deferred staging and terminal delivery, sharing one publication governor with
the durable round. Live execution and recovered continuations use the same
components; detached projection work remains visible to environment cleanup.
`runtime/_tool_result_projection.py` owns strict projection/reference parsing,
current-registry content preparation and final byte/token accounting. Event and
transcript containers use the same typed preparation through the thin adapters
in `runtime/_tool_result_adapters.py`. Events retain a validated projection record;
transcript messages retain validated artifact references without a projection
record. Event accounting waits until the other terminal policies finish.
Runtime message admission supplies positively validated references, controls and
execution lineage to generic redaction. Untrusted ingress strips runtime authority
before redaction; matching application-authored JSON cannot opt into the runtime
path. Provider requests, retries, deferred input and recovery already converge on
these publication boundaries. Preparation does not execute tools or write artifacts.
Policy invocation, artifact persistence and authority issuance remain with the
existing policy and terminal publisher; durable formats are unchanged.
`ToolInvocationAdmission` owns targeted-tool resolution, policy/taint evaluation
and durable approval pauses. Round planning and individual invocation admission
use the same component without depending on dispatch or terminal persistence.
`ToolInvocationResources` binds the call's workspace, runner, knowledge, browser
and secret access, including durable operation authority. Workspace evidence
capture lives alongside it and is shared with recovery and checkpoint settlement.
Neither component dispatches the tool or depends on the round executor.
`InvocationEvidence` retains runner completion detail until secret registration
closes. `ToolInvocationDispatch` refreshes exposure, binds auxiliary inference,
prepares external effects and invokes the existing tool runner. It retains the
effect record when dispatch admission refuses the call, so settlement can use
the original atomic effect transition.
Cancellation context is attached through one helper, retaining the call identity,
current redactor and existing cancellation counts. Ordinary terminal delivery
uses `ToolTerminalPublisher.emit`; native effect-refusal settlement retains its
atomic transaction. Workspace observation remains within the invocation lifetime.

`SessionFinalization` also delegates ordinary round closure after a run limit to this
owner. It retains completed effects, publishes skipped results for unstarted
calls, and commits the round using the same publication operation. A repeated
closure reads the existing receipt and transcript. Cancellation remains observable
after publication and deferred input materialization. Only live execution creates
dispatch state.

`PendingToolRoundRecovery` owns interruption snapshot validation, missing-result
selection, and recovered round publication below execution. It composes the same
invocation and durable-round owners. Interruption captures
the transcript cursor before settlement; publication retains that cursor as its
concurrency fence. The owner completes the assistant's secret projection, restores
staged capacity, publishes safe terminals, and commits through the shared
exact-replay operation.
Recovered terminal events reach the caller after commit and deferred input
materialization. An error while consuming a terminal hook closes that hook stream
before returning. Missing-result selection skips recorded and staged calls,
retains blocked results for unexposed calls, and synthesizes unknown outcomes
only after reconciliation permits closure. Pending-round recovery resolves
native operations, external-effect journals, and child sessions.
`WorkspaceObservationRecovery` validates and repairs workspace observations
through the existing native operations and artifact writer. It retains bounded
artifact reads until shutdown can safely release their resources.
An uncertain external effect retains its reconciliation fence. Selection and
publication use the same round owner without authorizing a second tool execution.

Execution, continuation and recovery share `load_pending_tool_round` in
`_tool_round_recovery.py` for fresh loads followed immediately by round parsing.
It returns the exact
checkpoint snapshot and its detached validated round together, so publication
uses the input it checked. Each call performs one store read with the caller's
current redactor, rejection-consumption policy and runtime-session provenance;
it retains no cache. Checkpoint transforms, reads with deadline handling, and
callers already holding a shared or copied snapshot keep using the synchronous
parser at that same boundary.

Live and recovered structured-output tool rounds also publish through
`DurableToolRound`. Live execution validates the original provider arguments and
checks the result against the durable validation snapshot; recovery uses that
recorded snapshot. The owner binds validation and retry events to the same atomic
transcript/checkpoint publication. It retains the distinct live and recovery event
order and returns live cancellation to session control before auxiliary events
reach the caller.
The session engine selects model-step limits and retry scheduling;
`SessionFinalization` performs the resulting terminal transitions.

Approval and user-input continuations use the owner's private
`ToolRoundContinuation` phase. It restores reserved capacity, retains per-call
hook modes, seals secret snapshots, fences stages left by earlier attempts and
publishes terminals in model order. The phase preserves the distinct paused-round
staging rules. Closing its publication stream closes the active result stream
before returning. Unpublished durable stages retain their capacity for recovery.
`PausedToolRound` binds that phase to the shared invocation owner for approval
and user-input continuations. It prepares staging, publishes supplied results,
closes calls without executable policy authority and dispatches authorized calls
with the same round identity, secret scope and timing. Typed approval/input pause
values preserve their different event and idempotency identities.
The recovery coordinator validates grants and answers, selects recorded outcomes,
and owns the exact pending-action closure. Approval rechecks remaining budgets;
user input retains its pause-time projection. Their receipt checks, deferred-input
handling and failure settlement remain distinct. Both hand off through
`SessionEngine.continue_run`, which checks participant, task, and resource
authority before advancing the continuation stream.
`ResourceSessionStream` supplies the same resource guard to application and
engine entrances. It reads the current policy after loading the durable session
binding, preserving revocation checks before continuation execution.

`ContinuationEnvironment` composes the existing environment lifecycle for both
paused continuations and manual approval/input recovery. Reconnection and binding
are separate phases, so each entrance keeps its resolution checks and resume
publication in the required order. The component retains the returned environment
before rebinding invocation authority and exposing result events; failure and
abandonment cleanup use that current state. Typed callers retain their error
settlement rules. After exact pause closure, approval and input share construction
of the engine handoff while keeping ownership of the returned event stream.

Approval/input resolution and manual-recovery admission also share frozen
profile validation and context reconstruction before their typed claim
transactions. Preparation checks native structured output and secret-scope
compatibility in the same order, retaining the checkpoint profile separately
from the authenticated context's rebound profile.

`ManualRecoveryPublication` retains the preassigned result event and acknowledged
append state for manual approval/input recovery. It shares persistence readback
and diagnostic projection after an append or delivery failure. The shielded
readback operation is also usable by ordinary tool-round recovery. Typed callers
retain cancellation cleanup, interruption policy and exact resolution authority.

`DurableToolRound` reads fresh checkpoint state for each observation and uses the same
source snapshot when preparing final publication. It does not cache validation
across checkpoint writes. Shared staging, projection and receipt algorithms keep
their existing authority and cancellation checks. The recovery coordinator no
longer constructs the private staging coordinator. Session-level interruption,
manual outcome reconciliation and approval resolution retain their existing owners.

`DurableSubagentCoordinator` owns the staged parent seed, child-session, queue-task,
receipt, and restart-reconciliation handoff for task-backed subagents. The application
facade and task dispatcher reach it only through narrow preparation, settlement, and
acknowledgement operations.

`CayuApp` constructs the lower owners first, then execution, then continuation
recovery. Registration resolvers and clocks remain explicit collaborators.
Recovery does not route through application methods to reach private execution
operations. `DeferredInteractionInput` materializes queued input for live and
recovered rounds through the same store operation.

`AssistantModelPublication` owns the shared assistant-result commit used by live
model execution and provider-operation recovery. It prepares the pending tool
round and model-step pointer, completes and promotes the exact durable stage,
then delivers the persisted completion event. Its replay and cancellation rules
remain within that operation. `CayuApp` constructs one instance from the session
store, event writer and secret redactor; recovery binds saved invocation settings
directly to it without calling back into `SessionEngine`.

`ModelCompletionRecovery` owns saved model-stage inspection, dispatch preflight,
provider reattachment, exact stage promotion, budget reconciliation and validation
of an already-published model/tool boundary. The engine, continuation coordinator
and recovery planner use this component directly. Provider recovery composes the
model-step executor and assistant publication owner without an application
forwarder.

`ManualModelCompletionRecovery` owns explicit settlement of an ambiguous model
dispatch and terminalization from durable evidence without registrations. It
keeps budget settlement, terminal election, exact replay, claim renewal and
cleanup together. The public application entrance and abandoned-dispatch recovery
call this owner directly. Its captured store, profile validator, registration
resolvers, budget controller, event writer, environment lifecycle and recovery
ownership are explicit dependencies; it does not depend on session turn execution.
Shared terminalization inspection and plan authority remain in
`_durable_model_terminalization.py` for recovery planning.

`ExecutionProfileContinuation` validates saved execution settings for both live
execution and recovery, including exact profile rejection and queued-interaction
handoff repair. Its process-local policy identity registry is shared by all
engine entrances. `UserInputRecoveryEvidence` authenticates opening, closure and
supersession receipts for model recovery, continuation and terminal finalization.
These parts preserve the existing store protocols; recovery and finalization
retain their claim supervision and cleanup lifetimes.

### Session records and terminal evidence

`sessions/records.py` owns session, event and transcript records, session status,
runner-observed event identities, the pending-action session projection, session ID
bounds, session creation and runtime identities, instance fingerprints, bounded
state and invocation snapshots, and session copy and provenance readers.
Applications can construct and validate these values without loading concrete
stores. Existing public imports resolve to these same definitions.
Status-conflict errors, allowed-status validation, checkpoint transform contracts
and user metadata copying/replacement share this owner. Replacement preserves
runtime-owned metadata inside the caller's existing locked store operation.

`sessions/terminal_evidence.py` owns bounded terminal-session snapshot contracts,
limits, error codes, classification, copying and exact byte accounting. It composes
the run-operation marker parser and terminal-event classifier in
`sessions/_terminal_evidence.py`. These rules can validate a snapshot independently
of a store; native stores retain authorization, locking, queries and atomic reads.
Runtime retains terminal publication and recovery orchestration.

### Session fork contracts

`sessions/forks.py` owns fork source snapshots, execution-profile relationships,
accepted profile-decision evidence, detached fork acknowledgements and
prompt-transition receipts. Its fingerprint, validation, copy and system-prompt
replacement rules compose with session records, message values and profile
contracts without loading concrete stores or runtime execution. Fork admission,
checkpoint authorization and atomic child creation remain with their existing
runtime and backend owners.
Shared fork source, profile, event-evidence and copied-checkpoint validation also
live in this owner. Stored model-selection reads compose the existing
`sessions/_execution_profile_checkpoint.py` rules; they do not authorize dispatch.
The initial-invocation request fingerprint belongs to `sessions/requests.py`.

### Session request contracts

`sessions/requests.py` owns run, resume, compact, interrupt and fork requests with
their validation, input-evidence composition and detached copy rules. It uses
existing message, budget, profile, loop-policy and tool-completion contracts
without loading session stores or execution orchestration. The private authority
values checked during copying share this owner, preserving exact token identity
and rejecting forged or mismatched handoffs. Invocation/task attachment and
session-instance allocation and authentication compose these same capabilities in
the request owner. Authenticated initial-transcript handoffs and resume transport
metadata also compose here, keeping runtime tracing separate from semantic input.
Store-scoped provenance derivation retains its authorization
checks in the session-store path. Creation-claim authentication composes
these values in `sessions/creation_claims.py`; runtime admission and native
operations retain their existing owners.

### Session creation claims

`sessions/creation_claims.py` owns bounded creation references, their secret keys,
claim attachment/binding and authentication against durable session evidence.
These rules compose request, invocation and transcript-input contracts without
loading session stores or execution orchestration. `sessions/requests.py` owns
the prerequisite request attestation, prepared-authority inspection and private
lifecycle fingerprint. The existing `sessions/authority.py` owns shared raw digest
validation, preserving the same checks used by durable record readers. Callers
retain atomic creation, native transactions and recovery sequencing.

`sessions/creation.py` owns prepared work-attempt creation attestation and assembly
of deadline, profile, build-provenance and tool-ceiling metadata. Shared profile
admission/rejection, runtime identity adoption and model-transition validation live
in `sessions/_execution_profile_rules.py`. These owners return checked, detached
material; the memory and native stores retain the complete atomic operation.
Their event preparation uses `sessions/event_delivery.py` for authority stripping,
trusted restoration and batch validation, preserving the export-publication gate.

### Session invocation and interaction rules

`sessions/_interaction_transitions.py` owns invocation admission, queued profile handoff,
interaction transitions and their input validation. These values compose the
checkpoint mutation contracts in `sessions/_checkpoint_mutations.py` and the
stage-settlement contracts in `sessions/_model_completion_publication.py`.
Creation and continuation use the same private `_InteractionAdmission` value:
validated identity, optional start event, detached source messages and the deferred
source decision. Its fields and message sequence are immutable; the receiving
store operation owns the copied event and message payloads.
The stores retain atomic admission, status checks and checkpoint publication.
`sessions/interactions.py` retains lightweight lifecycle summaries without
loading invocation admission, execution profiles or checkpoint mutation rules.

The pending-action owner shares typed headline classification with lifecycle
finalization: approval takes precedence over user input, then tool recovery.
The lifecycle adapter retains its published `tool_recovery` label and separate
child, external-wait and provider-operation states. A headline never authorizes
resolution: the pending-action projector still validates all checkpoint candidates,
rejects contradictions and matches event/ledger evidence before exposing an action.
A pending tool round may be automatically replayable and need no manual action.

`sessions/_invocation_scope.py` owns task-local run fences, transferable fence
ownership, interaction attribution and retained settlement context. Its context
variables move with their readers and writers, preserving exact owner identity
and retirement across copied task contexts. Durable evidence belongs to
`sessions/_interaction_receipts.py`: receipt reconstruction, digest checks,
incarnation and epoch validation, recovery claimant checks and exact release
replay. Runtime invocation dispatch and cleanup keep their existing owners.

`sessions/_access_rules.py` owns bounded access policies and query/creation
scopes. `sessions/access.py` composes those rules with a store through
`ScopedSessionAccess`. Creation provenance in `sessions/creation.py` uses the
same scope rules inside the caller's atomic create operation. Policy validation
and provenance derivation can be used without importing a store implementation.

### Runtime publication contracts and validation

`sessions/_runtime_publication.py` owns publication requests, receipts, results,
bounded event references and their content identities. Protected operation-record
keys and compare-and-set mutations live in `sessions/_operation_records.py`.
`sessions/_checkpoint_mutations.py` builds and applies checkpoint diffs; bounded
root-field evidence and run-fence values use `sessions/authority.py`.

`sessions/_runtime_publication_rules.py` prepares detached publication material,
captures the caller's checkpoint codec, builds and reconstructs exact receipts,
and validates replay against durable transcript and event material. The codec
scope, schema stamping and writer projection belong to
`sessions/_checkpoint_publication.py`.

Domain validation remains separate: `sessions/_tool_round_publication_rules.py`
checks tool lifecycle, grouped results, structured output and pending-round
authority; `sessions/_user_input_publication.py` checks pause/open/close authority;
`sessions/_workspace_observation_publication.py` checks workspace lifecycle,
artifact and checkpoint evidence. These rules can be exercised without a concrete
session store. Runtime callers retain sequencing, while each store keeps the
complete authorization, snapshot, validation and publication operation inside
its existing lock or transaction.

### Model-completion stage contracts and rules

`sessions/_model_stage.py` owns stage requests, dispatch and settlement records,
recovery fences and outcomes. `sessions/_model_stage_rules.py` owns preparation,
durable record reconstruction, dispatch and settlement validation, abandonment,
promotion and exact replay. `sessions/_model_stage_publication.py` validates the
completion material, including assistant-turn and compaction evidence.

`sessions/_model_failover_rules.py` reconciles predecessor evidence and validates
admission and preparation checkpoints. Live admission construction and provider
execution remain in runtime. Stage-dependent queued handoff reconciliation lives
with interaction receipts in `sessions/_interaction_receipts.py`. Protected
operation namespaces, exact stage-release values and atomic session-operation
publication values use `sessions/_operation_records.py`.

These parts accept explicit records and snapshots and can be used without a
concrete session store. Each backend retains authorization, locking, transactions
and the complete prepare/apply operation. Public imports continue to resolve to
the canonical records and rules.

### Shared delivery, child lifecycle and closure rules

Completion-event reservations live with checkpoint preservation, and exact first
attempt delivery validation lives with event delivery contracts. Queued dispatch
receipt retention, acknowledgement and run-event identity use
`sessions/_terminal_evidence.py`; initial transcript publication and queue
finalization reuse the checkpoint publication and completion finalization owners.

`sessions/_child_lifecycle_rules.py` derives current child observations and exact
notification consumption from the existing child contracts and supplied records.
`sessions/_closure_records.py` owns bounded native-record collection, protected
effect validation, recursive plan identity and closure replay/progress checks.
Lineage and terminal evidence modules own the corresponding deletion guards.
These parts can be composed without loading session stores or runtime execution;
stores retain snapshot collection, authorization, clocks, locking and transactions.
The runtime closure coordinator composes the same closure rules.

### Session query contracts

`sessions/queries.py` owns session listing and aggregate filters, label selectors,
ordering, detached query copies and keyset cursors. It composes the records owner
and can filter and page session records without a store. Public imports resolve
to these definitions. Native stores retain authorization, event-aware filtering,
clock sampling, locking, SQL and transactions.

`sessions/event_queries.py` owns event query contracts, validated copies and pure
record selection. Store authorization and session-aware event filtering stay in
the stores; the query module requires only event and record contracts.

`sessions/transcript_queries.py` owns retained-row pages, snapshots and queries,
exact retained-cursor validation, bounded text and thinking-content projections,
and lexical search contracts. It also owns the shared tokenizer, document encoding,
scoring, query-scoped search cursors, and isolated fork-transcript validation and
hashing. These values and rules compose without loading session stores.
Native stores compose these rules with their existing transcript queries and
indexes; index maintenance, schema validation and atomic reads remain store-owned.

`sessions/transcript_input.py` owns deferred input, its durable payload codecs,
authenticated replacement checks, detached message copying and initial-transcript
prefix validation. It also owns fresh-input evidence parsing, canonical input and
system-prompt fingerprints, and the caller-input peer-content restriction. These
rules can validate and identify input without a session store. Runtime admission
retains the authority that binds a request to
its session; stores compose these pure rules inside their existing publication
transactions. Public transcript contracts retain their supported imports and saved
pickle references.

### MCP manifest history

`sessions/mcp_manifest_history.py` owns accepted MCP manifest records, bounded
hashed tool evidence, baseline/publication results, stored-baseline decoding and
publication-state consistency checks. These contracts and pure rules are usable
without session stores or runtime execution. Store preparation retains event
sanitation; runtime policy decisions and native atomic publication remain with
their existing owners. Each backend applies the shared checks inside its existing
lock or transaction, together with generation fencing and event persistence.

### Session control contracts

`sessions/messaging.py` owns queued-message requests, inspection and delivery
records, bounded lifecycle authority, and pure copy, input and rejection rules.
These values compose without session stores. Applications authorize access;
`SessionStore` owns queue admission, freshness checks and terminal mutations.

`sessions/event_delivery.py` owns durable event claims, delivery records,
portable error bounds and operational health projections. Its shared SQL builders
preserve the same classification as the in-memory projections. Stores own lease
mutations and transactions; delivery workers own invocation and retry scheduling.

`sessions/recovery.py` owns incomplete-session recovery requests, results and
copy rules alongside the registered-application recovery planning contracts.
Callers can construct bounded requests and interpret recovery actions without
loading stores. Claim acquisition, repair and execution remain in runtime owners.

### Session discovery

`sessions/pending_action_contracts.py` owns bounded pending-action queries,
discovery records, issue reports and result-size limits. It composes session
records without importing stores or approval-resolution machinery. The existing
`sessions/pending_actions.py` classifier derives actions from checkpoint and event
evidence; native stores retain candidate reads, authorization and transactions.

`sessions/topology.py` owns bounded ancestry and child-branch contracts, parent-bound
cursors, cycle checks and response-node allocation. Stores supply bounded records;
the shared builder preserves branch order and continuation without reading stores.

`sessions/lineage.py` owns minimal direct-child lineage records, origin-event
identities, detached queries and parent-bound cursors. It reuses topology's bounded
text validation; fork execution and native lineage reads stay with their owners.

### Session summaries

`sessions/summaries.py` owns stored-session outcome, event-summary and operational
snapshot contracts. It derives outcomes from durable records, preserving interaction
boundaries and detached event details. Stores retain authorization and atomic reads;
the streaming `sessions/outcomes.py` API retains its separate runtime composition.

`sessions/usage.py` owns usage-rollup queries and the complete bounded event-record
aggregation. It retains candidate selection, exact re-aggregation, group remainders
and pricing-input collection. Memory stores supply repeatable records under their
existing read boundary; SQL stores reuse the query contract with native aggregation.

`sessions/inspection.py` owns bounded inspection records, label/event retention
limits and the shared usage fold. It composes usage rules and the pending-action
enum in `sessions/records.py` without importing store implementations. Native
inspection queries, pagination and pending-action evidence validation remain with
their existing store owners.

### Session checkpoint evidence

`sessions/_checkpoint_preservation.py` owns callback-visible checkpoint copies,
protected-root preservation and the shared lifecycle/workspace authority scopes.
The runtime adapter and native stores use this same owner, which composes the
existing browser, producer, continuation and collaboration-export rules and the
schema decoder in `sessions/checkpoints.py`. Callback state stays detached and
restored private roots count toward the full document limit. Runtime admission
checks and native memory locks, SQLite writer transactions and PostgreSQL
transactions remain with their existing owners.

`sessions/_checkpoint_transforms.py` composes schema decoding, detached callback
input, output validation, protected-root preservation and version stamping. It
supports ordinary, store-time and operation-publication callbacks using the
existing session contracts. `runtime/_checkpoint_store.py` applies those shared
transforms while retaining runtime dispatch and store capability checks.

`sessions/_checkpoint_publication.py` owns publication request stamping and
checkpoint decode, encode and writer-schema mutation projection. It reuses the
canonical publication records and decoder; the runtime adapter selects this
composition through the existing task-local codec scope. Native stores retain
the atomic publication, validation and persistence boundary.

Pending tool-round loads can consume a fresh, privately owned runtime checkpoint
decode once, then copy only the round for their detached result. Standalone
readers still validate the complete input; secret and session-provenance checks
run with every read's current context. No runtime checkpoint cache is added.

`providers/retry_policy.py` owns immutable retry configuration, its default status
codes and the policy validation helper. Saved tool rounds, approvals and runtime
share the same policy class. Supported root and runtime imports resolve to that
class; retry classification, suppression, backoff and execution remain with their
existing runtime owners.

`execution_units.py` owns shared model-step, model-attempt, tool-round and
budget-limit identities, including ID generation, validation, copying and removal
of caller-supplied authority fields. Checkpoint readers, approvals, budgets, native
stores and runtime use the same records without importing execution owners for
these contracts. Supported root and runtime imports resolve to those same objects;
runtime dispatch and native transactional validation retain their current owners.

`_event_schema.py` owns event payload policies, the shared schema registry and
private linkage reads. It can inspect event identity without importing execution
or store owners. Pending-action evidence and runtime projection share its registry.
Retry-decision data lives in `providers/_retry_decision.py`; workspace path records
and their schema fields live in `workspaces/_revision_records.py`. Supported public
imports resolve to those same classes. Tool-result schema metadata lives beside
its attestation code in `tools/_shared_artifact_result_schema.py` and
`tools/_web_access_result_schema.py`. Runtime retains event redaction, publication,
delivery and retry execution; tool-result attestation retains its authority checks.

`sessions/_completion_finalization.py` owns the saved cleanup marker key, reader
and validation, including detached results and the encoded byte limit. Session
queue publication and runtime recovery share this component without importing
environment lifecycle execution to read the marker. Reading validates evidence;
native stores retain transaction and authority checks, and runtime retains
environment allocation, cleanup and recovery decisions.

`sessions/_tool_call_evidence.py` owns the shared event scan used by pending-action
queries and runtime recovery. It matches pending calls, classifies starts and
terminal evidence, and detects conflicting or manually reconciled history.
Callers supply scope predicates and terminal validation; runtime retains outcome
reconstruction and recovery decisions. `tools/_argument_publication.py` owns the
argument quarantine and projection rules shared by this scan, approval records,
runtime publication and evaluation replay. Both components work without session
stores or execution owners.

`sessions/_assistant_tool_round_publication.py` owns saved assistant publication
state, staged tool-terminal records, and their identity, timing and exposure
validation. Approval and pending-round checkpoints share these records with
runtime staging and recovery. `tools/_policy_evidence.py` owns their tool-policy
evidence classification. Both components work without execution or store owners;
runtime retains publication, hook execution and secret-scope resolution.

`budgets/run_limits.py` owns lightweight run-limit configuration and copy/presence
checks. `budgets/_run_limit_accounting.py` owns durable usage/time origins,
run-budget authority records, and the shared pause/resume/rebase validation rules.
Checkpoint records and runtime use the same types and bounded accounting data.
These rules work without runtime clock adapters, stop-policy evaluation, execution
owners or session stores. `runtime/_run_limit_accounting.py` captures and restores
the live monotonic clock origin; `runtime/stop_policy.py` retains stop decisions
and auxiliary admission checks. Public stop-policy imports retain their identity.

`sessions/_pending_tool_round.py` owns the saved pending-round record, checkpoint
key, identity helper and shared owned-JSON validation marker. Its validators work
without runtime execution or session stores. `sessions/_pending_tool_round_reader.py`
owns checkpoint loading and parsing, using the same marker after taking ownership
of a complete durable JSON snapshot. It returns fresh checkpoints and detached
rounds without a second nested copy. Checkpoint secret validation lives in
`sessions/_checkpoint_secret_validation.py`; web-access and shared-artifact result
controls live in `tools/_web_access_results.py` and `tools/_shared_artifact_results.py`.
Their exact attestation and persisted-control checks are shared by checkpoint
validation and runtime result handling. Checkpoint publication, secret resolution
and recovery execution retain their runtime owners.

`sessions/_pending_approval_reader.py` owns saved approval parsing, paired-round
scope checks and the pure projection/evidence helpers used by pending actions.
Session inspection and runtime recovery use the same reader and canonical approval
models. Approval resolution, checkpoint writes, live policy evaluation and event
publication remain with their existing owners.

`sessions/_staged_tool_terminal_reader.py` owns saved terminal-result reads and
recovery-safe projections. Pending actions and runtime recovery share its ordering,
detachment and incomplete-secret-scope handling. Checkpoint reads validate one
ordinary or user-input round owner from a fresh snapshot. The shared validator in
`tools/_terminal_controls.py` preserves typed terminal controls and redacts failure
evidence. These components work without runtime recovery or result-processing
owners; checkpoint writes, hooks and publication keep their existing owners.

`sessions/_foreground_child_checkpoint.py` owns saved child waits, terminal
selections and continuation records, plus their readers and close projections.
It shares the canonical effect identity in `sessions/_tool_effect_intent.py` and
the saved approval-resolution intent in `sessions/_pending_approval_reader.py`.
These components work without the runtime wait, effect-state or approval owners.
Runtime still authenticates live parent/child authority, resolves actions and
executes continuations; storage retains atomic publication and fencing.

`sessions/checkpoints.py` owns root checkpoint decoding and schema migrations.
The adjacent private modules `_model_completion_publication`, `_terminal_evidence`,
`_invocation_terminal_decision`, and `_provider_operation_cancellation_claim` own
the shared records, validation, and terminal-event classification used by sessions,
storage, and runtime. These components can be imported without loading runtime.
Runtime retains execution, recovery, and publication orchestration; its former
evidence module paths forward to the session owners for compatibility.

`sessions/_browser_control_checkpoint.py` owns browser-control checkpoint
visibility, exact mutation and close authority, protected-root projection, and
receipt validation. Runtime publishers and store guards share its read and
mutation scopes. The former runtime path forwards to the same definitions and
scope state. Operator authentication, browser I/O, invocation admission and
publication orchestration remain with their existing owners; the checkpoint
rules can operate independently of runtime.

`sessions/_producer_checkpoint.py` owns producer attachment/index records,
checkpoint visibility and projection, reserved-operation guards, and the shared
publication scope. `_producer_cleanup_contract.py` owns the immutable cleanup
receipt used by the index and runtime readback. Runtime publishers and store
guards use the same definitions and scope; the former runtime imports remain
compatible. Admission, output publication, cleanup and recovery execution retain
their existing owners and native transaction boundaries.

`execution_profiles.py` owns shared profile identities, decision records,
validation, comparisons and pure identity projections. Shared operator identities
and redacted audit payloads live in `approvals/actors.py`. The session component
`sessions/_execution_profile_checkpoint.py` owns persisted profile records and
metadata/checkpoint readers and writers. Both work without runtime or store
implementations. Runtime composes these components for profile construction and
admission, and retains policy execution, diagnostics and decision attestation.
Public exports and the former runtime imports resolve to the same definitions;
native stores retain their existing atomic publication and fencing checks.

`sessions/_invocation_lifecycle.py` owns invocation command and result values,
receipt ledgers, exact replay validation, and checks against transaction-owned
session state. `sessions/authority.py`, `_durable_operation_ownership.py`, and
`invocation_release.py` own the shared fencing values, operation-ownership rules,
and portable release evidence. Runtime retains live invocation context, cleanup
admission, command dispatch, and receipt publication that composes continuation
state. Both layers share the same release-authority tokens and validated command
copies. Existing imports remain compatible, and native stores retain their
transaction boundaries. The lifecycle contracts still use session models.

`sessions/_session_continuation.py` owns durable continuation records, limits,
identity and digest helpers, and deterministic validation.
`sessions/_temporary_continuation.py` owns temporary-service records and their
selection, transition and capacity checks. Record construction works without
loading runtime or store implementations; admission-command validation composes
the shared invocation contracts. Existing runtime imports and public exports
resolve to the same definitions. Runtime retains admission and dispatch, and
checkpoint publication; native stores retain their transaction boundaries.
The runtime continuation owner sends fresh service and retained unclaimed
handoffs through one resume/drain/readback sequence. Temporary service keeps its
foreign-permit authentication, side-session responsibility and foreign settlement
checks around the existing shared operation observer.

`sessions/_session_continuation_scope.py` and `_temporary_continuation_scope.py`
own the shared authority contexts and store-facing checks. Runtime producers and
transactional validators use the same context objects through both canonical and
legacy imports. Runtime retains live invocation authentication and preparation,
parking, retirement and temporary-admission scope creation. Preparation validation
retains the authenticated invocation by identity and repeats its authority and
current-writer checks inside the native publication boundary. The shared module
keeps a type-only reference to that runtime context; it does not construct one.
Nested scopes, task context and cancellation preserve their existing lifetimes.

Continuation persistence rules live alongside those contracts in
`sessions/_session_continuation_store.py`, `_temporary_continuation_store.py`,
`_temporary_service_target.py` and `_side_service_preparation.py`. They own the
bounded checkpoint index, record/history comparisons, native receipt projection,
and preparation of source/receiving-session updates. Each component remains
independently importable from its session module.
The continuation store component also validates reserved operation-record keys
against their namespace, continuation, temporary-service or side-session target
records. It requires the shared authenticated publication scope and exact record
identity; validation does not grant read or execution authority.
Native stores invoke these rules inside their existing lock or transaction.
Joint preparation validates both sessions before either update is applied;
runtime dispatch and collaboration permit registration retain their own owners.

## Multi-Agent Shape

Cayu must support systems where multiple agents collaborate through shared state.

```text
Agent A
  -> writes record/task/event to SharedState
  -> trigger starts Agent B
  -> Agent B claims task and writes result
  -> orchestrator reviews, retries, escalates, or delegates
```

This requires both deterministic orchestration and LLM orchestrator agents.

## Workspace, Runner, Sandbox

Cayu follows an agent/environment/session separation:

- `Agent`: an `AgentSpec` — model, system prompt, and metadata. Tools, explicit complete-source MCP registrations, model-visible tool exposure, optional provider-neutral catalogue discovery, and tool authorization are attached separately at `register_agent(spec, tools=..., mcp_toolsets=..., tool_exposure_policy=..., tool_discovery_mode=..., tool_policy=...)`.
- `Environment`: workspace, artifact store, runner, vault, credential proxy, MCP servers, and execution metadata.
- `Session`: one run of an agent in an environment, with messages, status, events, and checkpoints.

The `*Spec` types (`AgentSpec`, `EnvironmentSpec`, …) are the portable, serializable core of a declaration; live objects — tools, workspaces, runners, providers — are attached at construction or registration, not stored on the spec.

- `Workspace`: active filesystem an agent can work with, such as a target repo or working directory.
- `ArtifactStore`: uploaded/generated durable file references scoped to a session or environment.
- `Runner`: executes explicit `ExecCommand` values in a workspace or sandbox.
- `ProcessIsolatedTool`: reconstructs one explicitly declared trusted adapter in
  a disposable POSIX process session when hard wall-clock liveness is required.
  This is a process lifecycle boundary, not a filesystem, network, credential,
  privilege, or hostile-code sandbox.
- `Sandbox`: isolated workspace plus runner plus lifecycle and limits.

Workspaces and artifacts are separate on purpose:

- Use the workspace for mutable work: cloned repositories, temporary files, generated outputs, editable documents, test results, and command-line processing.
- Use the artifact store for durable file objects: original uploads, stable snapshots, final outputs, evidence, attachments, and files that must survive replay/fork/resume independently of the current workspace state.
- Use Git inside the workspace for code repositories when the Git remote is the source of truth. A coding agent should usually clone into the sandbox workspace, edit there, and only commit/push through explicit user policy.
- Copy artifacts into the workspace only when a tool or script needs a path-backed mutable file. Store workspace files back as artifacts only when a generated/edited result should become durable output.

There is no implicit bidirectional sync between artifacts and the workspace. Copies are explicit one-way operations.

Model-facing file reads should persist artifact references, not provider-specific file payloads. The runtime resolves those references from the active artifact store immediately before provider calls, and provider adapters translate them into Anthropic/OpenAI/etc. native file/image/document content. Built-in context policies strip older native attachment references from provider-facing history while keeping transcript summaries, so file-heavy sessions do not resend the same bytes indefinitely. This keeps transcripts portable while still allowing multimodal providers to inspect images and PDFs.

`LocalRunner` is not a sandbox. It is only a development or already-disposable-environment execution backend. To run its commands (or any runner's) through your own sandbox, such as bubblewrap or `sudo -u sandbox`, wrap it in `LaunchedRunner`; otherwise use the Docker runner locally ([build a runner](build-a-runner.md#send-commands-through-your-own-launcher)).

Process commands should use argv form. Shell execution should be an explicit mode, because hosted runners need to enforce quoting, limits, logging, and security consistently.

## Storage and Memory

SQLite knowledge-schema checks live in `storage/_sqlite_knowledge_schema.py`.
Work-context, recall-delivery and recall-subscription checks live together in
`storage/_sqlite_work_context_schema.py`. Both owners use the shared catalog
readers in `storage/_sqlite_catalog.py`. Evaluation result, case, scenario,
authored-suite, calibration and run checks live in `storage/_sqlite_eval_schema.py`.
Verified-work contracts, completion verification, attempt admission and lifecycle
receipt checks live together in `storage/_sqlite_verified_work_schema.py`.
Task invocation metadata, terminal receipts, retries, interrupted handoffs and
local execution attempts are checked by `storage/_sqlite_task_schema.py`.
Session identity, grants, deferred inputs, queued messages, child lifecycle and
pending-action/workflow index checks live in `storage/_sqlite_session_schema.py`.
Budget reservation indexes and ownership checks live in `storage/_sqlite_budget_schema.py`;
producer cleanup receipts and retirement fences are checked by `storage/_sqlite_producer_schema.py`.
Recall and model-context evidence checks live in
`storage/_sqlite_memory_evidence_schema.py`.
Transcript-search checks live in `storage/_sqlite_transcript_schema.py`,
with the expected tokenizer identity supplied by schema composition; a mismatch
raises the `SchemaError` that `storage/_schema_errors.py` builds, so the SQLite and
PostgreSQL checks need not import migrations.
Closure DDL and checks share `storage/_sqlite_closure_schema.py`;
`storage/_sqlite_catalog.py` also owns the shared SQL statement and definition utilities.
These owners inspect existing tables, indexes, views and constraints.
Baseline SQL, revision scripts and conditional-column declarations live in
`storage/_sqlite_schema_history.py`, reusing canonical DDL from domain schema owners.
Schema reconciliation retains revision gates and validation order in
`storage/_sqlite_support.py`, alongside migration execution, index repair transactions,
hooks and backfills. Checks that compare stored schema with revision SQL receive
that SQL explicitly from reconciliation or migration callers.
History declarations can be imported without loading migration execution or store
adapters. The domain checks can run on a read-only connection without importing
migration history or store adapters.

PostgreSQL baseline and bookkeeping SQL, revision scripts, backfill SQL and concurrent-index
declarations live in `storage/_postgres_schema_history.py`. It imports canonical domain
DDL and can be used without importing PostgreSQL record codecs or store adapters.
`storage/_postgres_base.py` owns pool lifecycle, schema locks, transition preflights,
revision dispatch, migration execution and receipts. Current-schema checks live in
`storage/_postgres_*_schema.py` domain owners for knowledge, work context, tasks,
verified work, evaluations, sessions, transcripts, memory evidence, producers and
budget identities. They use the caller's cursor without owning connections or
transactions, and import neither adapters nor migration history. Orchestration
passes revision-dependent guard SQL and tokenizer identity explicitly.
`storage/_postgres_catalog.py` shares constraint matching and index normalization.
PostgreSQL adapters inherit the base directly; CLI schema commands use its readers
and preflights. JSON record helpers remain in `storage/_postgres_support.py`.
`storage/event_watchers_postgres.py` owns watcher claims, lease renewal, settlement
replay and dead letters. `storage/budget_postgres.py` owns budget reservations,
binding inventory and settlement receipts. Both adapters use the shared base without
loading the session, task or knowledge adapters. Existing public store imports
resolve to the same concrete classes as the canonical modules.
`storage/tasks_postgres.py` owns task persistence, admission notifications and
terminal receipts. It composes the shared base and existing task graph, group and
verified-work components; their native transactions and locks stay with the operation.
`storage/work_context_postgres.py` owns work-context publication, recall subscriptions,
lease claims and delivery checkpoints, including their advisory locks and atomic writes.
`storage/knowledge_postgres.py` owns ordinary knowledge persistence, revision and
publication receipts, access-filtered queries, row conversion and ordered knowledge locks.
`storage/knowledge_embedding_postgres.py` extends that adapter with embedding projection,
pgvector schema/index reconciliation and semantic search. Ordinary knowledge and the other
adapters can be constructed without loading embedding or session-store implementations.

Files are good source-of-truth for prompts, instructions, workflows, manuals, skills, and human-reviewed memories.

Databases/indexes are better for sessions, event logs, high-volume memories, permissions, embeddings, search, and hosted multi-user state.

Default local strategy:

```text
files for human-readable source
SQLite for sessions, append-only events, transcripts, checkpoints, and indexes
SQLite FTS/BM25 for default keyword retrieval
provider-neutral embeddings plus in-memory semantic retrieval for demos/tests
backend-specific durable vector indexes later
```

The local durable session store is `SQLiteSessionStore`. New projects conventionally share `data/cayu.db` across Cayu's SQLite-backed runtime stores; applications may select another path explicitly. It keeps the event log append-only, but stores indexed identity columns beside the JSON event payload so dashboards and replay tools do not have to scan transcript files. Session records also persist provider, active model, runtime, agent, environment, and a redacted typed execution-profile identity so resume cannot silently adopt changed runtime, provider target or adapter, durable instructions, context selection, knowledge injection, compaction, provider request controls, application or invocation budgets, structured output, finalization, direct-tool schema, application-declared implementation behavior, registered or invocation policy order, hook order, environment/runner semantics, grant baseline, or effect authority. New sessions start from the agent's default model and freeze that profile in the creation transaction. Resume compares the candidate again inside its status/checkpoint transaction; mismatch evidence contains fingerprints and changed component classes, never raw prompts, schemas, code, policy bodies, or credentials. Model-attempt, usage, cost, structured-result, compaction, budget, tool, approval, runner, hook, environment, workspace, credential-proxy, and virtual-egress evidence references the immutable invocation-profile fingerprint that governed it. An explicit clean-boundary `ModelTarget` adoption atomically updates provider/model identity and the expected profile with its run epoch, checkpoint, interaction admission, portable-projection marker, and `session.model.switched` event; generic retry never changes targets silently. The store keeps the immutable transcript used by resume and checkpoint-backed context compaction, while the projection marker excludes pre-switch provider and thinking state only from later model-facing requests. Storage APIs support filtered session listing, filtered event queries with durable sequence cursors, transcript loading, atomic status/checkpoint/target transitions, and atomic batched event appends. JSONL is better treated as an export/debug format than as Cayu's primary runtime store.

`sessions/store.py` owns the shared `SessionStore` contract, default operations and
backend capability checks. Importing that contract does not load the memory or
native adapters. `sessions/memory.py` owns `InMemorySessionStore`, its state,
lock and prepare/apply mutations. Native adapters implement the same contract
while retaining their transaction and connection owners. The public package
exports resolve directly to these owners; `sessions/base.py` retains supported
public imports for existing callers and serialized references.

Shared publication callbacks and owned commit guards live with
`sessions/_runtime_publication.py`. Fork transforms, bounded interruption
projections, query validation and MCP manifest publication checks live with their
corresponding session domains. Recipient provenance belongs to the access rules;
public-authority registry validation belongs with the alias codec. These parts
can be composed without a concrete session store. Authorization and mutation
remain inside each backend's existing atomic operation.

`sessions/_memory_transcripts.py` owns memory transcript reads, search, initial
and deferred-input publication, and attribution/search index maintenance. Operations
receive typed state resolved after acquiring the store lock. Transcript writes
compose checkpoint publication and private-alias registration inside that same
lock scope. Creation, forks, deletion and runtime publication use the index
functions within their existing atomic operations; the transcript owner does not
import or receive the store implementation.

`sessions/_memory_evidence.py` owns in-memory recall receipts and context
exposures: creation, reads, bounded paging and exposure transitions. Its typed
state views resolve current indexes after acquiring the store lock. Replay,
closure admission, validation and index publication remain within each complete
operation. The store retains state construction, deletion and closure capture;
the evidence owner can be composed without importing the store implementation.

`sessions/_memory_event_delivery.py` owns in-memory persisted-event delivery
claims, lease renewal, outcomes, retry state and inspection. Each operation
resolves current delivery/event/closure state and the ownership clock under the
store lock. The owner can be composed independently of the store implementation;
event publication, deletion and closure capture retain their existing atomic
boundaries and state ownership.

Native session event queries, session listing/inspection, topology/lineage,
child lifecycle reads, summaries and accounting reads live in
`storage/_sqlite_session_queries.py` and `storage/_postgres_session_queries.py`.
The public stores delegate to complete operations with explicit read or connection
capabilities and accounting state. SQLite keeps its connection leases, off-thread
execution and cancellation handling in the read runner; PostgreSQL keeps readiness
and connection acquisition in `storage/_postgres_base.py`. Query owners retain
authorization and projection in the same native snapshot. Shared SQLite row
decoding and cursor-bound session/label reads live in `storage/_sqlite_records.py`.

Native transcript persistence lives in `storage/_sqlite_transcript.py` and
`storage/_postgres_transcript.py`: reads, search, appends, deferred-input publication
and SQLite retention. Operations receive explicit execution and supporting storage
capabilities. Combined transcript and checkpoint writes retain one native transaction.
The SQLite connection owner provides the shared `SQLiteOperationRunner` protocol;
PostgreSQL operations use ready connections and cursor-bound supporting capabilities.

Native persisted-event delivery lives in `storage/_sqlite_event_delivery.py` and
`storage/_postgres_event_delivery.py`: claims, leases, acknowledgements,
retry/defer/retirement and bounded health queries. SQLite receives read/write
runners and an ownership clock; PostgreSQL receives ready connections and explicit
closure-lock and database-clock capabilities where needed. Enqueue helpers use
the publication caller's connection or cursor, preserving atomic event and outbox
writes. Runtime delivery policy remains in the runtime event writer.

Native peer-content persistence lives in `storage/_sqlite_peer_content.py` and
`storage/_postgres_peer_content.py`.
Complete append, replay, exposure, exclusion and retry operations receive native
execution, session-loading, clock and creation-decision capabilities. Admission
and queue/event/receipt writes share one transaction; retry releases its read
scope before asking the caller for fresh export authorization. Peer contracts,
attempt rules and creation-fence rules retain their existing owners. PostgreSQL
receives readiness separately from connection acquisition to retain validation
order, and keeps creation-fence, session and advisory locks in their native order.

Native queued-message persistence lives in `storage/_sqlite_session_messages.py` and
`storage/_postgres_session_messages.py`: source snapshots, bounded inspection, queue
actions, enqueue, delivery and persisted interaction-profile handoff repair. Operations receive native execution, checkpoint,
closure, event-publication and steering capabilities. Authorization, queue state,
transcript/checkpoint updates and delivery receipts retain one native transaction.
PostgreSQL retains readiness order, session locks and read-only snapshot isolation.
The stores compose these operations; runtime dispatch retains its existing owner.

Native event-publication operations live in `storage/_sqlite_event_publication.py`
and `storage/_postgres_event_publication.py`: event batches, tool-conflict audit
events, workflow-start reservations, budget identity claims, and MCP baseline
reads/publication. Each operation owns its native transaction and admission checks.
Shared event writers, checkpoint/terminal-receipt helpers, closure and authority
checks remain explicit capabilities; their existing publication and export-ownership
boundaries are preserved. PostgreSQL also receives readiness and duplicate-error
classification separately, preserving validation order and optional driver loading.

Native targeted-tool grant persistence lives in `storage/_sqlite_tool_grants.py`
and `storage/_postgres_tool_grants.py`: issuance, bounded listing, state reads,
use binding, revocation and reconstruction. Each operation keeps authorization,
run fencing, grants, usage and audit writes inside its native transaction.
Connections, readiness, current alias-codec access, shared record decoders,
consistency checks, closure admission and event writers are explicit capabilities.
The stores supply these capabilities without moving closure/export helpers or
run/checkpoint publication into the grant owners.

Native context-view publication, selection, ownership transitions and readback
live in `storage/_sqlite_context_views.py` and `storage/_postgres_context_views.py`.
Each complete operation retains admission, bounded expiry, quota checks, retained
pins and lifecycle evidence in its native transaction. The stores supply explicit
connections, locks, readiness, clocks and session readers. Selection/exclusion
arbitration shares the native transaction and advisory-lock helpers; planning
entry points, completed-turn capture and compaction validation retain their owners.
`sessions/_context_view_history.py` turns one captured transcript into what a
whole-history view keeps. `sessions/_fork_history.py` carries a history stored
beside its view into the forked session, and back into that session's first run.

Native session creation and fork persistence live in
`storage/_sqlite_session_creation.py` and `storage/_postgres_session_creation.py`.
Each complete operation owns its native transaction, including creation/closure
admission, initial state, transcript/checkpoint copying and event publication.
The stores supply connections, locks, readiness, clocks, transaction-local readers
and authority writers as explicit capabilities. Public creation/fork variants and
access checks remain on the stores; shared validation and runtime fork orchestration
retain their existing owners. PostgreSQL keeps its database clock, lock order and
driver exception classification; SQLite retains its immediate write transaction.

Native recall and context-exposure persistence live in
`storage/_sqlite_memory_evidence.py` and `storage/_postgres_memory_evidence.py`.
These owners keep receipt and exposure writes, closure admission, replay,
pagination and state transitions in complete native operations. They also own
the durable row decoders reused by export snapshots. Stores supply explicit
read/write runners or connections, readiness and closure readers; memory
contracts, recall policy and snapshot orchestration retain their existing owners.

Native terminal-session evidence reads and export live in
`storage/_sqlite_terminal_evidence.py` and `storage/_postgres_terminal_evidence.py`.
Each owner keeps eager reads, runner-owned interruption proofs and streamed export
inside its native snapshot and resource lifetime. Stores supply an explicit read
runner or connection, readiness and session reader. Shared evidence classification
and bounded spool backing retain their existing owners; snapshot isolation,
hydration limits and cancellation cleanup stay with the native read operation.

Native public-authority alias persistence and key reconciliation live in
`storage/_sqlite_public_authority.py` and `storage/_postgres_public_authority.py`.
Each owner keeps scoped lookup, authenticated registration, key continuity and
backfill with its native transaction boundaries. Stores supply the immutable
codec and explicit connection/execution capabilities; PostgreSQL also receives
schema-lock acquisition. Store readiness and connection lifetimes, the shared
codec and schema history retain their existing owners. Codec configuration
remains optional for stores whose durable registry is unconfigured.

Native model-completion stage persistence lives in `storage/_sqlite_model_stage.py`
and `storage/_postgres_model_stage.py`. These owners keep stage reads, preparation,
dispatch, completion and abandonment inside their native transaction boundaries,
and compose promotion with the existing runtime-publication operation. Stores
supply explicit execution, connection, reader, writer and clock capabilities.
Required store protocol hooks delegate to these owners; shared model-stage rules,
runtime execution and publication transactions retain their existing owners.

Native publication transactions live in `storage/_sqlite_publication.py` and
`storage/_postgres_publication.py`. Each owner keeps runtime publication, receipt
reads and material validation together with checkpoint/event publication. Stores
supply explicit transaction execution, readers, native writers, clocks and
authority capabilities. Model-stage promotion composes the same runtime
publication operation. Authorization, checkpoint changes, operation records,
transcript/event writes, commit guards and receipt publication retain their
native snapshot and transaction boundaries. Record decoding and material
validation have one canonical implementation per backend.

The memory store retains shared state, locking, event/checkpoint prepare-and-apply
primitives, and complete run/publication/lifecycle operations. Those operations
update several projections atomically; splitting each projection behind a
separately locking API would separate authority checks from their mutations.
Memory operation owners receive current typed state after acquiring the shared
lock, so a later operation observes indexes replaced during rollback. Native
owners retain the corresponding connection, snapshot and transaction boundaries.

Context policies are runtime projections over transcript messages, not storage. They let applications customize the model-facing conversation history by trimming, compacting, replacing bulky tool results, or injecting retrieved context while preserving the raw durable transcript for audit, debugging, resume, and future compaction.

Knowledge records and access scopes live in `knowledge/records.py` and
`knowledge/scopes.py`. `knowledge/relations.py` owns exact-revision relation and
lineage contracts, detached copies, page validation and relation publication
preparation/replay validation. `knowledge/maintenance_contracts.py` owns reviewed
maintenance proposals, decisions, receipts and their deterministic preparation,
consistency and replay checks. `knowledge/activation_contracts.py` owns governance
configuration, activation requests, decisions, authority, receipts and their
deterministic preparation and validation, including bounded activation-retirement
records. Shared exact entry material and revision helpers live with records;
access-scope fingerprints and retained access snapshots live with scopes.
`knowledge/changes.py` owns change records, bounded pages, consumer claims and
progress, including detached copies, claim fingerprints and deterministic
validation and initialization. `knowledge/indexing.py` owns embedding identities
and projections, index readiness and coverage, bounded indexing outcomes, and
their deterministic construction, copying, fingerprints and transition checks.
`knowledge/search.py` owns search/list queries, hits, results and facets, with
detached copies, validation and shared search-term normalization. Ranking,
access checks and search execution remain with the storage implementations.
`knowledge/publication_contracts.py` owns revision-publication preparation,
receipts, request fingerprints and replay validation. It composes record, scope
and activation contracts without reading ambient authority or writing storage.
Retained asynchronous publication tasks remain owned by `knowledge/_publication.py`.
These contracts, application activation policies and the maintenance
router/planner can be used without loading a storage implementation.
`knowledge/base.py` owns the `KnowledgeStore` interface, default scope handling
and optional-operation refusals. Custom stores can implement it without loading
a built-in backend. Resource constraints still intersect through `knowledge/access.py`;
backend access checks and atomic persistence operations remain with each store.
`storage/knowledge_memory.py` owns the ordinary in-memory knowledge backend,
including its list facets and update timestamps. The optional embedding subclass,
stored vectors and similarity helpers live in `storage/knowledge_embedding_memory.py`.
It inherits the ordinary backend and composes the same knowledge contracts and rules.
`storage/memory.py` retains the existing import surface. Shared change-time and
operation-identity validation live in `knowledge/changes.py` and `knowledge/records.py`;
the governance metadata key belongs to `knowledge/maintenance_contracts.py`.
SQL backends and knowledge services import those owners directly. The ordinary
store retains synchronous preparation and mutation without added awaits or locks.
`knowledge/_access_rules.py` owns shared authorization snapshots, change audiences
and access decisions for entries, relations, maintenance and activation history.
Memory, SQLite and PostgreSQL call these rules inside their existing storage
operations; each backend retains its transaction and mutation boundaries.
`knowledge/_revision_rules.py` owns shared revision preparation: successor
invariants, chunk construction and evidence identity and chunk remapping.
The stores compose these rules inside the same operations, including ambient
resource relabel checks, while retaining their clocks and persistence owners.
`knowledge/_activation_rules.py` owns shared approval authority and review-scope
checks, activation receipt matching, and reviewed-approval receipt preparation
and replay. The stores and review adapter compose these rules directly; clocks,
access checks and atomic writes remain inside the existing store operations.
`knowledge/_maintenance_rules.py` validates reviewed source and replacement
revisions, publication boundaries and exact source evidence, and prepares the
replacement and archived source revisions. Memory, SQLite and PostgreSQL compose
these rules inside their existing access, lock and transaction boundaries.
`knowledge/_relation_queries.py` owns relation and lineage projections, query
and access-scope fingerprints, cursor encoding and validation, and bounded result
pages. Memory, SQLite and PostgreSQL supply authorized candidates from their
existing snapshots and retain native filtering, ordering and transaction owners.
`knowledge/_embedding_backfill.py` owns backfill query and access-scope binding,
cursor encoding and validation, and the memory page-ordering key. Memory and
PostgreSQL share the cursor rules while retaining candidate selection, native
ordering, embedding-provider calls and transaction ownership.
`knowledge/_query_rules.py` owns shared entry filters and expiry checks,
semantic-query text preparation and paired knowledge/index frontier validation.
Memory composes these rules for search, listing and backfill; SQLite and PostgreSQL
share frontier validation, and PostgreSQL also shares semantic-query text.
Native filtering, access checks, per-entry clock behavior and transactions retain
their existing boundaries.
`knowledge/_search_scoring.py` owns shared keyword matching and entry/title/chunk
scoring, including phrase field boundaries, exclusions and best-match selection.
Memory and PostgreSQL compose these rules with the existing query tokenization;
authorized candidate selection and native ranking stay in the stores.
`knowledge/_retrieval_results.py` builds bounded search hits, chunk previews and
evidence from authorized candidates. Memory, SQLite and PostgreSQL share these
rules while retaining their existing read operations, native result construction
and validation boundaries. The shared rules preserve byte and item limits, rank,
score metadata, detached records and completeness flags.
The existing `cayu`, `cayu.storage` and `cayu.storage.memory` imports resolve to
the same canonical types, including persisted legacy pickle class paths.

Tasks are optional durable work items, not a required execution model. A simple agent can run with only sessions and events. A background job, orchestrated multi-agent app, webhook processor, or dashboard-visible queue can use `TaskStore` to track work status, inputs, outputs, errors, ownership, and parent/child relationships. Worker-owned completion and failure use an atomic terminal receipt so acknowledgement loss can be reconciled without applying a second task transition; that receipt covers Cayu task state, not exactly-once external effects. Interrupted-session handoff uses a separate exact receipt so transient ownership-release failure preserves the running task/session link for bounded retry or expired-lease recovery. Application-owned verified-work contracts add an independent completion-authority boundary: workers propose completion, while durable verifier claims and decisions gate the terminal transition. Every contract also freezes the exact application-owned result-resolver identity used to read the accepted result from durable application state. `CayuApp.resolve_completion_result(...)` invokes that side-effect-free resolver and feeds the validated content into the existing `apply_completion_decision(...)` receipt boundary. Receipt-first replay does not require the process-local resolver after application has committed. `InMemoryTaskStore`, `SQLiteTaskStore`, and `PostgresTaskStore` expose the same verified-work lifecycle; SQLite is the local durable implementation and PostgreSQL supplies cross-process row-lock authority.

Task values and shared rules have backend-independent owners in `tasks/records.py`,
`creation.py`, `queries.py`, `terminalization.py`, `handoff.py`, `cancellation.py`,
`retry.py` and `work_receipts.py`. The store interface and shared worker polling
coordination live in `tasks/store.py`; bounded terminalization retries compose
that interface in `tasks/_terminalization.py`. Shared lifecycle and cancellation
transitions live in `tasks/_lifecycle.py` and `tasks/_cancellation.py`.

`tasks/memory.py` owns the memory store's mutable state, locks, indexes and atomic
operations. It composes the shared rules and existing task-access decorators.
SQLite and PostgreSQL use the same contracts and rules while retaining their
native transactions and ownership checks. Public task contracts and the store
interface can be imported without loading a concrete backend. Existing public
imports through `tasks/base.py` resolve to the canonical owners; internal
consumers and generated applications use those owners directly.

Verified-work persistence policy and immutable-authority validation live in
`tasks/_verified_work_policy.py` and `tasks/_verified_work_authority.py`.
Durable verifier-profile records, fingerprints and profile-policy contracts
live in `tasks/completion_verifier_profiles.py`. Task stores and scheduling
code import these owners directly. The former runtime module paths forward
existing imports, including persisted pickle class names. Profile contracts
still use the execution-profile value types in `runtime/execution_identity.py`
and `execution_profiles.py`; the completion coordinators remain separate
orchestration owners.

`verification/_verified_completion.py` owns completion composition for one
application lifetime. Public completion methods and verified workers share
its verifier, decision-application and result-resolver instances. Worker
settlement calls those phases directly; admission and invocation-release
evidence remain explicit session-execution dependencies. Prepared authority
and exact verifier settlement handles belong to each operation, rather than
being cached on the shared owner.

`cayu.verification` contains the worker, verifier/resolver adapter contracts,
completion phases and shared leased-adapter machinery. Its lazy public API
exposes the individual adapters and worker; applications can still call verify,
resolve and apply independently. The existing root/runtime exports and three
public runtime submodules forward to the same canonical definitions. Stored
pickle globals using those older public paths remain readable.

Application, HTTP/CLI and coding-product composition may depend on verification.
Runtime, storage, sessions and tasks do not import its implementation; package
contract tests enforce that boundary, including imports through public aliases.
The runtime forwarding modules and root/runtime export declarations are explicit
compatibility exceptions. Verification may use existing runtime execution
services; task contracts remain below both layers. The existing coding-product
composition continues through supported compatibility imports.

Completion verifier and result-resolver coordinators use one private
`LeasedAdapterRunner` for process-local execution ownership. It holds
single-flight lock lifetimes, admission capacity, captured callback tasks,
heartbeat tasks, and exact retained drain identities. Single-flight covers
durable admission through publication. Capacity remains reserved through claim
or publication settlement, including callbacks that outlive cancellation or a
timeout. A stale drain acknowledgement cannot consume a successor's drain.
Verified worker callbacks use the same owner to settle work and its heartbeat
before returning. The coordinators retain durable authority, registration,
lease renewal policy, result validation, and credential-safe diagnostics.

Retained drains share one settlement record. The runner creates or adopts its
exact cleanup task once, observes its returned failure once, and automatically
clears only a successful matching drain. Failed cleanup stays available until
its owner acknowledges it. Lease policies retain their capacity-release boundaries.

Claim and publication heartbeats share a private renewal driver. It owns
the renewal clock, exact renewal task, and first ownership-loss notification,
retaining an in-flight renewal through timeout or cancellation settlement.
Lease adapters retain authority validation, acknowledgement checks, and
diagnostic policy. Verification shutdown cancels its renewal; publication
shutdown waits for its mutation. Publication waits also recheck a deadline
extended by a concurrent foreground renewal.
