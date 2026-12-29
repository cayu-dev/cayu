# Release notes

## v0.37.0

Upgrade: Stop every 0.36.0 process, then run `cayu storage migrate` (revision 183
to 194, compatibility floor still 161). On SQLite this is a must: what a process
still running writes after the migration is lost. On PostgreSQL workers can be
replaced one after another if no 0.37.0 process queues a turn before the last
0.36.0 worker is gone. First let running sessions and interrupted closes finish,
and finish sessions with `budget_limits` on their request. Also finish waiting
sessions under a managed spending ceiling, with built-in connector tools, or of
an agent on a model slot that compacts its context: they can be refused with
`ExecutionProfileMismatchError` until an `ExecutionProfilePolicy` adopts them.
A deploy can be rolled back to 0.36.0 by redeploying it; read Rolling back first.
Server contract stays 95 and app manifest schema stays 20.

### Breaking changes

Sessions and approvals:

- Approved calls whose process died now run by themselves when a server or
  worker starts. Turn it off with `ServerLifecycleConfig(finish_stored_approvals=False)`
  on the server. For `cayu worker`, only
  `--orphaned-session-reconcile-interval-seconds off` does, which also stops its
  recovery of lost sessions.
- A lost session whose final answer was already stored ends `completed`, not
  `interrupted`, and `run_once(attempts=N)` returns that answer.
- `resume`, decisions and answers raise `SessionRunEnding` while the last run is
  still finishing (try again shortly), and `SessionOwesFiles` when its files
  weren't saved: recover the session, or give them up with
  `cayu session discard-sandbox`.
- `close_session` leaves forks open, also closes sessions below finished
  children, and is refused when one of those can't be closed or a task that the
  session waits in can't be found.
- When Claude Code or Codex stops waiting for a tool, its open approval closes.
- Invalid tool arguments from a model give a `tool.call.blocked` event, not a
  failed run.
- `StructuredOutputSpec` refuses a `$ref` outside the schema: inline it.
- The HTTP event and transcript routes mask text that looks like a credential.
- `load_terminal_session_evidence` refuses SQLite sessions with pruned events.

Budgets:

- `GatewayProvider` repeats a request once when its outcome is unknown, which can
  be charged twice. `RetryPolicy(retry_on_connection_error=False)` prevents it.
- Under a managed ceiling each call first holds the most it can cost: give the
  agent an output cap, or raise a low ceiling. `app.budget_policy` no longer
  shows ceilings.
- A call that breaks off mid-answer counts as unpriced, and stops a limit with
  `action="interrupt"` and no reservation unless `allow_unpriced=True`.
- Tools' own model calls are priced at the model that answered: add its price.
- Forks and sessions under a reserved cap refuse `mcp_servers`, `container`,
  `web_search_options` and `plugins` as provider options.
- Compaction uses the session's model. `ModelCompactor(pin_model=True)` keeps the
  agent's own.

Workspaces and tasks:

- `SyncBinding` refuses a folder another session still has (`WorkspaceInUse`):
  give concurrent sessions their own.
- `[...]` in workspace patterns no longer matches `/`.
- `LocalRunner.close()` stops running commands (`RunnerClosedError`).
- File tools report a refusal's code in `structured["error"]`, not `["reason"]`.
- A dispatch that no worker can run stays `pending` with a `status_reason`, and
  `app.dispatch` refuses what the sending app couldn't run itself.
- A `restartable=True` task whose worker loses its lease goes back to `pending`.
- Skipped and paused series runs end `cancelled`, not `completed`.
- Retiring or cancelling an external wait leaves its session `interrupted`, not
  `failed`; `ExternalWaitHost.service_row()` raises for a turn without budget.
- `PostgresTaskStore(read_only=True)` refuses every write.
- The PostgreSQL stores need `psycopg_pool` 3.3.4 or newer: raise an older pin.
- A Cloud-connected worker waits for its settings before it starts work.
- `cayu check` names more components without an `execution_profile_identity`, and
  `--deploy` needs an editable install.

Knowledge:

- `KnowledgeMaintenancePlanningConfig` sets no limits of its own any more, and
  `MAX_KNOWLEDGE_MAINTENANCE_MODEL_CALLS`, `_COST_MICRO_USD`,
  `_PLANNING_TIMEOUT_SECONDS` and `MAX_KNOWLEDGE_CHECKS_PER_USE` are gone.
- Rejecting a published merge archives its replacement.
- `propose_knowledge_edit` needs the entry exactly as it was read, and
  `knowledge_correction_proposed` and `pending_knowledge_correction` take entries.
- `unchecked="withhold"` also withholds an entry with an open flag.

Custom stores and workspaces need new arguments:

- `KnowledgeStore`: `expected_sha256` on `append_entry_revision`,
  `publish_entry_revision` and `delete_entry`; `every_status`, `namespace` and
  `labels` on `delete_entry`, `read_removals` and `read_maintenance_erasures`.
- `NoticeStore.raise_notice`: `reopen_if_changed`. `TaskStore.release_task`:
  `status_reason`. `SessionStore.retire_continuation`: `events`.
- `Workspace.find_write_obstacle`: `absent`, `conditional_writes`,
  `conditional_deletes` and `git_modes`.

### Added

- `ToolPolicyDecision.HOLD`: a call waits for approval while the conversation
  goes on.
- `keep_in` and `keep_on_stop` keep a coding CLI running when its worker dies or
  stops, and `continue_kept_runs` goes on with it. `keep=True` on
  `docker_agent_launch` and `runner_agent_launch` keeps it running inside its
  sandbox when the controller is replaced.
- `cayu budget` changes a self-hosted app's amounts while work runs, and records
  what a call was charged when nobody knew.
- `@tool(effect=...)` turns a typed function into a tool.
- `cayu session discard-sandbox` gives up files a lost sandbox still owes.
- `NativeBinding(exclusive_writes=True)`: one session at a time writes to a local
  folder.
- `cayu knowledge delete --hard` and `cayu inbox delete-notices` erase for good.
- `KnowledgeConsolidation` proposes merges of kept notes, decided in the inbox.
- `replay_after_worker_loss=True` repeats an approved idempotent call once after
  its worker died, and `Tool.planned_runs` shows a call's inner runs for approval.
- `web_page_text`, `fetch_hops`, `npm_packages` and `setup_files` for pages,
  redirects, private npm packages and offline installs.

### Fixed

- Files of a killed worker are saved before its sandbox goes, and late copy-backs
  no longer overwrite or delete newer files.
- Many cases where a lost worker or a cut-off close left a session or task stuck.
- Expired, stopped or cancelled work no longer starts.
- Parallel calls and Codex runs can't pass a spending limit together.
- Unkeyed Gateway requests aren't sent again when that could bill them twice.
- Checking structured output no longer fetches schemas over the network.
- `--output` can't overwrite the Cloud login or a command's own database.
- PostgreSQL works with any default isolation level.

### Known issues

- The knowledge routes answer 404 for an entry id with a slash.

### Rolling back

0.36.0 works on a migrated database, but its `cayu storage status` and
`cayu storage migrate` fail there: leave them out of that deploy. Before going
back, on 0.37.0:

- Let queued turns, running sessions, closes, kept coding CLI runs, sessions with
  `budget_limits` on their request and `run_once(attempts=N)` jobs with a
  copied-back workspace finish.
- Decide approvals that use `replay_after_worker_loss`, list planned runs or hold
  invalid arguments, and held calls.
- End external waits with `on_timeout="leave"`, and set task series with
  `skipped_times="shift"` back to `"drop"`.
- Delete the closed sessions you want gone: 0.36.0 can't delete them.
- Remove 0.37.0 options from your code. 0.36.0 ignores budget amounts set at run
  time and workspace claims.

## v0.36.0

Upgrade: Run `cayu storage migrate`: storage moves from revision 175 to 183,
also for a task store or budget ledger in a database of its own. The eight new
revisions add columns, tables, indexes and, for erased knowledge proposals,
triggers; the compatibility floor stays at 161. Update every worker before you
use what they hold: notices with a role, an agent, a link, fields or a question,
error codes in a `RetryPolicy`, a structured-output check argument,
`no_outside_content` on a tool result, or a budget limit that settles at the
reported charge. A stored execution profile names the Runtime version, so before
upgrading or rolling back, let turns queued through `TaskStoreDispatcher` and
parents waiting in the foreground for a subagent finish on the version that
started them. With an `ExecutionProfilePolicy`, also let sessions that sleep or
wait for an answer finish, and pass `profile_adoption` on the `ResumeRequest` or
`DispatchRequest` that continues a session of the other version. If a
`BudgetPolicy` limit has a `reservation`, do both without such a policy too:
0.36.0 refuses every session 0.35.0 started under one until it is adopted
(Breaking changes). Before upgrading, also let resolved tool approvals finish
and recover incomplete sessions, with one exception: with
`TaintAwareToolPolicy`, leave approvals nobody has decided waiting, upgrade, and
decide them there, because 0.35.0 can run a protected call its inbox doesn't
show. A waiting round that would start a subagent or use a targeted tool grant
can't be approved across the upgrade: deny it there and let the agent ask again.
Also finish or repeat interrupted session rollovers, and finish sessions that
use `AdaptiveCompactionContextPolicy` with the bundled model catalog or adopt
their changed profile once. After that, a deploy can be rolled back to 0.35.0 by
redeploying it; read Rolling back first, because 0.35.0 can't read some records
that 0.36.0 writes for new features. Server contract stays 95 and app manifest
schema stays 20. Read Breaking changes if a `BudgetPolicy` limit has a
`reservation`, if you use `TaintAwareToolPolicy`, if you pass a `dispatch_id` to
inline dispatches or queue several dispatches for one session, if you keep a
custom session, task, notice, knowledge or event watcher store, if a browser
page on another origin writes with `BasicAuth`, if your code depends on how a
stopped, failed or timed-out run or task ends, if you use `BedrockProvider` or
switch off a `RetryPolicy` retry, or if you use `KnowledgeReviewWorkflow` or
`FlagKnowledgeTool`.

### Breaking changes

- A `BudgetPolicy` limit with a `reservation` is recorded in a session's profile
  without its amount. Any session that 0.35.0 started under one, finished or
  paused, is refused with `ExecutionProfileMismatchError`
  (`application_budget_policy`, `runtime`) when it continues. Configure an
  `ExecutionProfilePolicy` that returns `ADOPT` with
  `authority_decision=AUTHORIZED` and pass `profile_adoption` on the
  `ResumeRequest` or `ToolApprovalRequest`, once per session. Sessions waiting
  for an answer or asleep can't adopt: finish them before upgrading, or dismiss
  them.
- Approving a round that 0.35.0 stored raises
  `ToolApprovalProfileAdoptionRefused` when a protected call follows a taint
  source that waited for approval. It runs nothing, and the approval stays
  pending. If nobody had decided it, deny it: the agent can make the calls
  again, but with an `ExecutionProfilePolicy` that doesn't adopt the change the
  denial ends the session. If it was approved on 0.35.0 and cut short, denying
  is refused too: calls that finished before stay done, and you end the session
  with `close_session`.
- After an upgrade, denying any approval that was already approved raises
  `ToolApprovalProfileAdoptionRefused` instead of ending the stream with
  `session.interrupted`. Approve it again to finish it, or end the session with
  `close_session`.
- A chosen `dispatch_id` runs once per session with `InlineDispatcher` (the
  default) or `dispatch_inline`, also when the first run failed: use a new id
  for each piece of work and each retry. With a chosen id, a dispatch raises
  `RuntimeError` while the session has model or tool work left open: finish that
  turn, or send it without an id, which goes on with the turn. A dispatcher of
  your own that calls `dispatch_inline` again after a crash gets
  `DispatchAlreadyStarted`: recover the session with
  `recover_incomplete_session`.
- Dispatches queued for one session through `TaskStoreDispatcher` run in the
  order sent, across queues. One in a queue without a worker holds up that
  session's later ones: start a worker for that queue, or free them with `cayu
  task cancel`. A dispatch whose request contradicts its session, such as one
  naming a tool the session gave up, fails once instead of being retried without
  end: correct it and send it again.
- `delete_entry(hard=True)` on a maintenance proposal's replacement erases it
  with the proposal and its decision, instead of raising
  `KnowledgeMaintenanceConflict`. Export the decision first if you must keep its
  reason. A custom `KnowledgeStore` that keeps proposals should do the same and
  implement `read_maintenance_erasures`.
- `resume` and `send_turn` raise `SessionToolEffectPending` while a tool's
  outside effect is unknown: settle it (`reconcile_tool_effect`, `cayu inbox
  recover`) and resend, or queue the message with `admit_idle=True`. A call
  whose tool has no reconciler can only be dismissed (`cayu inbox dismiss`),
  which ends the session.
- Catch `SessionClosedConflict` on closed sessions. After `app.delete_session`,
  `run_once` and `run_tool_call_once` raise `RunOnceSessionDeleted` (catch
  `RunOnceRefused`) and reusing the id raises `SessionIdRetired`, or a plain
  `ValueError` with a task store (catch `ValueError`). Retention and a direct
  `SessionStore.delete_session` keep no receipt, so the id is free again and
  repeating the request repeats its effects.
- A stop closes the open tool round and its approval, unless a call's outside
  effect is unknown, and a failed setup ends like any failure, failing its
  linked task: update code that matches old events or errors. Reconnect streams
  from runtime events, not `emit_event` ones.
- A stop during copy-back keeps a completed turn's files; discard them yourself.
  If `close_session` or `interrupt_session` refuses over owed copy-back, run
  `recover_incomplete_session` where the environment is registered.
- `delete_session` refuses while a parked sandbox can't be saved or closed (fix
  and repeat, or `release_session_closure`) or another session uses a child's
  context view. If `drain_environment_cleanups` or
  `discard_parked_egress_allocations` returns `False`, call again.
  `select_context_view` refuses new pins until a deletion ends or is released.
- Finish rollovers before upgrading: repeating an older one with its successor
  id raises `ForkRequestConflict`, and without one makes a second successor.
  Read the earlier successor before using it, or use a new id. Upgrade the CLI
  for `cayu session rollover`. `SessionRollover.summarized_through` can be
  `None`.
- Before upgrading, finish `AdaptiveCompactionContextPolicy` sessions on the
  bundled catalog, or adopt `context_selection` and `runtime` with an
  `ExecutionProfilePolicy` and `profile_adoption`. Let model-switch policies
  accept `context_selection`.
- Repeating a closed approval may raise `SessionStatusConflict`: call
  `recover_incomplete_session`, then repeat. A repeat after expiry can run the
  call; `finish_tool_approval` refuses. Treat `unsettled` proposals as
  unfinished too. `run_tool_call_once` can raise `SessionExecutionInProgress`.
- After-tool hooks can run twice after a crash: make them safe to repeat, keyed
  on `idempotency_key`. Without a static secret scope, people's reasons are
  published in events: tell approvers not to type secrets.
- Timed-out tasks end `failed` (`ExecutionDeadlineExceeded`), not `cancelled`
  with `task_handler_timeout`, and retry if they have a retry policy: check that
  is safe. Restartable tasks whose lease expired still get
  `task_handler_timeout`. A stray `CancelledError` fails a task without a retry
  policy with `task_handler_cancelled`, and no longer ends `run_task_worker`.
  `cayu task cancel` blocks new model calls; handlers calling `stream`
  themselves must watch `current_task_cancellation()`.
- Workers with a `query` recover only matching hand-offs: keep
  `recover_interrupted_handoffs` on for one per query, or run one without. An
  `evidence_id` can't start with `planned-stop:` or `restart-limit-reached:`.
  For `TASK_STEP_RESULT_MAX_BYTES`, now gone, catch `TaskStepResultTooLarge`.
- A `RetryPolicy` switch that is off is final for errors whose status isn't in
  `retry_on_status_codes` (429 and 504 are there by default), and timeouts
  follow `retry_on_timeout`: turn `retry_on_connection_error` off too to stop
  both. Retry evidence says `"timeout"`. `BedrockProvider`'s own client drops
  SDK retries: raise `max_attempts`. `GatewayProvider` no longer resends after
  partial tool-call or reasoning output: retry yourself.
- `run_external_agent` raises `ExternalAgentError`, not `CancelledError`, when
  anything but its caller's own cancellation stops it.
  `ExternalWaitHost.service_once()` reports a wait's error in `failures`. Add
  `EventType.ENVIRONMENT_ALLOCATION` to exhaustive matches.
- For one agent and scope, explicit `StandingDeployment` values must be the same
  object and match an installed default; `"strict"` stays independent, and no
  `deployment` means the default or, without one, native admission. If a thread
  can't take changed tools, keep its build or start a new one.
- With `source_conflict_policy="require_revision"`, a copy-back raises
  `SyncBindingSourceConflictError` when an earlier write of a new file got no
  answer and the run has changed its file since: move the source's file away to
  use the run's version, or rename or delete the run's to keep the source's,
  then repeat. A reused brokered sandbox is destroyed after the failure, with
  the run's version. Email tools refuse attachments with a replaced secret:
  attach a file without it.
- `BasicAuth` refuses cross-origin writes and WebSockets unless
  `same_origin_writes=False`, which lifts it for every origin, so restrict
  origins yourself; with `ServerSettings`, set
  `CAYU_SERVER_ACCESS__MODE=external`, unset the other `CAYU_SERVER_ACCESS__`
  variables and call
  `to_config(access=AuthenticatedAccess(dependency=BasicAuth(...)))`. Read fork
  controller conflicts from `detail.code`; other errors keep a text `detail`.
  Sum rollup `failure_kinds`.
- `KnowledgeReviewWorkflow.reject` replaces `reject_reviewed`: it requires
  `expected_revision`, `operation_id`, `reviewer_identity` and
  `reviewer_version` and returns a `KnowledgeReviewRejection`. An identical
  repeat with the same operation id replays; otherwise a missing entry raises
  `KnowledgePublicationConflict`, a settled one that or
  `KnowledgeRevisionConflict` (catch both), and a retirement already kept raises
  `ValueError`. If `keep` raises `ValueError` for an unreadable note, drop the
  proposal. `FlagKnowledgeTool` only flags and proposes: it loses
  `correct_directly`, `governance`, `activation_policy` and `allow_archive`; for
  edits register `ReviseKnowledgeTool` and `RetireKnowledgeTool`.
- Send knowledge dates as ISO 8601 with a timezone and check stored ones. Read a
  review decision from its own revision. Edits to line endings or trailing
  whitespace alone don't count. Accept evidence and confidence on replacement
  notes. In bulk SQLite hard deletes, pass `merge_index=False` for all but the
  last.
- Custom stores: `SessionStore.transition_status_and_checkpoint` needs the
  `materialize_deferred_input` argument, and a store with closure receipts needs
  `is_session_id_retired` and `last_retired_session_number`; `KnowledgeStore`
  needs `publish_entry_revision`, `read_removals`, the new `delete_entry`
  arguments and, for the publisher, `get_entry` and `read_evidence`;
  `NoticeStore` needs `delete_notice` and a two-argument `_change` callback;
  `EventWatcherStore.claim_event` needs `read_after` and `releases`; task stores
  with `supports_interrupted_task_handoffs` must apply `query` before `limit`,
  and `TaskStore.claim_task` must give out only the earliest unfinished task per
  `concurrency_key` that starts with `cayu.dispatch/session:`
  (`assert_dispatch_order_conformance` in the repository's
  `tests/core/task_store_conformance.py` checks it).
- `cayu eval compare` refuses cases with different trial settings: rerun the
  baseline. Direct `cayu eval run` JSON has `admission_count`, not `admissions`.
  A target's `trial_policy` must be an `EvalSuiteTrialPolicyV1`.
- On `MANDATORY_CONTROL_NOT_GATED`, run `cayu inspect --tool-routes` and fix
  `approval_gate`, require approval there, or give the remembering policy a
  control on that gate. If `ProjectImprovementDeclaration.allows_body_path` now
  refuses a file you want edited, protect the modules in a folder by name
  instead of the whole folder.
- Coding runs can end `patch_ready_for_delivery` with `no_effect_calls`, or
  `human_input_required` on `ask_user`: update branches. A coding-product run on
  `BrokeredSandboxCodingEnvironmentFactory` refuses `sync_back="never"`: use
  `"on_success"` or `"always"`.
- On `GitHubLookupIncomplete` from `comment_once`, call again later, or raise
  `max_pages` if the message says the page limit was reached. Use
  `GitHubRestTransport(transport=...)`, not a client. A Git push can return
  `ambiguous` instead of raising: check it and rerun.
- `cayu cloud gateway models status` is gone: use `show` or `list`. Drop
  `--allow-model-runs` and `--fork-budget-usd` from `compass enroll`. `compound
  watch --until waiting` returns earlier; `completed` waits for the end.

### Added

- `run_once(attempts=N)` returns the first completed attempt, or the last failed
  or interrupted one, so check `outcome.ok`. Tools can repeat effects;
  continuing a replaced one raises `SessionClosedConflict`.
- `RetryPolicy(retry_on_error_codes=(RetryErrorCode(...),))` retries requests
  the provider provably refused before running; anyone who may start a run on
  the server can set it. `RepeatedToolCallPolicy`, built on
  `LoopPolicy.before_tool_round`, stops repeated tool calls.
- `CayuApp.propose_tool_call_once` keeps one current approval per `subject`,
  `finish_tool_approval` finishes a decided call after a crash or raises
  `ToolApprovalFinishRefused`, and `inspect_decided_approval` reads its
  arguments if your human review policy allows it. `approval.calls` lists every
  call an inbox approval settles; when it is absent, approving may run more than
  the call named.
- `ctx.tools.run(..., at=ToolPlace(...))` runs tools listed in `Tool.runs_tools`
  that declare `runs_in_place`, in a workspace the tool built. Calls needing
  approval are refused; `ToolPlaceUnsettledError` means work may not have
  stopped.
- `ToolResult(no_outside_content=True)` adds no taint label. `dict(result)`
  always has the new key, so compare or store results with `model_dump()`.
- `StructuredOutputSpec.check_argument` reaches checks registered with
  `with_context=True`, in `StructuredOutputCheckContext`; HTTP callers can set
  it, so don't trust it.
- Hooks take `create_task_once` and `idempotency_key` on `emit_custom_event`; a
  `RuntimeHookRuntime` stand-in needs `task_store` and that key on
  `emit_hook_event`.
- `roll_over_session` takes `seed` and `metadata`, `cayu session rollover` takes
  `--seed-file`, and `WebFetchTool(links=True)` lists a page's links.
- The catalog and price book add `claude-opus-5-6`, `claude-sonnet-5-6` and
  `claude-fable-5-2` for the direct Anthropic API. `GatewayProvider` takes
  `api="responses"`; stored sessions can't switch APIs.
- `TieredPricing.per_request` and `ModelPrice.fixed(per_request=...)` add
  request fees; set `ModelProvider.may_repeat_requests` if your adapter retries.
  `BudgetReservation(settle="reported")` settles at the provider's charge; it
  needs `request_charge` on `ChatCompletionsProvider` or
  `reports_request_charge=True` on `GatewayProvider`. `BudgetLedger` adds
  `total_reservations(scope=..., key=...)` and `list_reservations(...)` for one
  budget key; they check no access, so check the key is the caller's.
- Notices take `role`, `agent`, `link`, `fields` and a `NoticeQuestion`,
  answered with `answer_notice`, `cayu inbox answer` or the dashboard; a late or
  different answer raises `NoticeConflict`. Handoff receivers opt in with
  `notice_details` and `notice_questions`. `get_notice_occurrence` and
  `list_earlier_notices` check no access, so check role and audience before
  showing one. `delete_notice` and `delete_notices_with_prefix` erase notices.
- `remember_knowledge` takes `supporting` and `contradicting` sources, and
  `confidence` with `EvidenceConfidence`. `ReviseKnowledgeTool` and
  `RetireKnowledgeTool` propose changes, or make them at once when your
  activation policy activates them, and `erase_knowledge_entry` erases an entry
  for good. If the entry is a maintenance proposal's replacement, the proposal,
  its route and its decision go too, and `result.proposals` and
  `read_maintenance_erasures` keep only ids, times and who proposed and decided.
  The sources stay and may hold the same text, so erase those too if it must be
  gone. `RememberKnowledgePolicy` takes `SimilarNoteRule`, `PendingNoteCap` and
  `require_change_evidence`; activation policies see `candidate_validity`, and
  `dropped_before` marks a dropped proposal made again.
- `cayu.app_database` runs an application's SQL on PostgreSQL or SQLite with
  `AppDatabase`, `SharedDatabase`, `migrate`, `lock` and `try_lock`; a lost
  commit answer raises `CommitOutcomeUnknown`. `cayu[sqlalchemy]` and
  `cayu[alembic]` add `create_app_engine` and `run_migrations`. `WholeDataMove`
  and `cayu data-move run` fill tables in one transaction. Stop servers that
  write them; the PostgreSQL lock in `docs/data-moves.md` is enough only for
  servers that read and write in one transaction.
- `create_task_unless_active` keeps one unfinished task per key.
  `run_event_watchers_until_idle` delivers pending events and returns. Before
  `cayu storage watchers --forget`, take the watcher out of the application and
  restart, or it starts again from the first event.
- `peer_message_tool` messages a standing agent; `run_standing_worker` serves
  several. To pick up approved tool changes, call `register_standing_deployment`
  in every worker before the first handler, from the thread's first turn.
- `ForkController(max_forks=...)` or `CAYU_FORK_CONTROLLER_MAX_FORKS` limits
  forks. A fork resume with an `Idempotency-Key` runs at most once.
- `BearerTokenAuth` checks tokens against SHA-256 digests. On Cayu's own server
  a token is a full operator login, whatever role it claims, unless `fallback`
  has role rules (`ProxyIdentityAuth`).
- `session_activity`, `tool_failure_owner` and `cayu session rollup` say who
  must act on tool failures, `environment_evidence` and `cayu session
  environments` which sandboxes are gone, and `describe_tool_routes` and `cayu
  inspect --tool-routes` which tools need approval.
- `build_coding_product_application(workspace_root=clone, repository=True)`
  works on any clone. It needs the `cayu-cloud` backend and, with a
  `package.json`, a Node image in `CAYU_CODING_REPOSITORY_IMAGE`;
  `fallback_revision`, a full commit id you trust, allows conflict markers in
  manifests and locks.
- `SyncBinding` and `BrokeredSandboxCodingEnvironmentFactory` take
  `copy_back_pattern` and `source_conflict_policy="writes_win"`, which needs
  `copy_back_scope="changed"` and a finite `max_total_bytes`.
- `LocalRevisionStore` keeps folder copies until you delete them and raises on
  Windows. Where containers or a network disk don't share its file locks, call
  `delete_leftovers()` only when nothing else uses the store. `GitRevision`
  reads files at a full commit id, and
  `WorkspaceInstructionsConfig(revision=...)` reads instructions from one.
- `cayu.connectors.github` adds `keep_issue_current` (can overwrite concurrent
  edits), `commit_to_pull_request_once` (raises `GitHubHeadMoved`),
  `checkout_commit`, `merge_base_into_checkout` (needs Git 2.38),
  `read_review_threads` and `read_commit_checks`; `connections_from_environment`
  takes `api_url`. `GitHubSlotCredentials` and `RemoteGitSlotCredentials` use a
  connection slot, which can't push files over about 3.75 MiB and needs the
  App's `workflows` permission to change workflows. In new `github-delivery`
  projects `build_github_connector` takes `credentials`, not `token_ref`.
- `EvalPlan(trial_policy=...)` and `cayu eval run --trials` repeat cases.
  `agent_run_eval_target` takes `structured_output` and `build_request`, which
  requires `implementation_revision` (see `source_files_revision`);
  `editing_scope_allows_path` checks a candidate's path. `cayu.testing` adds
  `try_tool_call` and `ScriptedModelProvider`.
- `cayu cloud bundle` writes the deploy bundle offline. `cayu cloud compound
  obstacles` lists mission obstacles and needs a Cayu Cloud that serves it.
- New projects with organizations have an `/inbox` page. To add it to an old
  one, copy the generated web and HTTP folders and inbox tests from a new
  project of the same name and options (keep your own files). In
  `integrations/http/__init__.py` pass `inbox=True` to `create_resource_router`,
  `may_decide=True` to `Person` and `inbox_page="/inbox"` to
  `build_generated_router`. In `web/src/agent/index.tsx` add `inboxArea` and set
  `operatorLinks: false` in `shell`. Call `/app/resources/inbox` instead of
  `/app/inbox`, and rebuild.
- Custom stores opt in: notices with `keeps_details` and `keeps_earlier`,
  knowledge with `enforces_note_rules`, sessions with
  `load_last_numbered_session`, `supports_controller_fork_limit` and
  `supports_queued_dispatch_receipt_sessions`. Task, budget and snapshot stores
  (`list_snapshot_pins`) raise `NotImplementedError` without the new reads.
- Repeating an inline dispatch, for example from a hook called twice after a
  crash, returns the first run's status with `metadata["already_started"]`;
  `dispatch_inline` raises `cayu.tasks.DispatchAlreadyStarted` with that
  `status`. `running` can mean that its process died. If pruned events leave the
  status unknown, it is `None` and `dispatch` raises too.

### Changed

- A closed runner raises `RunnerClosedError`, a `RuntimeError`; update alerts
  that match the failure kind `RuntimeError`.
- `LocalWorkspace` and `RunnerWorkspace` raise `WorkspacePathExcludedError`, a
  `ValueError`, for a path they leave out; `write_file`, `edit_file`,
  `delete_file` and `apply_patch` return `path_excluded`. `find_write_obstacle`
  returns what would refuse a set of writes.
- An explicit `ModelTarget` resume may change `context_selection`. Events from
  `emit_event` after a provider fallback retry reach the run's stream.
- Behind the Cayu Gateway, `error_code` is always the Gateway's own code; name
  those codes in `RetryPolicy(retry_on_error_codes=...)`.
- Saved task step results lose the 256 KiB and 50,000-value limits; one the
  database can't hold raises `TaskStepResultTooLarge`. Don't change a value
  before `run` or `save` returns. For cheap listing, a custom `TaskStepStore`
  overrides `list_step_sizes`.
- Storage retention keeps sessions an event watcher still waits for, and
  `app.apply_storage_retention(...)` registers declared watchers, even in a dry
  run. Remove retired ones with `cayu storage watchers`.
- `ExternalWaitHost.run()` retries a failed wait after 30 seconds, then twice as
  long each time up to an hour, and at once when the wait changes.
- `KnowledgeEvidenceRole` gains `CONTRADICTING`; code matching every role needs
  a case for it. Every rejected knowledge proposal records its reviewer.
- `CodingProductRunner.run()` raises `CodingProductAdmissionError` and records
  `failed` before any model call if the execution profile changed since
  admission; start again with new ids.
- `str(request.url)` of a signed link is `https://<host>/[signed]`; custom
  `transport` code and `FakeSandboxBroker` tests should read
  `request.url.raw_path`. `FakeGitHub` tree ids match Git's; update pinned ones.
- New projects with organizations have `/app/resources/inbox`, not `/app/inbox`;
  only a conversation's owner decides there. `--with app-database` calls
  `cayu.app_database`. Coding agents use the model slot `primary`.
- `cayu cloud compound changes approve --acknowledge-unverified` lets a
  signed-in person at a terminal approve when Cloud can't verify review rules.
- In Cayu Cloud, changing `budget.<name>.max_estimated_cost` for a
  `BudgetPolicy` limit with a `reservation` holds for the next model call
  without a restart, on every worker that shares the `SQLiteBudgetLedger` or
  `PostgresBudgetLedger`, once one of them has read it. Limits without a
  reservation and `budget.ceiling.*` still apply at a restart, and a
  `BudgetLedger` that replaces `reserve` or `reserve_batch` follows each
  process's own reads. A paused session resumes under the new amount with
  nothing to adopt, also when your code changed it.
- The external-agents guide says that a tool a coding CLI calls over MCP still
  runs if you approve it after the CLI gave up, while the run goes on, as in
  0.35.0. Deny such a late approval, since the model may have called the tool
  again, and raise the CLI's MCP time limit if people approve your tools.

### Fixed

- A session no longer stays `interrupting` when a stop meets a failing setup, a
  dead worker or a waiting stream consumer, and a message held behind a stopped
  tool round no longer blocks later runs.
- Approvals can be answered however their run ended, unless a stop retired them;
  after a failure or lost worker, call `recover_incomplete_session` first. A
  stream closed after the request interrupts with `tool_approval_required`.
- Repeating `approve_and_grant` finishes the call even past expiry, never
  recreates a lost grant, and is refused once the grant is revoked. A
  `tool.call.approval_denied` that ends the session keeps its metadata.
- `read_tool_call_proposal` no longer shows decided proposals as pending, nor
  `CayuApp.tool_terminal_publication_status()` published results as waiting.
- File changes through `call_tool` no longer fail the session with "Workspace
  capture changed the authoritative tool outcome." If one already failed, check
  its workspace, where the change did happen, and start a new session.
- Tool results stored before a crash can be published after a Cayu update or
  when long enough to become artifacts. `reconcile_tool_effect` no longer
  replaces a stored user answer under a static secret scope.
- `SyncBinding` copy-back settles a partly failed pass first and no longer
  deletes files others created. Recovery copies back files a dead worker owed:
  `source_conflict_policy="overwrite"`, the default, replaces source edits made
  meanwhile; `"require_revision"` refuses.
- A producer with a message queued behind it keeps its answer and edits if the
  save succeeds. Producers work with `LocalWorkspaceEnvironmentFactory`.
- With an egress adoption handler, `sync_back="on_success"` copies edits back
  before parking the sandbox, which stays adoptable if an optional save fails.
  Custom bindings must not match the old private outcome string for a completed
  session with a parked sandbox.
- `AdaptiveCompactionContextPolicy` sessions resume after catalog changes to
  models they don't use; `failover` still needs an adoption after an upgrade.
- Compaction and rollover no longer lose the user's original task, and a crash
  can't leave a rollover successor without its summary.
- Identical concurrent forks return the same child, and an unfinished fork no
  longer blocks its source; after a crash, resume the source before compacting.
- Task workers with a `query` no longer recover lost tasks it doesn't match, and
  workers no longer stop on a briefly slow or busy store. `TaskClaimLost` and
  `CompletionVerificationClaimLost` are no longer raised for stored results, nor
  `TaskGroupInvocationSettlementPending` for a slow store.
- Queued dispatches for a closed session fail once with `SessionClosedConflict`;
  `reconcile_abandoned_tasks` leaves reclaimed tasks alone.
- Timers that fire during a pause no longer leave inbox messages pending.
- Event watchers no longer stop when a pending event's session is deleted or
  their query changes; the event becomes a dead letter if it is gone or no
  longer matches. While two versions run side by side, set `lease_seconds` above
  the time between two passes.
- `ExternalWaitHost.run()` survives a wait it can't service, and interrupting an
  external agent run no longer ends the worker. Claude Code approvals can take
  as long as the run has left (`cayu guide external-agents`).
- A side session whose worker died as its result was kept is deletable after
  recovery. For one already stuck, before deleting the waiting session, call
  `app.inspect_clarification_services(ticket, context=ctx)`, then
  `app.reconcile_clarification_service(item.recovery, context=ctx)` for the
  matching item; `ctx` is a `CollaborationAccessContext` whose principal your
  access policy grants `request_readback` and `request_control` for the whole
  scope.
- `LocalRunner` and direct MCP stdio servers stop all processes of a cancelled
  launch, and zombie processes no longer count as failed cleanup.
- The Anthropic Messages provider retries `overloaded_error` on HTTP 503, and
  `ModelSlots.start()` works across `asyncio.run()` calls.
- SQLite loads task graphs of more than 129 tasks, `sqlite_url(path)` names
  Windows files, a read-only `PostgresSessionStore` verifies receipts, and
  `PostgresMemberships` accepts an application engine's `raw_connection`.
- Overlapping deliveries of one `remember_knowledge` call return the stored
  note, and dates outside years 1 to 9999 are refused clearly (HTTP 422).
- GitHub: `plain_text` stops mentions written as character references,
  `comment_once` no longer posts twice after a restart, and pull request writes
  GitHub answers unusably are `ambiguous` and looked up, not `failed`.
- Signed links no longer appear in httpx's request log.
- `cayu eval run` checks `--output` and `--html-output` before the first trial;
  if a later write fails it exits 2, and JSON that can't reach `--output` goes
  to standard output.
- `watchInbox` and `watchSessions` notice changes under the same id.
- Newly generated projects accept list and map settings, a blank `CAYU_PROVIDER`
  and an ignored `data/` directory; existing ones keep their files.
- `TaintAwareToolPolicy` counts a source that waits for approval, for example
  behind `ApprovalFloorToolPolicy`, when it judges the later calls of the same
  round. Before, one approval ran the source and also a protected call after it
  that the policy would have denied or asked about. One decision still settles
  the whole round, and a protected call that must be asked about is listed in it
  as waiting.
- With a `human_review_policy`, a parent whose reviewed approval or answer
  started a subagent goes on when that subagent has waited for a person and
  finished; it stayed `interrupted`. This doesn't free parents that 0.35.0
  started: end each with `close_session` and start the work again. A decision
  accepted before you set a policy still doesn't go on.
- Large metadata no longer pushes a business approval's outcome, condition,
  approver and tiers out of its event, where `business_approval_audit` reads
  them. Your own metadata is cut first, to 12 KB in all with
  `metadata_truncated`; only a condition that is itself over 12 KB is shortened.
  Events stored earlier stay as they are.
- When a run fails and its worker dies before cleaning up,
  `reconcile_orphaned_sessions` copies its files back, if `sync_back` is
  `"always"`, and removes the sandbox, also when the run worked on a task. This
  doesn't cover sandboxes another process can't reattach to, such as those of
  `BrokeredSandboxCodingEnvironmentFactory`: files not yet copied are lost with
  them. Runs lost on 0.35.0 stay as they are.
- A queued dispatch that can't start yet no longer keeps a worker from other
  sessions' dispatches.

### Known issues

- With `source_conflict_policy="overwrite"`, the default, a worker that lost its
  session can copy its old files over newer ones in the source, as in 0.35.0.
  Set `"require_revision"` where that matters.
- Deleting a session while a worker starts its queued dispatch can stop
  `run_worker` with `KeyError: Session not found`, as in 0.35.0. Cancel or
  finish its dispatches before deleting a session. If it happens, restart the
  worker; the other work goes on, and `cayu task fenced` lists the dispatch left
  `claimed`.

### Rolling back

0.35.0 opens a database that 0.36.0 migrated. Most of what follows applies only
once a new feature has been used.

- 0.35.0 can `resume` ordinary 0.36.0 sessions, except under a `BudgetPolicy`
  limit with a `reservation`, but its `recover_incomplete_session` refuses them.
  It refuses to continue sessions with `check_argument` or `api="responses"`,
  and, until you adopt `context_selection` and `runtime`, even completed
  `AdaptiveCompactionContextPolicy` sessions on the bundled catalog.
- 0.35.0 refuses a `RetryPolicy` with `retry_on_error_codes`, a budget limit
  with `settle="reported"` or any fee in its price book, coding-product results
  with `no_effect_calls` or from a clone of another repository, and rebuilding a
  `ToolResult` with `no_outside_content`. It won't save a step result over its
  limits, and listing that task's steps answers 422 until the step is forgotten.
- Before rolling back, finish sessions whose price book has a fee, deliveries
  through a credential slot and `writes_win` copy-backs. Decide proposed
  knowledge retirements: keeping one on 0.35.0 republishes the entry.
- Update every worker before using `retry_on_error_codes`, `no_outside_content`,
  notice questions, or notices with a role, agent, link or fields. Don't use
  `check_argument` while you may still roll back.
- Standing enrollment: before switching writers, finish pending work, publish
  staged completions under the old build and drain workers that don't track
  `excluded`. A 0.35.0 worker can lose exclusions or advance across a gap.
- 0.35.0 shows a notice question as a plain notice; raising it again there with
  other words or as a new occurrence removes the question.
- 0.35.0 doesn't check fork resume keys, so a key may run twice, and it may
  repeat a copy-back that has nothing left to copy.
- 0.35.0 can redeliver an event given up on because its watcher's query changed.
  Watcher queries of 0.35.0 processes beside 0.36.0 don't protect sessions.
- 0.35.0 hides contradicting knowledge evidence and omits it from new revisions;
  its retention can delete a session or artifact only that evidence names.
- After 0.35.0 deletes a `create_task_unless_active` task with `allow_repeat`,
  the key's next call on 0.36.0 raises an error naming the row to delete.
- 0.35.0 reports answers with `turn_completed` as `stopped` and shows
  `counts_as_request: false` steps as unpriced.
- 0.35.0 refuses sessions that 0.36.0 started under a `BudgetPolicy` limit with
  a `reservation`, in the same way as on the upgrade: adopt with
  `profile_adoption`, and finish waiting and sleeping ones first. 0.35.0
  workers, also beside 0.36.0 ones, keep the budget amount they started with, so
  a lowered cap doesn't hold for them.
- 0.35.0 ignores a chosen `dispatch_id` on inline dispatches, so a repeat runs
  the work again; an id that ran on 0.35.0 also runs once more after the
  upgrade. 0.35.0 doesn't keep the order of one session's dispatches across
  queues. Dispatches still waiting when you switch versions, in either
  direction, fail once: let them finish first, or send them again.
- Before rolling back, call `recover_incomplete_session` for each session
  stopped on 0.36.0 that still owes a copy-back: `cayu recovery plan --status
  interrupted` shows `completion_finalization_pending` under
  `environment_recovery`. 0.35.0 refuses to recover or resume one whose turn had
  completed; there, `close_session` still copies its files back while the
  sandbox exists, but ends the session.
- 0.35.0 again runs a protected call that follows a waiting taint source in one
  round, and its inbox names only the first call. Before approving there, run
  `cayu session tools SESSION_ID --limit 1000` and read on with `--offset` to
  the last page, because calls come oldest first: deny if a protected tool is
  listed as `approval_pending`. End with `close_session` any session whose
  approval 0.36.0 refused: approving it on 0.35.0 runs the protected call.
- 0.35.0 still refuses to erase a published proposal's replacement, and
  publishing an erased proposal again there fails with a database error,
  `proposal_erased`.
## v0.35.0

Upgrade: Run `cayu storage migrate`: storage moves from revision 173 to 175.
Both new revisions only add a column and a table, and the compatibility floor
stays at 161. Stop the 0.34.0 processes before starting 0.35.0 ones if an
application budget reserves spend, because the two versions don't count each
other's reservations (Breaking changes). A stored execution profile names the
Runtime version, so before upgrading or rolling back, let turns queued through
`TaskStoreDispatcher` and parents waiting in the foreground for a subagent
finish on the version that started them; with an `ExecutionProfilePolicy`, also
let sessions that sleep or wait for an answer finish. After that, a deploy can
be rolled back to 0.34.0 by redeploying it. 0.34.0 can't read some records that
agents working together make on 0.35.0, so read Rolling back first if you use
`cayu.collaboration` or fork from context views. Server contract stays 95 and
app manifest schema stays 20. Read Breaking changes also if a task series uses
`FIRE_ONCE`, if you use `cayu cloud runtimes`, or if you deploy schedules to
Cayu Cloud. Read them too if your code reads the text of a collaboration
request.

### Breaking changes

- The ledger's count for a `BudgetPolicy` limit with a `reservation` starts over
  once, when the application upgrades, and again if it rolls back: each version
  counts only the reservations and charges it recorded itself. Cayu still checks
  the spend in stored session events, but those leave out calls charged in full
  because their usage is unknown, such as timeouts, and sessions deleted since.
  Even a used-up budget can become available again. For a cap that must hold,
  stop the old processes, work out what is left before switching versions and
  lower the cap to it for the rest of the window, or stop dispatching if nothing
  is left.
- A task series with `misfire_policy=FIRE_ONCE` catches up with one run after an
  outage. It used to run twice: the occurrence already queued, and then the
  latest one missed. An application that needs one run per occurrence reads
  `metadata["cayu_series"]["missed"]` and does that work itself.
- `RunCommandTool` shows the model the redacted arguments of its own earlier
  calls, within the existing size limits. Events and the transcript still hide
  them. Requests of an agent that runs commands get somewhat longer. A subclass
  can return `False` from `retain_arguments_for_model` to keep the old behavior.
  Other tools that already kept their arguments for the model now also do so
  after an approval or a question.
- `cayu cloud runtimes hold`, `release-hold` and `retire` are removed. Instead of
  `retire`, destroy the Releases that run the artifact with
  `cayu cloud deployment destroy DEPLOYMENT_ID --application AGENT --wait`; Cloud
  retires the runtime with the last one. A hold has no replacement: to keep a
  Release you can roll back to, don't destroy it.
- `cayu cloud deploy` and `cayu cloud init` check every field of a schedule and
  refuse values that Kubernetes would refuse, such as `cron(0 25 * * ? *)`. A
  `TZ=` or `CRON_TZ=` prefix is refused in favor of `timezone`, and `@every` in
  favor of `rate()`.
- `drain_environment_cleanups()` and `aclose()` retry a failing workspace save
  once per call instead of until their deadline. Call the drain again, or
  recover the session, to retry.
- A wait's `WaitEvidence.commitment` is a SHA-256 when the outcome's commitment
  was other text. The original stays on the request's outcome receipt.
- A collaboration request keeps text longer than about 2,500 characters beside
  the request, so `receipt.expected.intent.request.content` can be an
  `ExternalContentRef` where it was always a string. Read the text with
  `await app.read_collaboration_request_text(receipt.expected, context=context)`,
  which returns it in either form. A plan keeps a long recipient request the
  same way.

### Added

- `await app.delete_task(task_id)` deletes a finished task and what is stored
  with it: input, result, receipts, saved steps, progress and every attempt of
  its `retry_policy`. `POST /api/tasks/{task_id}/delete` and `cayu task delete
  TASK_ID` do the same. The deleted work isn't queued again unless you pass
  `allow_repeat`. See `docs/control-plane.md`.
- `Task.first_started_at` keeps when a restarted or deferred task first started.
  `task.first_started_at or task.started_at` is when the whole run began. The
  API, `cayu task show` and the task page show it.
- `cayu.tools.background.background_tool`: a standing agent queues an approved
  command, keeps answering while a separate worker runs it, and gets the outcome
  as a later message. With a `BackgroundStream` it can also get the command's
  output while it runs. See `docs/standing-agents.md`.
- Hosted web search works under a strict spend cap when the number of searches
  is limited and priced: `AnthropicWebSearch(max_uses=...)`, and
  `OpenAIWebSearch(max_uses=...)`, which is new and is sent as `max_tool_calls`.
  The budget holds that many searches for each model call. A search without a
  limit, or a model without a search price, is still refused. See
  `docs/web-fetch.md`.
- `cayu.knowledge.upkeep`: `knowledge_upkeep(app)` registers the check that flags
  an entry past its date, `KNOWLEDGE_UPKEEP_PROMPT` asks the agent to record what
  a note rests on and until when it holds, and `count_knowledge_upkeep(store)`
  counts the entries that do. New projects with the `knowledge` capability have
  the first two. To add them to an earlier project, see
  `cayu guide knowledge-upkeep`; the agent also needs `current_time_tool(app)`.
- A context view can hold the source session's whole history: publish it with
  `CONTEXT_VIEW_WHOLE_HISTORY`, and a session forked from it knows what the
  source read, not only its last answer. Views of up to 8 MiB can be selected
  and forked. See `docs/context-views.md`.
- Agents can send each other answers and text of up to 128 KiB. A long text is
  passed as `append_peer_content(..., text=...)` and named by a
  `PeerContentReference`. See `docs/session-exports.md` and
  `docs/peer-content.md`.
- A recipient that was forked from another session can answer its request
  through retained producer output, and `CollaborationHost` can run it. Give its
  execution request the complete first input.
- The selected recipient can decline a collaboration request before admitting
  it. The sender sees `declined`.
- `CollaborationRegistration` and `SessionExportRegistration` take
  `observation_timeout_s`, how long a store operation or an export is waited for.
  It stays 10 seconds when unset.
- `CayuApp(allow_unaccounted_external_tools=True)` lets agents run external tools
  under common-root budget binding. What such a tool spends isn't counted.
- `memory_mib` on `SandboxBrokerClient.create`, `open_brokered_sandbox`,
  `BrokeredSandboxCodingEnvironmentFactory` and `BrokeredCodingBackendOptions`
  asks for a sandbox's memory. It needs a Cayu Cloud that supports sandbox
  memory.
- `cayu cloud` schedules take what a Kubernetes CronJob takes: five-field cron
  and `@yearly` to `@hourly`, besides `rate(...)` and `cron(...)`. The new forms
  need a Cayu Cloud that supports them; an older one refuses the Release and
  names the forms it takes.
- `cayu cloud organizations limits show` lists every quota that Cayu Cloud
  reports, with what is used of it and where its value comes from.
- A collaboration request takes up to 16,384 characters of text, and every
  accepted request leaves room to plan, answer, cancel and expire it. See
  `docs/collaboration-requests.md`.
- An edit of a knowledge entry can set or remove its valid-until date and set
  its basis, with or without new text: `cayu knowledge` and the API take them.
  A changed date settles the flag for a passed date, so an entry keeps its id
  and history. See `docs/memory-foundation.md`.
- The coding product runs in a brokered sandbox as well as in Docker. It binds
  the image build inputs the broker reports and takes the same final Git
  evidence. A product run needs a clean Git checkout on both. See
  `docs/coding-product.md`.
- `cayu.sessions.active_time_limit(store, seconds, sessions=SessionQuery(...))`
  gives the sessions that retry one item a shared limit on the time they are at
  work: each new run gets what the earlier ones left, pauses don't count, and
  entering raises `ExecutionDeadlineExceeded` once the limit has ended a run.
  `active_seconds(store, query)` returns the time used. See the long-running
  guide, which also gains "Cancel a whole job": cancel a job's tasks by label
  and close the sessions that wait for a person.

### Changed

- Changing the amount of a `BudgetPolicy` limit that reserves spend no longer
  makes it a new budget: what was reserved and spent counts against the new cap.
  A session paused under the old cap still needs the change adopted.
- A streamed request that the provider refused with HTTP 400, 401, 402, 403, 404
  or 429 releases its budget reservation. Server errors, broken streams and
  deadlines are still charged in full, because work may have started.
- Collaboration operations check each contract and stored record once, which
  takes much less CPU time.
- A collaboration wait covers about five or six short requests, where three were
  refused, and one that is too large says how many targets it has.
- Failures of collaboration and session exports say why: `CollaborationStoreBusy`
  and `SessionExportStoreBusy` for a locked database, `SessionExportContended`
  for a lost race, `RequestExportCapacityExceeded` with a `reason` for a limit,
  and `HostInspection.failures` for a host pass. Each extends the type that
  callers catch today.
- An agent that finished its answer while messages were still queued ends
  `interrupted` with the reason `producer_completed_with_queued_messages`.
- Failed model attempts record whether the provider refused the request or sent
  an error in an open stream, and whether the request was streamed.
- With `command_cleanup="command_or_sandbox"`, `run_command` and `run_check`
  keep their Docker container after a timeout or cancellation once the whole
  process tree is proved gone. The timeout is reported about two seconds later.
- `cayu cloud` commands show Cloud's own reason for a refusal instead of saying
  that an Organization admin is required.
- Sending a knowledge entry the text it already has no longer settles its other
  open flags.
- Docstrings of the approval, proposal and knowledge calls, and the long-running
  and knowledge-upkeep guides, say what Cayu keeps and what an application
  still has to store itself.
- The bundled model catalog and price book carry provenance dated 2026-12-26.
  The models, their capabilities and the prices are unchanged.

### Fixed

- A stop that lands while a run publishes its own failure leaves one outcome, and
  `resume` works afterwards.
- Recovery finishes a stop that was decided while a model call was unanswered,
  without calling the model again. When the budget ledger can't settle the call,
  it changes nothing, and a ledger restored from a backup no longer keeps the
  server from starting.
- Recovery settles a lost auxiliary model call when the tool's environment is
  gone, keeps a woken tool in manual recovery after an inconclusive receipt
  lookup, and doesn't fail a continuation as stalled when its session just took
  new input.
- A due wake resumes a run that has request loop policies.
- A linked task that fails before it starts, while an external wait is being
  armed, ends its session as failed.
- A producer that answered but can't save its workspace settles as failed or
  stopped, so its request can be closed and the application shuts down.
- A Docker command that fills `/tmp` keeps its result and its container. If the
  receipt can't be saved at all, `loss_reason` is `sandbox_disk_full`.
- After a worker is lost, recovery verifies that a timed-out Docker command has
  stopped before it keeps the container, and saves the result before it removes
  one.
- `SyncBinding` can replace a directory with a file at the same path, and a file
  with a directory.
- `CayuApp.propose_tool_call` and `CayuToolBridge` work under a budget binding
  that names a provider or a model.
- An interaction's result no longer includes answers that were part of the
  session's first input.
- Deleting a session also deletes the copies of its tasks that SQLite and
  PostgreSQL kept in receipts. Copies left by earlier deletions stay.
- The sandbox watchdog never reports more memory for a command than its sandbox
  uses.
- Python's garbage collection can no longer deadlock every provider stream in
  the process by collecting an abandoned stream on a thread that holds the
  deadline lock.
- A budget stop publishes the rest of the turn's and the session's events when
  the caller closes the stream at that point.
- Recovery closes an approval round whose other calls already have a staged
  result, without another approval retry.
- A collaboration host frees a maintenance slot when an election's deadline has
  passed or a cleanup's write was lost. Before, the slot stayed taken.

### Known issues

- An agent that answers another agent's request loses the answer when a message
  was queued behind it and its session has a workspace that must be saved
  first. The session ends `interrupted` with the reason
  `producer_completed_with_queued_messages`, the request fails, and a
  `SyncBinding` with `sync_back="on_success"` doesn't copy that turn's edits
  back. Without such a workspace the answer is delivered.

### Rolling back

0.34.0 can't read these records, and works with everything else:

- an exported answer or peer text stored beside its record because it was too
  long for it, and a context view stored that way. It can't delete a session that
  holds such an export either;
- an export refusal kept with the reason `record_too_large` or
  `retained_capacity`;
- the output records of a producer that was forked;
- a collaboration wait that only the new size limit admits;
- a collaboration request or a plan whose long text is kept beside it.

Finish a rolling upgrade before you create any of them. During one, a 0.34.0
worker leaves a Docker command that timed out on 0.35.0 unresolved, and one whose
receipt went to `/dev/shm` with an unknown outcome.

## v0.34.0

Upgrade: Storage stays at revision 173 with compatibility floor 161, so an
application already on 0.33.0 has nothing to migrate; from an earlier release,
run `cayu storage migrate` first. An agent with `ListFilesTool` needs a step
first: its sessions from 0.33.0 can't be resumed unless the application adopts
the change (Breaking changes). A stored execution profile names the Runtime
version, so before upgrading or rolling back, let turns queued through
`TaskStoreDispatcher` and parents waiting in the foreground for a subagent
finish on the version that started them; with an `ExecutionProfilePolicy`, also
let sessions that sleep or wait for an answer finish. After that, a deploy can
be rolled back to 0.33.0 by redeploying it. 0.33.0 doesn't know the new task
types, so before rolling back also stop taking new events, finish or cancel
reminders and monitors, and let standing-agent and `email-event.v1` tasks finish
on 0.34.0. Don't cancel those two: a cancelled standing event blocks later
messages on its thread, and a confirmed reply whose task is cancelled is neither
in the waiting mail nor in its session. Server contract stays 95 and app
manifest schema stays 20. Read Breaking changes also if an agent sends email or
you call `deliver_outside_content`, if your shell sets
`CAYU_CLOUD_ORGANIZATION`, if your CI runs `cayu check --fail-on warning`, or if
you implement your own stores.

### Breaking changes

- `ListFilesTool` leaves out `.git`, `.hg` and `.svn`, and its description says
  that excluded folders aren't listed. Pass `exclude_directories=()` to list
  them again. The new description changes the tool's part of the execution
  profile, so resuming a session that an agent with this tool started on 0.33.0
  raises `ExecutionProfileMismatchError`, whatever `exclude_directories` is.
  Finish paused work before upgrading. For later turns, start a new session, or
  adopt the change with an `ExecutionProfilePolicy` and
  `ResumeRequest.profile_adoption`. Rolling back is the same.
- `search_text` searches the workspace's own folder when that is a folder below
  the runner's, so its paths are the ones `list_files` and `read_file` take. It
  used to search the runner's whole folder. To search more, give the workspace
  the wider folder.
- Registering an agent with `email_send` in an application with a task store now
  also handles `mail.reply`, `mail.bounced` and `mail.complained` on that slot:
  a reply is added to the session that sent the mail, and a session whose turn
  had ended or whose run was cut off is resumed with it. An event your
  application handles itself stays with your handler, so to keep the old
  behavior, handle the three events with `on_connection_event`. A worker whose
  query names task types has to include `email-event.v1`; without a worker for
  it, replies wait as ordinary mail. Don't leave 0.33.0 workers running beside
  0.34.0: one that takes every task type hands a reply's task to your own
  handler.
- `cayu.sessions.deliver_outside_content` resumes an interrupted session whose
  run was cut off: its worker or caller went away, or it reached its turn's
  limit on time or model steps. It used to leave the content queued. Closing a
  run's event stream is a cut-off too, so call `interrupt_session` while the
  session runs if it should stay stopped. A session stopped by a person, by
  cancelling its task, by a loop policy or by a limit on tokens, tool calls or
  cost still keeps the content queued, and so does one that no resume can
  continue. `takes_outside_content` answers by the same rule; pass it the
  `prepare_resume` you deliver with.
- A run that ends because its task was cancelled records the `reason`
  `task_cancellation_requested` in `session.interrupted` instead of
  `event_stream_closed`. Update code that looks for the old value.
- `FakeEmail.bounce` in `cayu.connectors.email.testing` is async: write
  `await fake.bounce(...)`.
- `CAYU_CLOUD_ORGANIZATION` now also applies outside `cayu cloud`: to every
  command that takes `--application`, such as `cayu session`, `cayu inbox` and
  `cayu task`, and to a local process's toolkits from Cayu Cloud. A shell that
  sets it moves them to that Organization, an empty or malformed value is
  refused, and an API key for another Organization gets `organization_mismatch`.
  Unset it, or name another one with `--organization`.
- `cayu check` warns with `EDITING_SCOPE_UNSTATED` when the objectives file has
  no `scope` under `[mutable_surfaces]`, so a project whose CI fails on warnings
  can start failing. State what the file means today: `scope = "restricted"` if
  it lists `body_paths`, and `scope = "whole_agent"` if it lists none.
- `cayu cloud deployment promote` and `cayu cloud rollback` refuse a Release
  that could bypass mandatory review, with
  `unverified_release_consent_required`, until a signed-in person inspects it
  and passes `--acknowledge-unverified`. An API key can't accept the risk.
  `cayu cloud deployment retry` refuses to publish such a Release again when it
  was selected without that decision, even with the flag: run
  `cayu cloud rollback` with the flag on the same Release first. Once the
  decision is recorded, a retry needs no flag. Other Releases need nothing new.
- A caller with read-and-decide access is refused at a control-plane address
  that the host application replaced with a route of its own. Call it with full
  access, or serve the host's route at another address.
- A custom `TaskStore` that sets `supports_task_event_execution` has to
  implement `check_claimed_task_event(opened)`, one atomic check of the claim
  and its event; without it, an unattached, unscheduled restartable task that
  runs for an event fails before its handler runs. A custom `SessionStore`
  without atomic resume admission gets `NotImplementedError` when a failed or
  interrupted turn is resumed under another task event. See
  `docs/task-event-execution.md` and `docs/runtime-contracts.md`.
- `FakeSandboxBroker` runs four commands at once in a sandbox and answers
  `sandbox_busy` to one more, as Cayu Cloud does. A test that ran more at once
  through its runner sees them queue.

### Added

- Standing agents: `cayu.standing.register_standing_agent` gives each thread,
  such as an issue or a chat, one lasting session.
  `agent.enqueue(app, thread_key=..., event_id=..., text=...)` adds a message
  once per event id, and messages of a thread are handled in order while other
  threads go on. When a worker stops in the middle of a delivery, a retry finds
  the original turn instead of sending the message again, also after a question,
  an approval or a wake. `StandingDeployment` applies changes to direct tools
  that the host approved, between finished turns. See `docs/standing-agents.md`.
- `cayu.tools.reminders.reminder_tool`: an agent schedules a message to its own
  conversation without pausing it.
- `cayu.tools.monitor.monitor_tool`: an agent watches the output of a command
  the application allows, and its conversation gets one message at the first
  change. The application sets how often and how many times it is checked, and
  the checks don't call the model.
- `app.run_tool_call_once(agent, tool, arguments, session_id=...)` runs one of
  an agent's tools from application code, without a model turn, and can be
  called again after a crash. A finished call returns its stored outcome. If the
  process died during the call, a `NONE` or `IDEMPOTENT` tool may run again
  under the same idempotency key, and an `EXTERNAL` one that had started is not
  sent again but reported as `unsettled`. See `cayu guide lost-worker`.
- A handler of a restartable root task that has no session and no managed
  schedule can return `cayu.tasks.TaskDeferred(delay_seconds=...)` to put the
  task back until later, without spending a restart.
- `OutsideContentDelivery.awaits_run` says that `deliver_outside_content` left
  the content to a run in progress. Deliver it again later with the same key, in
  case that run is cut off first. Replies to an agent's mail do this by
  themselves.
- `email.resume_on_reply(app, ...)` returns replies to their session for an
  application that sends with `EmailClient`, and sets how its sessions resume.
  Confirming mail can answer `reserved`: the reply is still on its way to its
  own session. `FakeEmail` gains `deliver_to`, `events` and `send_again`.
- `cayu cloud email` works with an Agent's address, senders, held mail,
  messages, activity and daily sending cap. `cayu cloud inbox show`, `approve`
  and `deny` read and decide held mail and proposed senders, and
  `cayu cloud service status` says where the Agent's email stands. It needs a
  Cayu Cloud that serves agent email.
- `cayu cloud notifications emails` chooses which notifications reach you by
  email. `cayu cloud notifications show`, `groups`, `destinations`,
  `agent-people` and `administrators` manage the Organization's. Both need a
  Cayu Cloud that supports them.
- `--organization ORG_ID` on every command outside `cayu cloud` that takes
  `--application`. The follow-up commands they print carry it.
- `cayu cloud inbox list --application NAME` with `--from-records`, `--unread`
  or `--fyi` lists that Agent's rows of Cloud's own records without waking it.
- `cayu.sandbox_broker.open_brokered_sandbox(client, egress_mode=...)` holds one
  Cayu Cloud sandbox for a block of code: it waits for the sandbox, keeps its
  lease and destroys it when the block ends. `docs/environment-factories.md`
  shows how to lend it to several runs.
- A tool can run Claude Code or Codex in its session's own sandbox, when the
  sandbox can open interactive processes: pass `ctx.runner` to
  `runner_agent_launch`. Every process ends with the tool call. See
  `cayu guide external-agents`.
- `cayu generate portable --agent NAME --answer-tool TOOL` writes an evaluation
  adapter, `cayu.evals.portable.PortableAdapter`, that records the agent's final
  answer without running the answer tool. The coding preset needs its own.
- For missions, on a Cayu Cloud that supports each:
  `cayu cloud compound start --case-id` and `--confirmed-case-candidate-limit`
  choose the case and how many candidates are checked, and
  `approve-plan --confirmed-case-candidate-limit` confirms the count that
  `status` showed. `cayu cloud cases confirm --wrong-example-stdin` and
  `add-wrong-example` attach a private wrong answer. `mission-policy`,
  `set-mission-policy` and `withdraw-mission-policy` manage private trials, and
  `set-sealed-allowance` and `withdraw-sealed-allowance` the sealed submission
  allowance.

### Changed

- A command over a sandbox's limit waits in line until one of the runner's own
  commands ends, instead of failing after two minutes. It still fails with
  `SandboxBusyError` after that time when only interactive processes or another
  process hold the places. `SandboxRecord` has `max_running_commands`.
- `RunnerWorkspace.create_bytes` and `replace_bytes` and every `E2BWorkspace`
  write check the content's SHA-256 in the guest before changing anything.
  Content that arrives incomplete raises
  `cayu.workspaces.WorkspaceContentTransferError` and can be sent again;
  `write_file` and `edit_file` return it as a refusal.
- `RunnerWorkspace.write_bytes` on Lambda MicroVM and Kubernetes sandboxes
  writes a file over about 18 MB in parts instead of refusing it. The guest's
  temporary directory needs room for the file.
- On E2B, sending and closing a command's stdin count against its timeout.
- New projects with evals request `scope = "whole_agent"` for improvement
  missions. Existing projects keep their file.
- A started restartable task without a session or schedule is no longer
  restarted or cancelled automatically after its worker is lost while a local
  execution attempt of it is unresolved. `cayu task fenced` says that a person
  settles it.
- A recovery item shows no `decisions` to a caller who may read and decide but
  not recover, and the CLI says who can help.
- `cayu cloud api-keys create --scope` takes any scope Cayu Cloud has, such as
  `sandboxes`; Cloud refuses an unknown one.
- `cayu cloud cases write` and `writes` show each writer's result as text, and
  `inbox deny --help` explains how a reason helps case review.
- CLI help, warnings and errors say app for an outside service and toolkit for
  its ready tools, where they said connector. The line `cayu serve` prints
  starts with `Toolkits:` instead of `Connector tools:`. Commands, flags, error
  codes and manifest keys are unchanged.
- The server warns at startup when FastAPI is outside the supported range.

### Fixed

- Inbox listings no longer miss an approval with very long arguments (up to 16
  MiB of stored copies, about 4 MB of arguments), one with an explicit `null`
  argument on PostgreSQL, or one whose worker stopped before it recorded the
  interruption.
- A stop that lands while a run records its pause for an approval ends the
  session once, and `resume` works afterwards. A run that was itself finishing
  an interrupted tool round still leaves that approval pending.
- Recovery publishes a stop that was already decided when the agent has since
  lost a tool, instead of failing on every sweep, if no model call, tool round
  or wait is left to settle.
- `cancel_task` works on a task without a managed schedule after its worker was
  lost, until the task restarts: recovery then settles it as cancelled. It used
  to be refused, and recovery could run the task again.
- An approval that expires and declares a revision is denied, and the run goes
  on.
- Two callers that resume a session at once: the one that loses gets a conflict,
  and the winner keeps its deadline.
- Recovery settles a closed approval by the task store's clock, finds a sleep
  that was opened without being scheduled when its environment is gone, and lets
  a reviewed answer's reconciliation be sent again.
- Budgets: a completed call under a shared root budget charges its actual cost
  when its request evidence is redacted, and so does a compaction whose lease
  can't be renewed as it ends. Recovery accepts a reservation whose provider
  added billing evidence, and charges the reserved amount when redaction hides
  the exact one.
- `OpenAIProvider` and `OpenAISubscriptionProvider` refuse a structured output
  schema whose `pattern` uses a regex lookahead or lookbehind before a session
  is created, and name where it is. OpenAI refuses it on the first model call.
- An E2B command that ends after all its input was sent, but before its stdin is
  closed, keeps its result, and the runner stays usable.
- Member permissions stay the same whichever way FastAPI reports a route's
  address.

## v0.33.0

Upgrade: Run `cayu storage migrate` before deploying: storage moves from
revision 172 to 173, which adds one nullable column to `cayu_task_progress`.
Task progress stores need it; session and task stores still open revision 172.
The compatibility floor stays 161, so 0.32.0 keeps working on the migrated
storage. A stored execution profile names the Runtime version, so before
upgrading or rolling back, let turns queued through `TaskStoreDispatcher` and
parents waiting in the foreground for a subagent finish on the version that
started them; with an `ExecutionProfilePolicy`, also let sessions that sleep or
wait for an answer finish. After that, a deploy can be rolled back to 0.32.0 by
redeploying it. Server
contract stays 95 and app manifest schema stays 20. Read Breaking changes if
scripts read plain `cayu cloud inbox list`, if people decide approvals through
open human reviews across the upgrade, or if you call `codex_proxy_overrides`
yourself.

### Breaking changes

- `cayu cloud inbox list` prints Cayu Cloud's own records of what waits instead
  of reading every Agent. An Agent's rows lack `decisions` and may have
  `title: null`, and the result no longer lists `agents`. Use
  `cayu cloud inbox list --from-agents` for the old listing. A Cayu Cloud
  without those records answers `inbox_records_unsupported`.
- A human review can show more than before: a one-line summary chosen by its
  policy, which `ToolArgumentReview` sets from a `title` argument or the first
  listed one, and long values whole. `HumanReviewField.text` has no length limit
  of its own, the view's fields together may take 1 MiB (was 16 KiB), and
  `ToolArgumentReview` shows each argument in one field instead of pieces such as
  "body (1/8)". A review reference taken before the upgrade no longer matches
  when the view now has a summary or a long argument: inspect the review again
  before deciding. A client that shows review fields has to show each one whole:
  one that cuts them would let a person approve text they haven't seen. Rolling
  back is the same: inspect open reviews again on 0.32.0.
- `codex_proxy_overrides` no longer sets Codex's project-doc and web-search
  switches. `CodexAgentAdapter` sets them for every run, with or without a proxy;
  a launch that uses the overrides without the adapter has to set them itself.

### Added

- `CAYU_HUMAN_REVIEW_KEY`: a human review policy such as `ToolArgumentReview`,
  and the knowledge review wait seal, work without an alias keyring when it is
  set. It is the unpadded base64url encoding of 32 to 512 random bytes, read once
  when the app is built. An explicit `binding_key` and the alias keyring still
  take precedence. The key binds no store; changing it only makes open reviews
  stale. `cayu keys generate --review-key` makes one, with `--keys-only`,
  `--env-file` and `--replace` as for a keyring.
- `POST /api/inbox/{item_id}/ask` and `cayu inbox ask ITEM_ID "QUESTION"` ask the
  agent about a waiting approval or question without deciding it, and `GET` on
  the route reads the conversation. The answer comes from a fork of the paused
  session with no tools, charged to the paused session's budget. With the managed
  setting `inbox.ask_tools` (or `CayuApp(inbox_ask_tools=True)`), the fork may also
  use the agent's own tools that declare no effect and never need approval.
- `GET /api/inbox?review_purpose=` returns each approval's review summary,
  checked like the review itself, and `cayu inbox list` shows it.
  `ScopedInboxAccess.list` and `client.js` `listInbox` take `review_purpose`.
- `cayu inbox show` and `GET /api/inbox/{id}` show what a recovery item's call ran
  (`command_summary`): program names and one effect class (`read_only`,
  `local_write`, `network`, `push` or `unknown`), never arguments.
  `runner.exec.started` records it, and `cayu session tools` adds a `summary` per
  runner command and `unfinished_runner_commands`.
- `cayu cloud inbox count`, `list --unread`, `list --fyi`, `mark-read`,
  `mark-unread` and `acknowledge`, on a Cayu Cloud that supports them. A
  decision records whether a person or an agent made it: Claude Code, Codex and
  Antigravity are recognized, and any other or nested agent names itself with
  `--acting-agent NAME[:SESSION]` or `CAYU_ACTING_AGENT`. `cayu inbox decisions`
  and its Cloud form print it and filter with `--actor-type` and
  `--acting-agent`. A decision without a clear actor, such as from a
  noninteractive script without an agent marker or from nested agents with
  several markers, has a null `actor_type` and matches neither actor type.
- An Agent's own email address: `cayu.connectors.email` (`EmailClient`,
  `email.tools(...)` with `email_take_mail`, `email_list_mail`,
  `email_read_mail` and, with `include_writes=True`, `email_send` and
  `email_propose_sender`), `email.approval_policy` and `email.review_fields`. A
  lost send is settled by repeating it under the same key, so a message never
  goes twice. `on_connection_event("email", events=[...])` routes `mail.new`,
  `mail.reply`, `mail.bounced` and `mail.complained` to tasks.
  `cayu.connectors.email.testing.FakeEmail` tests it. It needs a Cayu Cloud that
  serves agent email. See `docs/agent-email.md`.
- `ToolContext.session_store_identity()` and `ConnectionCallError.detail`.
- `require_connection(..., settings=...)` carries a JSON object for the slot's
  connector in the manifest and the registration; a slot without settings is
  unchanged. 0.32.0 can't parse a manifest with slot settings. `cayu check
  --json` reports `connection_slots`.
- `set_progress(..., note=...)` and `report_task_progress(app, note=...)` say what
  a running task is on, beside its counts. `cayu task show`,
  `GET /api/tasks/{task_id}/progress` and Cayu Cloud's activity show it, and a
  generated app's Task runs page shows a running run's progress.
- `cayu task steps TASK_ID` lists a task's saved steps and claims, marking a
  claim with no result, and `--step NAME` (with `--field PATH`) shows one step's
  result. `GET /api/task-steps?task_id=` and `GET /api/task-steps/result` read
  them with the app's secrets redacted, and the dashboard's task page has a
  Steps section.
- `TaskCreationDefaults(retry_key=..., retry_key_input=...)` makes the same
  input one task of a declared type at a time. Another `POST /api/tasks` or
  `cayu task create` operation, or `create_task_once`, returns the key's queued,
  running or completed task with `"created": false`. A retry of the operation
  that created the task, such as after a lost response, returns it with
  `"created": true`, as the first time. A task created by `POST /api/tasks` or
  `cayu task create`, or by `create_task_once` with its default of one attempt,
  gets one attempt for its key, so while it is queued or running a plain
  `create_task` for the key raises `TaskRetryBudgetExhausted`; its subclass
  `TaskRetryKeyHeld` only when attempts remain. Once the task
  completed, a plain `create_task` raises `TaskEventAlreadyCompleted`. The store
  decides it in the inserting transaction.
  Such a type can't be used in a graph or a series, and its tasks aren't offered
  for replay.
- `open_application_stores(..., task_progress=True)` builds the task progress
  store on the same database and pool, and a `CayuApp` on those stores uses it.
  It is off by default.
- Declared tasks, replays and graph tasks keep their operation id in metadata as
  `cayu_operation_id`, and `cayu task list --operation-id X` finds them, whoever
  created them. The CLI refuses a server that lacks the `task_operation_ids`
  contract surface.
- `cayu.testing.FakeSandboxBroker`: the in-memory sandbox broker Cayu's own tests
  use, with `broker.client()` and `await broker.runner()`. It isolates nothing.
  `cayu guide untrusted-code` shows it.
- A Cayu Cloud sandbox's work survives a replaced worker:
  `runner.exec(..., timeout_s=..., command_id=...)` names a command, so a new
  runner over the same sandbox waits for the first run instead of running it
  again (another command under a used id gets `command_id_conflict`), and a
  named command keeps running when its caller is cancelled.
  `list_sandboxes(session=, task=, labels=, since=)` filters, raising when the
  broker didn't apply a filter. `copy_out` downloads a finished copy again
  without making a new one, and `BrokeredSandboxRunner.copy_out` takes
  `copy_id`. `FakeSandboxBroker` supports all three.
- `cayu.sessions.deliver_outside_content(app, OutsideContent(...))` adds content
  that arrived later to a session once per key: queued while it runs or waits
  for a person, and resuming it when it has finished. `takes_outside_content`
  checks a session, and answers no for a collaboration participant's session,
  which only an administrator's own resume continues.
  `EnqueueSessionMessageRequest` takes `admit_idle` and `source_tool`. See `docs/runtime-contracts.md`.
- `cayu.evals.agent_run_eval_target(build_app, key=, agent_name=)` builds a
  workflow eval target that sends each case to one agent once in a fresh
  application, and `WorkflowEvalExecution` takes `release`. Projects from
  `cayu new` use it, so an improvement mission can score their evals with a host
  scorer.
- `ToolArgumentNumericAssertionSpec` (`tool_argument_numeric`) compares a tool
  argument as a decimal in portable evals, with an optional exact unit suffix
  and an inclusive absolute tolerance.
- `ClaudeAgentAdapter(setting_sources=("project",))` and
  `CodexAgentAdapter(project_docs=True, web_search=True)` let external agents
  read the project's `CLAUDE.md` or `AGENTS.md`, and Codex search the web. The
  defaults are unchanged.
- Fork controllers take `total_budget_period="month"` (or
  `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_PERIOD=month`) for a total that renews each
  UTC month. Deploy this Runtime on every worker before setting it.
- `cayu cloud eval run --target` runs a Release's own evaluation without a local
  corpus. `cayu cloud cases edit` corrects a proposed case's expected answer
  before it is confirmed. `cayu cloud cases allowance`, `set-portable-allowance`
  and `withdraw-portable-allowance` manage portable submission allowances.
- `HumanAttentionHandoff` hands pending knowledge proposals (ids and times, never
  their text) to a receiver that opts in with `"knowledge": true`, and
  `hand_off_changes()` sends them from a process that runs neither the repair
  loop nor an until-idle worker. See `docs/runtime-contracts.md`.
- `on_connection_event(..., check=, confirm=, default=)`: `check` is an async
  function of the delivery that runs before its task exists, and `confirm` one
  that runs on every send once the task is kept, so it has to be safe to repeat.
  Raising `cayu.server.cloud_webhooks.DeliveryRefused` answers 404 and Cloud drops
  the delivery; any other exception answers 503 and Cloud sends it again. A
  refusal or failure in `check` creates no task; after one in `confirm` the task
  is kept and runs, and a repeat finds it. With `default=True` a handler takes only those of its
  events that no other handler of the slot takes. `Tool.on_registered` lets a
  toolkit's tool act on the application when an agent is registered with it.
- An approval can send back `knowledge_seen`, the `knowledge_relied_on.digest`
  of the knowledge its approver was shown: `cayu inbox approve --knowledge-seen
  DIGEST` (`cayu inbox show` prints the digest), `POST /api/inbox/{item_id}/settle`,
  `POST /api/tool-approvals/resolve` and the route that approves and remembers a
  grant. When the call no longer rests on what was shown, the answer is 409
  `knowledge_changed`, nothing is approved and the call keeps waiting. Without
  the field nothing is compared. The dashboard's approval card sends it once its
  knowledge section was opened.
- `PullChecks.superseded`, `CheckWorkflowRun.workflow_id` and
  `CheckWorkflowRun.event` in the GitHub connector, and `workflow_id` on
  `cayu.connectors.github.testing.WorkflowRun`.

### Changed

- `PullChecks.state`, `failed` and `failed_names`, and the `github_pull` tool's
  `checks` and `failed_checks`, leave out a cancelled check that a later run of the
  same workflow, started by the same event, replaced.
- `cayu cloud deploy` and `cayu cloud service status` warn about each model the
  serving release declares that the Organization hasn't approved, with the
  command that chooses one.
- `cayu check --deploy` no longer warns that a worker run with `--until-idle`
  strands a follow-up task whose type the worker claims, and `cayu cloud init`
  then writes `--until-idle` for it.
- A tool call proposed by application code builds its context without the
  agent's context policy and is priced at zero, so adaptive compaction and a
  strict budget no longer refuse it before its approval reaches a person.
- A session closed or abandoned while it waits on a person reports that request
  as `cancelled` to the attention receiver; a decision already given stays
  `resolved`.
- `cayu cloud connections add` checks `--name` after the app is known, so a model
  kind gets its `gateway providers add` hint. `gateway providers list` shows no
  models in use for a provider that is off.
- `cayu cloud connections github-events enable` says to switch the GitHub App's
  webhook on first, since GitHub's API can't.
- Recovering an ordinary tool round attached to a task needs that task in the
  application's task store, and refuses before calling the reconciler when it is
  missing or doesn't match.
- `cayu check`'s hint for a tool that always asks a person says to add
  `[[mandatory_controls]]` for it, and that `scope = "whole_agent"` can stay.
- `cayu cloud gateway models fallback PROVIDER` and `pin --provider PROVIDER`
  take any provider id of lowercase letters, digits and hyphens, starting with a
  letter or digit, instead of only
  `openai` and `bedrock-role` (and `cayu` and `auto` for `pin`), so a provider
  Cayu Cloud adds, such as `anthropic`, needs no new CLI. Another id, and
  `fallback cayu` or `fallback auto`, is refused as invalid input before
  anything is sent. Cayu Cloud refuses a provider it doesn't serve with 400
  `unsupported_request`; when Cloud gives no reason of its own, the CLI keeps
  that code and adds which provider was refused and that nothing changed. `gateway models providers` labels
  `anthropic` as Anthropic.
- A coding run through an external agent no longer ends with an error after
  100,000 observations or 64 MiB of them, nor a Codex run after 100,000 transport
  lines or 64 MiB: its deadline and budget end it. One observation, and one Codex
  line, stays limited to 8 MiB. With `raw_events` on, a long run stores as much as
  its CLI wrote.

### Fixed

- A coding CLI that dies mid-run now says why: when Cayu Cloud hands its sandbox
  to another broker, `ExternalAgentError` and the task's error carry
  `codes={"interrupted": "broker_handover"}`
  (`RunnerInteractiveProcess.interrupted`), and when it exits without a result
  after reporting a used-up quota window, the error carries the quota codes and
  `retry_at`.
- A refused resume no longer shortens a sleeping session's stored deadline on
  the built-in stores, and a competing caller can't replace the admitted turn's
  deadline.
- A resume that hits an exhausted session token cap keeps its `turn.completed`
  and `session.interrupted` events when the stream is closed early.
- Retrying a failed approval close no longer restores the allowance of tool
  calls made under a newly adopted run limit.
- `close_session` succeeds when a sweep takes the session over while it finishes,
  and recovery reports `skipped_active` instead of raising.
- A fork controller whose execution deadline expired before the first event
  answers 422 `execution_deadline_expired`.

## v0.32.0

Upgrade: Run `cayu storage migrate` before deploying: storage moves from
revision 170 to 172. Both revisions only add a table and the compatibility floor
stays 161, so 0.31.0 keeps working on the migrated storage and a deploy can be
rolled back to 0.31.0 by redeploying it. Server contract stays 95 and app
manifest schema stays 20. Read Breaking changes if you use Cayu Cloud sandboxes
(`cayu.sandbox_broker`), have a project made with `--preset long-running`, or
have a `[mutable_surfaces]` table with no paths in it. If your CI runs
`cayu check --fail-on warning`, read about mandatory controls under Changed. If
scripts call `cayu cloud ai-connections`, `models list` or `connections bind`,
use the commands under Breaking changes.

### Breaking changes

- Files move between an Agent and its Cayu Cloud sandbox only as staged copies.
  The archive route and everything that chose between the two are removed,
  without a deprecation period:

  | Removed | Instead |
  | --- | --- |
  | `put_archive` on `SandboxBrokerClient` and `BrokeredSandboxRunner` | `client.copy_in(sandbox_id, source, path=...)` or `runner.copy_in(source, path=...)` |
  | `get_archive` on both | `client.copy_out(sandbox_id, sink, paths=[...], excludes=[...])` or `runner.copy_out(sink, paths=[...], excludes=[...])` |
  | `SandboxArchive`, `SandboxArchiveEncoding`, `SandboxRecord.archive_encodings` | nothing; a record that still carries the field is read |
  | `MAX_ARCHIVE_BYTES` in `cayu.sandbox_broker.client` | the sandbox record's `staged_copies.max_bytes` |
  | `MAX_TRANSFER_FILE_BYTES` in `cayu.sandbox_broker.runner` | leave `transfer_limits` out to follow the sandbox, or set `max_file_bytes` at least 64 KiB below `staged_copies.max_bytes` |
  | `staged_copies=`, `StagedCopiesMode`, `archive_compression=` and `ArchiveCompressionMode` on `BrokeredSandboxWorkspace`, `BrokeredSandboxCodingEnvironmentFactory` and `BrokeredCodingBackendOptions` | drop the argument |

  `BrokeredCodingBackendOptions` loses two fields, so positional arguments after
  `git_baseline` move. A sandbox that offers no staged copies is refused at
  setup, so the Cayu Cloud install has to offer them.
- The configuration fingerprint of `BrokeredSandboxCodingEnvironmentFactory`
  changed, so a session from 0.31.0 in such an environment doesn't match the new
  execution profile, whether it is paused or gets a new turn after finishing one.
  Finish paused work before upgrading. For later turns, start a new session or
  allow the change through an `ExecutionProfilePolicy`. Rolling back is the same.
- Copying changed files back from a Cayu Cloud sandbox reserves twice the
  archive's size in the `SyncBinding` staging capacity, since each batch is
  downloaded to a temporary file beside the archive it goes into. With the
  default 4 GiB capacity, a copy-back whose archive is over about 2 GiB is
  refused: pass a `SyncBindingStagingCapacity` with a larger
  `max_staged_bytes`.
- The `long-running` preset is removed. `cayu new NAME --preset long-running` now
  fails; use `cayu new NAME` and add the timers, spend cap and restart tests from
  `cayu guide long-running#add-timers-and-a-spend-cap-to-a-project`. A project
  made with the preset keeps running, but `cayu check` reports
  `SCAFFOLD_PRESET_UNKNOWN` until you set `preset = "agent"` under
  `[tool.cayu.scaffold]` in its `pyproject.toml`. Leave the other fields as they
  are.
- An objectives document that has no `[mutable_surfaces]` table, or one with
  neither a scope nor body paths, now requests editing of the whole
  implementation. List body paths to keep a new mission to them, or set
  `scope = "restricted"` with no paths to allow no file edits. Existing
  missions keep the scope they were sealed with, and a plain list of paths keeps
  its fingerprint.
- `cayu cloud ai-connections` is removed, since Cayu Cloud no longer serves its
  routes. Use `cayu cloud gateway providers add openai-subscription` to connect a
  ChatGPT subscription, and `gateway providers list`, `sign-in` and `remove` for
  the rest. Its `use`, `use-cayu`, `default`, `settings` and `usage` have no
  replacement on the command line.
- `cayu cloud connections add` refuses a model provider (`anthropic`, `openai`,
  `openai-subscription`, `bedrock-role`). Use
  `cayu cloud gateway providers add KIND`.
- An Agent's model is chosen under `cayu cloud gateway models`. The old forms exit
  2 and name the new one:

  | Removed | Instead |
  | --- | --- |
  | `cayu cloud models list` | `cayu cloud gateway models list` |
  | `cayu cloud connections bind SLOT --model MODEL` | `cayu cloud gateway models use MODEL --slot SLOT` |
  | `cayu cloud connections unbind SLOT --model` | `cayu cloud gateway models reset --slot SLOT` |

  All of them still take `--application`. With `--json`, `operation` is now
  `gateway.models.list`, `gateway.models.use` or `gateway.models.reset`, and a
  reset answers `reset: true` instead of `unbound: true`.

### Added

- `copy_in` takes `bytes` or a binary stream, plain or gzip-compressed, and
  measures `size` and `sha256` itself when the stream can seek. `copy_out` needs
  no `max_bytes`; the sandbox's own limit then applies.
- A person can settle a call with an unknown outcome from the inbox. A
  recovery item that lists `recover` takes that decision on
  `POST /api/inbox/{id}/settle`: an external call is checked by its tool's
  reconciler, by lookup or against evidence the person names, and a call with no
  effect record takes the outcome the person gives. The person and the reason are
  recorded. The new refusals are `evidence_rejected` and
  `outcome_still_unknown`. Calls that crashed in the round after an approval or
  an answer are now listed as recovery items.
- `cayu inbox recover` makes that decision from a terminal, for a local project or
  with `--application` for a Cayu Cloud Agent, and `cayu inbox show` prints what an
  item takes and the command to run. `cayu cloud inbox recover` sends it through
  Cayu Cloud's inbox API.
- `operator_attested_reconciler` lets a tool with no system to ask be settled on
  a person's evidence. It applies to calls made after it is registered.
- `ToolEffectReconciliationRequest` takes `resolved_by` and `reason`, and
  `UserInputRecoveryRequest` takes `accepted_answer`.
- `scope = "restricted"` under `[mutable_surfaces]` with an empty or omitted
  `body_paths` means no file may be edited. 0.31.0 refuses that form, so write it
  only once the application and everything that reads its declaration run 0.32.0.
- `cayu cloud deploy`, `service status` and `service restart` warn while a worker
  run that exits when idle is still on an earlier release, with that release, the
  run's start time and how to stop it. A Cayu Cloud that doesn't report the run's
  release prints nothing new.
- `cayu task fenced` says for each task whether the platform's exit record, a
  worker or a person settles it, from when, and whether it restarts or is
  cancelled (`settles_by`, `settles_at`, `settles_as`). A worker that declares it
  is the only one records that when it starts. `settleable` there now means that
  the task settles without a person, not only on the exit record.
- `[worker]` in the deployment manifest takes `until_idle` and
  `woken_only_by_cloud`, which let a Cayu Cloud deploy hand a worker's run over.
  `cayu check --deploy` warns with `WORKER_HAND_OVER_LOSES_TASKS` when a declared
  task type isn't restartable.
- Task list items carry `restarts_after_stop`.
- `cayu cloud compound start --require-confirmed-cases` asks for confirmed cases
  beside the release's own tests, on a Cayu Cloud that supports it.
- `cayu cloud gateway providers` lists Cayu and the Organization's own model
  accounts, adds, replaces, signs in again or removes an account, and turns a
  provider on or off.
- `cayu cloud gateway models use` and `reset` need no `--slot` when the Agent's
  running release declares one model.
- A settled recovery in the inbox carries the receipt it settled on, in
  `settlement.evidence`: its id, schema, outcome, digest and who vouched for it.
  `cayu inbox show` prints it. It is `null` for every other settlement.
- `cayu check --deploy` warns with `WORKER_UNTIL_IDLE_FLAG_MISSING` when
  `[worker]` declares `until_idle` but its `cayu worker` command has no
  `--until-idle`, so the worker wouldn't exit when idle.
- `ParameterConstrainedToolPolicy` takes `expires_in_seconds`, after which a
  pending approval it asked for is denied.
- `BoundedTarStreamReader.spools_tar_stream` says that a reader keeps a second
  copy on disk while it writes, so `SyncBinding` reserves room for it.

### Changed

- `cayu worker` cancels a restartable task's handler as soon as it gets SIGTERM
  or SIGINT, and puts the task back in the queue once the handler has cleaned up.
  It used to wait its whole shutdown grace first. A stop that outlasts the grace
  is recorded, and the restart it leads to doesn't count toward `max_restarts`.
  Other handlers keep the whole grace.
- A task whose worker's pod Cayu Cloud deleted after asking it to stop is settled
  on that evidence instead of waiting for a person.
- `cayu check --deploy` checks how a worker wakes for `python -m cayu worker` and
  for a path to `cayu` too, as Cayu Cloud reads them.
- `cayu check` compares `[[mandatory_controls]]` with the tool policies and warns
  about a declared tool that can run without a person, one no agent registers,
  and, with `scope = "whole_agent"`, a tool that always asks a person but has no
  control. A project whose CI fails on warnings can start failing: make the tool
  pause for approval, correct its name, or change the declaration.
- In new projects, `remember_knowledge` runs without an approval. The note stays
  pending, out of recall and search, until a person keeps it. With
  `--without approvals`, notes used to be denied and now go to that review too.
  Existing projects keep their generated policy, and `cayu check` accepts both.
- An approved call reads the knowledge it rests on again right before it runs. A
  flag raised, or an entry replaced or retired, since the approval ends the call
  unrun with `knowledge_changed_since_approval`, and the run goes on. An
  incomplete read alone doesn't stop the call, but a change found in what could
  be read still does. Either way the terminal event says what was missing in
  `knowledge_check_incomplete`.
- A tree copied into a Cayu Cloud sandbox goes as one gzip archive, of any size
  the install allows. An unchanged tree makes the same bytes each time, so Cloud
  can reuse an archive it kept.
- A staged copy that fails with `copy_transient`, for example because its
  sandbox changed broker, is started again until the copy's deadline, and one
  that finds no free slot waits for it.
- A resume checks that every failover target of its model route is available
  before it starts, so a backup that isn't configured is refused at once instead
  of failing the session later.
- Manual recovery and tool-effect reconciliation of an approval attached to a task
  need that task in the application's task store, and refuse before claiming the
  approval when it is missing or doesn't match. Recovery of a closed approval
  checks the same before it claims the session.
- When `cayu cloud gateway limits set` or `models set --default` creates an Agent's
  Gateway policy, the policy follows the Organization's allowed models instead of
  copying today's list. If an older Cayu Cloud refuses it, set the Agent's models
  with `models set --model` first.
- Requests to the sandbox broker carry Cayu's version in `User-Agent`.

### Fixed

- A sandbox runner is closed when a copy in was started and never answered, since
  the sandbox may still be extracting it. A connection that was never made no
  longer counts as such a start.
- Cancelling a copy in waits for the thread that reads its source.
- A session stopped by an operator while an approval was being carried out no
  longer runs the approved tool.
- Polling for an external wait no longer claims a sleeping session, which kept
  its wake from closing.
- Recovery without the original environment settles the budget of a model answer
  that was already published, and works for a question whose run adopted a new
  profile.
- Input admitted to a session is kept in its transcript when the environment's
  first setup is cancelled.
- Closing a run's event stream early no longer loses the structured output
  verdict, or the interruption event after an elapsed-time limit.
- Inbox counts match the list for sessions whose call crashed after an approval
  or an answer.

### Upgrade

1. Check that the Cayu Cloud install offers staged copies: a sandbox's record
   has `staged_copies`.
2. Finish or restart sessions paused in a Cayu Cloud coding sandbox. Recover or
   dismiss sessions whose `ask_user` answer was given through an authenticated
   route but not finished: sending that answer again conflicts after the upgrade.
3. Let these finish on 0.31.0, as in earlier upgrades: parents that wait in the
   foreground for a subagent, and turns queued through `TaskStoreDispatcher`.
   With an `ExecutionProfilePolicy`, also sessions that are asleep or waiting
   for an answer.
4. Back up the database and run `cayu storage migrate` with 0.32.0. Workers on
   0.31.0 keep running on the migrated storage.
5. Deploy 0.32.0.
6. To roll back, let the same work finish on 0.32.0 first, with the sessions it
   paused in a Cayu Cloud coding sandbox, then redeploy 0.31.0. No migration is
   needed to go back. 0.31.0 counts every restart after a stopped worker toward
   `max_restarts`.

## v0.31.0

Upgrade: Run `cayu storage migrate` before deploying: storage moves to
revision 170, an additive revision that keeps compatibility floor 161, so a
deploy can be rolled back to 0.30.0 by redeploying it. Server contract moves
to 95 and app manifest schema to 20; no CLI JSON `schema_version` changed.
Sessions asleep in `sleep_until` or waiting for an `ask_user` answer now carry
on across an upgrade of Cayu alone, unless the application sets an
`ExecutionProfilePolicy`: then let them finish on 0.30.0 first. Read Breaking changes if you use the Cayu
Gateway (prompts are now cached by default), budgets or managed ceilings with it, Bedrock without a `cache_policy`,
`prompt_cache_key`, hosted tools, knowledge flags, `series_for`, the Slack or
GitHub write helpers, or a custom task worker setup that relies on a handler
finishing after its lease is lost.

### Breaking changes

- Storage revision 170 must be applied with `cayu storage migrate` before
  0.31.0 opens a session store. It replaces the usage triggers and adds an
  index on hosted calls by tool; on PostgreSQL it locks the event tables while
  it runs, so writers wait. 0.30.0 keeps working on the migrated schema, except
  that a usage series whose buckets split an hour holding a hosted call billed
  at a count other than one is refused there.
- App manifest and generator schema 20 (was 19) keeps a hosted tool's settings
  under `settings`, and server contract 95 (was 94) follows, because eval
  results return the manifest. Upgrade servers, generated HTTP clients and
  custom dashboards together. Every manifest's fingerprint changes. Schema 18
  and 19 manifests without a hosted tool still load; a stored one with a hosted
  tool, in an eval result or a baseline for example, is refused and has to be
  recorded again. 0.30.0 can't read a schema 20 manifest, so after a rollback
  it can't load eval results, baselines or comparisons recorded on 0.31.0.
- Hosted tools are typed by the provider that runs them: `HostedTool` is the
  shared type and each provider's tool a subclass.
  `cayu.providers.hosted.copy_openai_web_search` is replaced by
  `copy_hosted_tool`, and a custom adapter that overrides
  `preflight_hosted_tools` gets `tuple[HostedTool, ...]` and must check the
  types it accepts.
- Budget limits from an application's `BudgetPolicy` that have no price book of
  their own now price Cayu Gateway models from the Gateway's catalog, reserving
  ones included, where they used to refuse every Gateway step. With
  `allow_unpriced=True` such a limit used to count Gateway steps as zero; it now
  reads the catalog and counts their price, and while the Gateway is down the
  step waits through the lookup's retries (bounded by `max_elapsed_seconds`)
  and is then admitted unpriced, as before.
- A Gateway request with `service_tier` `flex`, `priority` or `fast` is priced
  only by a price in that tier's `service_tier` pricing context. With a book
  that has none for the model, a reserving budget refuses it as unpriced, where
  it used to count it at the default rate. Price the tier, or drop the option.
  `PriceBook.with_fallback` now adds a fallback's contextual price for a model
  the book prices only in other contexts. A Gateway price book's identity
  changes only for catalogs with tier or one-hour cache rows.
- Hosted web searches on Anthropic and Gemini models are now priced from the
  search price their providers publish, so steps that recorded such searches
  move from unpriced to priced, past ones on open schedules included.
- `BedrockProvider()` without a `cache_policy` caches Claude 5 models (and the
  other families the bundled catalog marks as cacheable) by default. Their
  requests carry cache points, so the first write of a cached prefix costs
  Bedrock's cache-write rate. The cache policy is part of an execution profile:
  a session of such an agent started before the upgrade is refused each time it
  continues (`provider_request_policy`), unless the application's
  `ExecutionProfilePolicy` adopts the change. Pass
  `BedrockProvider(cache_policy=CachePolicy(breakpoints=()))` to keep caching
  off.
- `GatewayProvider` sends a `prompt_cache_key` by default, a digest of the
  model, tool definitions and leading system prompt, so Claude routes cache a
  session's prefix. A cache write costs more than plain input (1.25x for
  Claude's five-minute cache) and pays off from the prefix's first reuse.
  `GatewayProvider(prompt_cache_key=False)` keeps caching off; it then sends
  `"cayu": {"prompt_cache": false}`, which a Gateway too old to know the field
  refuses. A caller that set its own `cache_affinity_key` for the Gateway sets
  `options["cayu_gateway"]["prompt_cache_key"]` instead. A model step in flight
  across the upgrade and retried after it is sent as a new request, since the
  request body and the idempotency key derived from it changed. Execution
  profiles don't change.
- Execution profiles leave prompt cache keys out. The provider adapter identity
  changes once for `GatewayProvider(prompt_cache_key=True)`,
  `ChatCompletionsProvider(prompt_cache_key=True)` on an endpoint other than
  OpenAI's, and `ChatCompletionsProvider(prompt_cache_key=False)` on OpenAI's
  API: sessions started with one of those before the upgrade are refused each
  time they continue (`provider_adapter`) unless the application's
  `ExecutionProfilePolicy` adopts the change. Providers on their default keep their
  identity.
- A task worker whose lease is lost now cancels its handler at once instead of
  waiting for it to finish. Run with `interrupt_on_cancel=False` to keep only
  the signal. A store error during renewal is retried until the lease's own
  deadline; when the lease runs out after such errors, the worker raises
  `TaskClaimLost` chained to the error, where it used to raise the store error.
- With `series_for` on a series the task store also keeps, the handler no longer
  publishes the next occurrence before running the current one. A lost
  occurrence then holds the series until abandoned-task recovery ends it, as for
  a stored series without `series_for`.
- Knowledge flags name the store they are about. Code that looked a flag up by
  `knowledge_flag_key(ref, reason)` alone misses them: read through
  `current_knowledge_flags` or `list_knowledge_flags`, or pass `store_id`.
  Those two functions no longer take `store_id`; one store's flags are
  `StoreFlags`. `CannotTellSettlement.__call__(ref, store)` takes the store (or
  reader) the entry changed in. 0.30.0 doesn't read a flag that names its store:
  after a rollback, flags raised on 0.31.0 are plain notices there, which checks
  and maintenance passes don't see, and a question a person hasn't answered yet
  reads as answered. Settle open flags and questions before rolling back.
- A knowledge maintenance pass resolves only flags it read before its checks
  ran, and only while each is still that flag. An application's own
  `NoticeWriter`, or a `NoticeStore` that overrides `resolve_notice`, must accept
  `seen`. `KnowledgeFlagMaintenanceResult.raised` no longer lists flags that were
  only kept, and a flag raised or changed while a pass runs settles on the next
  pass.
- `knowledge_check_producer` and the unused-knowledge producer read every active
  entry by default, a list page at a time, instead of the first 1,000. Pass
  `max_entries=1000` for the old bound. The unused-knowledge producer raises
  `ValueError` for a `max_entries` that isn't a positive int.
- `cayu.connectors.slack.tools(include_writes=True)` returns one more write tool,
  `slack_delete_message`, which `slack.approval_policy()` holds for approval
  like posts and edits. An agent that takes the whole list offers it to its
  model, and its sessions from before the upgrade are refused when they
  continue, as for any change of tool set. To keep the earlier set, pick the
  tools by name. `slack.approval_policy()` itself also changes, with or without
  the new tool, so sessions of an agent that uses it need the application's
  `ExecutionProfilePolicy` to adopt that (`execution_policies`). No new Slack
  scope is needed.
- `open_pull_request_once(executable=...)` is removed: pass
  `modes={path: "100755"}`. `WrittenOnce` has a new `draft` field, so code that
  compares whole values for a pull request sees `draft=False` or `True`.
- `SessionCostSummary` built with an explicit `missing_pricing_by_provider` that
  disagrees with its line items is refused.
- The private `ToolContext._runtime_now()` is gone; use `ctx.now()`, which never
  returns `None`.
- 0.30.0 can't read records that only 0.31.0's new options write: a structured
  output spec that names a `check` and the tool results it marks, a budget
  limit or charge whose reservation holds searches, and a `[mutable_surfaces]`
  declaration with `scope`. It counts an Anthropic web search call as one
  search when it reads events. Leave these until you no longer need to roll
  back.
- A session paused on 0.31.0 in `sleep_until` or waiting for an `ask_user`
  answer is refused by 0.30.0 when it continues after a rollback
  (`ExecutionProfileMismatchError`, `runtime`). Pending approvals, finished
  sessions and task series continue both ways.

### Deprecations

- `cayu.managed_settings.model_setting()`, deprecated in 0.19.0, and fencing
  a claimed task mutation with only `lease_expires_at`, deprecated in 0.18.0,
  remain deprecated and are due for removal in a future minor release. Use
  `CayuApp.require_model()` with `register_agent(..., model_slot=...)`, and
  pass the claim's `claim_generation`.

### Added

- `runner_agent_launch` takes a sandboxed Claude Code or Codex CLI's own login
  by reference (`guest_secret_env`, `guest_secret_files`, `secret_resolver`),
  from a vault or a host file. Only that launch's processes get it, in a guest
  `HOME` of their own that is removed when the launch closes, and every value is
  redacted from what is recorded. Setting `HOME` together with a login is
  refused.
- `cayu.vaults.redact_tar_stream` copies a workspace archive with each known
  secret replaced in text files, and refuses one that holds a secret where it
  can't be cut out safely, has an unexpected member or is damaged. It can't
  recognize a secret that is compressed, encrypted or base64-encoded.
- `ExternalAgentError.retry_at` says when a coding CLI's used-up quota window
  resets, from the `quota_window` and `quota_resets_at` codes that the error,
  `session.failed` and the task's error now carry.
- An approval's single-item view (`GET /api/inbox/{id}`, `cayu inbox show` and
  the dashboard's approval card) shows how the knowledge the waiting call rests
  on stands now: current, replaced, retired or flagged, and when the record may
  be incomplete. A caller sees only knowledge they may see; the rest reads as
  withheld. `cayu.knowledge.reliance.knowledge_relied_on` reads it from Python.
- `cayu cloud gateway models providers`, `fallback` and `pin` show and change
  which providers serve a Gateway model, and budgets read a catalog whose models
  have several providers. Upgrade every reader to 0.31.0 before a Gateway
  groups its catalog.
- `AnthropicWebSearch` runs Anthropic's own web search as a hosted tool, like
  OpenAI's. Its calls, sources and citations are recorded, only the searches
  Anthropic bills are counted, and the results go back unchanged on later
  requests. An adapter can state a hosted call's billed count and tool name, and
  usage, cost and tool totals follow them.
- `BudgetReservation(max_web_search_calls=...)` holds a number of hosted web
  searches at the book's search price, for example for a call charged through
  `BudgetCharges`. An agent with a hosted tool still can't run under a strict
  budget: its limits need `allow_unpriced=True`.
- `BudgetCharges(app)` admits, settles and records a call an application makes
  through a provider's own SDK under the same budget checks and reservations as
  a model step.
- Managed spending ceilings and an app's own budget limits price Cayu Gateway
  models from the Gateway's catalog, and only ask the Gateway when its own steps
  lack a price. A knowledge recheck's cap takes `cap_pricing` for the same.
  `GatewayProvider.usage_price_book()` adds the model ids a Gateway retired, at
  the price their past calls settle at, for cost reports.
- `current_time` gives a model the time in UTC and in the Agent's timezone, a
  live managed setting; new projects register it with `current_time_tool(app)`.
  `ToolContext.now()` gives tools the application clock.
- `run_sandbox_script(runner, SandboxScript(...), parameters=...)` runs a
  reviewed script with its modules in a fresh directory and returns its output
  files, exit code and egress requests. `runner.egress_events_settled()` waits
  until the events of a command's completed egress requests are stored.
- `cayu.approvals.DenialMemory` keeps a person's denial of a proposed tool call
  as a knowledge entry and says whether a new proposal repeats one that still
  stands.
- `cayu.knowledge.edits.propose_knowledge_edit` lets application code propose an
  edit of kept knowledge with its own reason and metadata, reviewed like a
  check's correction.
- Knowledge lookups name the store they read, from
  `KnowledgeStore.read_store_identity()`, and a tool that reads the store without
  recording what it showed leaves a lookup marked `unreported`. A call that
  starts waiting for approval keeps a record of every revision its session, and
  the sessions it was forked or started from, had been shown.
- Structured output specs can name an application `check`, whose refusal goes
  through the same repair turn and retry count as a schema failure.
- `cayu task series skip SERIES_ID` cancels one queued occurrence of a stored
  series, and the generated web app's Task runs page lists an Agent's task
  series and can pause and resume them.
- `cayu cloud reach calls` lists the calls Agents made to each other under reach
  grants.
- Connection slots declare the events their `on_connection_event` handlers take,
  so Cayu Cloud sends a GitHub App's events only to the Agents that handle
  them, and `cayu cloud connections github-events enable` has Cloud set the
  App's webhook.
- `cayu cloud sandboxes list --timing`, `--window-start` and `--window-end`
  report sandbox timing from broker events, and brokered sandboxes report when
  a caller returns, reuses or retires a sandbox to brokers that support it.
- `cayu cloud compound changes approve --approve-controls FINGERPRINT` approves
  reviewed changes to mandatory controls with a proposal, and the review shows
  them apart from the plan.
- `[mutable_surfaces]` takes `scope = "whole_agent"` or `"restricted"` with
  `protected_paths`. `cayu objectives validate --json` shows the resulting
  `editing_scope`, and explicit scopes protect the sources a scorer imports.
- Slack: `slack_delete_message` and `SlackClient.delete_message`; the write-once
  post helpers take a channel name (`resolve_channel`), a `deadline=`, the
  client's own clock and sleep, and `adopt_ts=` to take over a message posted
  before them.
- `open_pull_request_once` opens drafts, can reuse a branch an earlier attempt
  left, and takes file modes. `FakeGitHub` links sub-issues across one owner's
  repositories.
- `@cayu-tech/dashboard-parts` has a `Markdown` part for showing model text.
- `cayu cloud connections add` adds a connector that takes neither a credential
  nor a sign-in without waiting for one.

### Changed

- The newer-release notice reaches every session. Each coding-agent session
  (Claude Code, Codex, Antigravity), terminal or working directory is told once
  a day and again when a later release comes out; before, one session's notice
  silenced it for everyone on the machine. The PyPI answer is reused for the 15
  minutes PyPI declares, not a day. When a lookup fails, the notice goes by the
  last release it saw, where before one failed lookup hid it for a day.
- New Gateway projects default to `openai/gpt-6-luna`.
- `cayu cloud env set NAME --secret` accepts a value of up to 131,072
  characters, the longest environment string Linux starts a process with; it
  refused anything over 64 KiB. Cayu Cloud makes the exact check, and a Cloud
  with the lower limit refuses a larger value and stores nothing.
- Generated projects keep local artifacts in the directory the host names for
  persistent data. Existing projects aren't rewritten; make the same edit to
  get it.
- A change of the prices Cayu bundles no longer changes a budget policy
  limit's identity, so sessions and reservations carry over. Bundled model and
  price data are refreshed.
- The connection client trusts Cayu Cloud's `sent` on a refused tool run, and
  counts refusals Cloud answers before sending anything as unsent.
- `cayu cloud cases write` reports a finished job's own outcome instead of
  inferring it from the Agent's case counts, and exits 4 for a result it can't
  read.
- An idle task worker's sweep for expired task events uses the status index on
  PostgreSQL.
- A replayed eval case can put the whole input budget in one user message.

### Fixed

- Sessions asleep in `sleep_until` or waiting for an `ask_user` answer adopt a
  change of Cayu alone when they continue, as pending approvals already did,
  when the application sets no `ExecutionProfilePolicy`.
- A paused model step keeps its final-tool completion across approval profile
  adoption.
- Task dispatch keeps a finished result when its terminal write loses the
  lease or a renewal answers after it, and recovers a lost execution start
  after a scheduled cancellation.
- A worker doesn't run a continuation callback once its task's cancellation is
  requested, retries a failed claim reclaim before reporting idle, and checks
  the app's lifecycle before joining the shared dispatch poller.
- Recovery fails the task attached to a closed approval's turn, binds a
  provider-unavailable interruption to the resumed run, and replays consumed
  wake receipts for timer answers.
- A cancelled resume publishes deferred input first, and a model-step limit stop
  finishes publishing when the stream closes.
- `GatewayProvider` sends a model slot and native structured output without
  copying the request, so calls with peer content no longer fail.
- The budget check after a model step is bounded by the run's elapsed limit.
- Editing scopes reserve evaluator imports for every Python loader suffix and
  refuse wildcard imports, and their check walks directories the same way on
  every supported Python.

### Upgrade

1. Let these finish on 0.30.0, as in earlier upgrades: parents that wait in the
   foreground for a subagent, and turns queued through `TaskStoreDispatcher`.
   With an `ExecutionProfilePolicy`, also sessions that are asleep or waiting
   for an answer.
2. Back up the database and run `cayu storage migrate` with 0.31.0. Workers on
   0.30.0 keep running on the migrated schema; on PostgreSQL, writers wait
   while it runs.
3. Deploy 0.31.0.
4. To roll back, let these finish on 0.31.0 first: turns queued through
   `TaskStoreDispatcher`, parents that wait in the foreground for a subagent,
   and sessions that are asleep or waiting for an answer. Settle open knowledge
   flags and questions, then redeploy 0.30.0. No migration is needed to go back. Eval results recorded on
   0.31.0 can't be loaded there.
   Sessions started on 0.31.0 with a changed tool set (the whole Slack
   `tools(include_writes=True)` list), or with one of the changed Bedrock,
   prompt cache key or Slack approval settings above, are refused by 0.30.0 as
   well.

## v0.30.0

Upgrade: No storage migration is needed when moving from 0.29.0: storage
stays at revision 169 with compatibility floor 161, so a deploy can be rolled
back to 0.29.0 by redeploying it. Server contract stays 94 and app manifest
schema stays 19; no CLI JSON `schema_version` changed. Before upgrading, let
sessions asleep in `sleep_until` wake and answer pending `ask_user` questions:
both continue only on the Cayu version they paused on. Read Breaking changes
if you script `cayu cloud gateway keys create`, `cayu cloud compass findings
accept` or `cayu objectives validate --output`, test with `FakeGitHub`, use
the Claude Code or Codex extras, serve routes under `/.cayu`, or save
structured session replays as eval cases.

### Breaking changes

- A session paused in `sleep_until`, or waiting for an `ask_user` answer, when
  Cayu's version changes is refused with `ExecutionProfileMismatchError`
  (`runtime`) when it continues. This is how earlier upgrades behave too, and
  it applies again when rolling back. Nothing is lost: a refused wake is
  retried with backoff for 24 hours, and the version that paused the session
  can still continue it. Otherwise interrupt the session and resume it with a
  new message, which drops the paused call's result. Pending tool approvals,
  finished sessions and ordinary queued tasks, task series included, continue on
  0.30.0 when nothing but Cayu changed. A parent that waits in the foreground for
  a subagent doesn't, also when the subagent itself waits for an approval.
- A session turn queued through `TaskStoreDispatcher` fails for good when a worker
  of another Cayu version picks it up, as in earlier releases. Let that queue
  drain before you upgrade or roll back.
- `cayu.connectors.github.tools()` returns two more read tools,
  `github_read_file` and `github_list_issues`, so an agent that takes the whole
  list offers them to its model. To keep the earlier set, pick the tools by name.
  Sessions that use these tools, pending approvals included, are refused after
  any restart, as before, unless the application gives each tool's spec an
  `execution_profile_identity`. With one, they continue on 0.30.0 only if the
  tool set stayed the same. No new GitHub permission is needed.
- `cayu cloud gateway keys create --personal` requires `--lifetime-cap USD`,
  and `--cap` is refused for personal keys. Periodic caps remain for service
  keys.
- `cayu cloud compass findings accept` no longer takes `--anatomy`; drop it.
  Accepting keeps the step the finding observed, and the Agent's declared
  objectives decide which files a mission may edit.
- `cayu cloud` commands that Cayu Cloud answers with 401 for a saved login now
  report `login_required` as the error category. A refused Organization API
  key keeps its category.
- `cayu cloud cases write` no longer sends a kept request again by itself after a
  lost answer, since that could have bought a second job. It looks the request up
  without buying, or asks you to decide.
  - It exits 3 when your request wasn't started: an unfinished job holds it, or
    the run only settled an earlier one. The previous version queued behind the
    unfinished job and exited 0, or 2 with `--wait`.
  - `--after-job JOB_ID` alone uses that job's exact window and agent. With a
    relative or different window, another agent or someone else's job it exits 2
    before buying, where the previous version started a new job.
  - The same fixed-window command run with the previous version and again with this
    one within a week can buy twice. Check `cayu cloud cases writes list` first.
  - A state file that can't be read stops the command.
- The tables of `cayu cloud connections bound` and `requests` head their last
  resource column `RESOURCES` instead of `REPOSITORIES` and prefix values with
  their kind. `--json` is unchanged.
- `cayu objectives validate --output FILE` writes no file when a declaration
  can't be read in full, an input reference is invalid, the destination is
  hard-linked, or the report would replace an input or shadow an import. It
  exits 2 as before, and an older file at that path stays. When the destination is
  the problem it prints only the refusal: choose another path, or run it without
  `--output` to see the report.
- `cayu check` and the commands that read project source report
  `SCAFFOLD_MODULE_SOURCE_INVALID` as an error for a file nested too deeply to
  analyze, instead of skipping it. Split the expression it names.
- `cayu.connectors.github.testing.FakeGitHub` follows GitHub more closely:
  `set_file` raises `ValueError` for a branch, tag or commit that doesn't
  exist, so add it first; a pull request is compared and merged against its
  base branch's head, and a different `base_sha` is refused, as is a fork's
  pull request without `files`. `Repository.contents` holds blob shas instead
  of bytes.
- The `cayu[codex]` extra pins `openai-codex==0.179.0` (was 0.163.0) and
  `cayu[claude-agent-sdk]` needs `claude-agent-sdk>=0.2.199`. A project that
  pins either package moves its own pin.
- A project that copies in the new `integrations/http/generated/` files drops
  `agent_name=` from its `build_generated_router(...)` call and from any direct
  `inbox_counts(...)` or inbox router call. A page that wants one agent's items
  passes `agent_name` in the query. A project that keeps its own generated files
  isn't affected.
- A custom `TaskStore` that sets `supports_task_series` has to accept
  `requeue=` in `save_task_series` and `withdraw_queued=` in
  `delete_task_series`, and implement `reconcile_task_series`, before an
  application can use them with it. A custom `ExternalAgentAdapter` may see
  `model=None`.
- A proposal ended with `close_session` before its call started reads `closed`,
  not `unsettled`, and its `reason` is the one given at the close. Code that
  matches every status needs the new one.
- A task attempt that a handler's own `HandlerTimeLimit` ends is now retried under
  the task's `TaskRetryPolicy`, as for the worker's limit. It used to end the
  retry series. Catch `ExecutionDeadlineExceeded` and return a
  `TaskRetryAttemptReport` to decide otherwise.
- With `RememberKnowledgePolicy(require_basis=True)`, the `remember_knowledge`
  tool's schema says that a basis is required. An agent that gave that tool a
  stable identity has its sessions from before the upgrade refused when they
  continue.
- `168.63.129.16`, Azure's platform address, counts as not public everywhere,
  including `web_fetch` and the egress broker.
- Paths under `/.cayu` belong to Cayu: a project router or an external-wait
  `delivery_path` there is refused.
- An eval judge is reported as `same_model` when the judged session, or any
  model call in it, used the judge's own provider and model, also when a model
  slot or failover chose it at run time. A judgment that requires an
  independent model is then withheld.
- 0.29.0 can't open two kinds of eval record that 0.30.0 can save: a case made
  from a structured session replay (`structured_output_revision` on its
  input), and a suite with a `structured_output_field` assertion. Nor can it
  load a saved trial result whose structured answer isn't a JSON object. They
  are written only when you use those features; leave them until you no longer
  need to roll back. Other records in the same store stay readable.

### Deprecations

- `cayu.managed_settings.model_setting()`, deprecated in 0.19.0, and fencing
  a claimed task mutation with only `lease_expires_at`, deprecated in 0.18.0,
  remain deprecated and are due for removal in a future minor release. Use
  `CayuApp.require_model()` with `register_agent(..., model_slot=...)`, and
  pass the claim's `claim_generation`.

### Added

- `app.on_connection_event(slot, events=..., task=...)` and
  `app.on_webhook_endpoint(name, task=...)` turn Cayu Cloud's verified webhook
  deliveries, such as a Slack mention, into tasks. `cayu serve` and
  `create_agent_service` serve `POST /.cayu/webhooks/...`, check Cloud's signed
  token and the body's hash, and make one task per delivery however often it
  is resent.
- `open_application_stores()` also opens a task step store on the same
  database and pool (`task_steps=False` leaves it out), and
  `app.task_step_store` exposes it, so a handler saves its finished steps with
  `task_steps(app.task_step_store, task)`.
- `SessionApprovalCheckpointPending`, `SessionInputCheckpointPending` and
  `SessionWakeCheckpointPending` in `cayu.sessions` say what blocks a resume.
  They are `RuntimeError` subclasses with the earlier messages.
- `cayu.connectors.github.open_pull_request_once` opens a pull request of one
  commit once, looked up by its head branch. It never moves a branch or
  resends a write whose answer was lost. `FakeGitHub` answers blob, tree,
  commit and ref writes, opening pull requests, repository labels and
  sub-issues, and `file_issue_once` answers the issue's `id`.
- GitHub tools: `github_read_file` reads a file at a ref with its blob sha, in
  parts when it is long, and `github_list_issues` lists a repository's issues.
  For application code, `ensure_label` makes a label exist and
  `link_sub_issue` puts an issue under its parent; both are safe to run again.
- `cayu.connectors.slack` posts a message once from application code:
  `post_once` looks for an earlier post by the caller's key before it sends,
  `post_thread_once` does so for a message and its thread, and both can bring
  what is there up to date. A lost answer is looked for and never sent again;
  `SlackPostUnknown` says when Slack can't settle it. `find_post` is the lookup.
- `TaskTypeSpec(creation=TaskCreationDefaults(...))` gives the runs of a declared
  task type their title, concurrency key and restart settings, whether they are
  started from the CLI, the API or a replay. The tasks of a graph get the title and
  key but can't be restarted. The key can include the value of an input field.
  `task_create_for(spec, input)` builds the same request for application code and
  series templates.
- `ToolCallProposalOutcome` says who approved or denied a proposed call and when
  (`decided_by` and `decided_at`), who closed it, whether the session is
  `abandoned`, and in `approval_refusal` why the running build would refuse an
  approval that is still waiting, for example after a deploy changed the tool.
- `cayu check` warns with `KNOWLEDGE_CHECK_NO_TRIGGER` about a knowledge check
  that nothing in the project starts. `--fail-on warning` fails on it.
- `cayu.egress.PublicHttpTransport` is an HTTPX transport for an application's own
  requests that connects only to public addresses. It checks and pins the address
  as it opens each connection, redirects included.
- `FakeSlack` answers `auth.test` and `chat.update`.
- `reconcile_task_series(store, wanted, prefix=...)` keeps stored task series in
  step with an application's configuration, also when several processes start at
  once: it creates, changes and retires them, and moves the occurrence already
  queued to the new time. `save_task_series(..., requeue=True)` does so for one
  series. Read an occurrence's series and time with `task_occurrence(task)`, not
  from its id, which can now end in a number.
- The Claude Code and Codex adapters take `raw_events=True`, which records the
  CLI's own events on the session, and `model=None`, which runs the model the
  CLI picks and records which one it was. `ExternalAgentError.codes` says why a
  run failed. Raw events hold tool arguments and results: leave them off when
  those are private.
- Project metrics: an optional metrics file beside a project's objectives,
  checked by `cayu objectives validate` and listed by `cayu metrics list`.
  `cayu.evals` can record and replay metric evidence, reduce it exactly, and
  replay metric qualification and comparisons with exact intervals. Add the
  `metrics` pointer only once every tool that loads the declaration runs
  0.30.0; an earlier release refuses the key.
- Eval assertions read an agent's last validated structured answer from
  `context.structured_output`, with `has_structured_output` telling a JSON
  null from no answer, and agent trials keep it.
- A completed, tool-free structured run can become an eval case when a
  registered target requests the same output contract, and authored suites
  accept field assertions on the answer.
- `cayu session transcript-message SESSION_ID INDEX` reads one full redacted
  transcript message.
- `cayu cloud gateway delegations show|grant|revoke` manages a member's
  allowance for personal Gateway keys, and `cayu cloud whoami` shows the
  Gateway's public address.
- `cayu cloud connections bind --resource KIND=VALUE` names what a binding
  reaches, such as `channel='#support'`; `--repository` still works.
- `cayu.tools.MAX_TOOL_TERMINAL_PAYLOAD_BYTES` lets a tool declare the largest
  result Cayu stores by name, also inside a `ToolSpec` that `cayu check` reads.
- A knowledge maintenance pass can name who pays for the agent rechecks it
  starts (`KnowledgeRecheckCharge`), and `agent_knowledge_check(cap=...)` is
  optional.
- `CloudAgentBrokerEgressAdapter` can make its own broker client, which closes with
  the last session that uses it. A client you pass stays yours to close.
- `EgressBindingLimitError`, a `ValueError`, says how many bindings an egress
  factory needs and how many one authority holds.

### Changed

- `ExecCommand.process` passes empty and blank arguments through; only the program
  name must not be blank. Brokered sandboxes don't take them yet, so their runner
  still refuses one before it sends the command: use `ExecCommand.bash` there.
  Rebuild a sandbox image that has an older command sidecar to use one elsewhere.
- `RunnerWorkspace` writes a file larger than one command's input in parts and
  makes it visible in one rename, so a brokered sandbox takes files over about
  740 KB. A custom runner names its bound with `max_exec_stdin_bytes`.
- A task ended by a handler's own `HandlerTimeLimit` records the same details as
  one ended by the worker's limit: the limit, its grace period and the sessions it
  started. `cayu guide long-running` shows a limit per task type or input.
- With `require_basis=True`, `remember_knowledge` refuses a note that has neither a
  basis nor `same_as` before a person is asked to approve it.
- `web_fetch` also asks for JSON, so a source that honors `Accept` strictly no
  longer answers 406 or 415 for it.
- Reading an AWS credential refuses a part that isn't printable ASCII, naming
  the part and never its value.
- `knowledge_check_producer(max_entries=...)` takes any positive number.
- The Overview and `/app/inbox` of a newly generated app show the whole
  application's inbox, with every agent's approvals, knowledge proposals and
  notices, as far as the signed-in person may see them. They showed only the
  main agent's items before.
- Session inspection redacts sensitive fields inside JSON text as well as in
  structured values.
- A new SQLite store is created in one transaction, and opening one from
  several processes at once no longer fails with a locked database or a
  half-made schema.
- The application module no longer imports collaboration types that only its
  annotations name, so processes start with fewer modules.
- The guides and the generated `AGENTS.md` name the Cayu part for needs that
  applications rebuilt by hand, and `cayu cloud` help says that a mission's
  final cost can pass the limit that stops new work.

### Fixed

- Task retries: a retryable failure after another attempt succeeded releases
  its claim and records its usage, and recovering a lost retry on SQLite or
  Postgres registers its successor.
- A worker that shuts down finishes writing an ordinary task's cancellation
  instead of leaving the task claimed.
- Manual approval recovery refuses to replace a result that is already staged,
  and an approval retry keeps its siblings' staged results.
- Abandoning an orphaned session clears its pending interruption, so it
  reaches `session.failed`, and closing a session can be retried after a
  failed attempt. A custom task store opts in with
  `supports_session_retention_plan_release`.
- A stop that lands while a parent pauses for a child keeps its reason and
  request.
- Eval applications that declare a model slot read its binding instead of
  running on the fallback model.
- The check that a sandbox holds no provider credentials no longer fails a clean
  sandbox that runs as a non-root user with Python 3.11 to 3.13.
- A brokered coding factory made with `from_env` closes its broker client with the
  application. A factory that isn't registered needs its own
  `close_idle_resources()` call.
- A knowledge maintenance pass no longer resolves a flag that another pass raised
  while its own check couldn't tell.
- On Python 3.11, cancelling a caller while a worker, a Lambda sandbox or a
  verified completion shuts down is no longer lost or replaced. On Python 3.11
  and 3.12, a cancellation that Cayu hands back after its cleanup no longer
  cancels the caller's next `await` as well.
- A slow close of an isolated tool's input no longer reports a failed write.
- An external agent's launch files stay until its cleanup has finished.
- `cayu check` accepts a `ToolSpec` imported from `cayu.tools`.

### Known issues

- A managed spending ceiling (`budget.ceiling.*`) doesn't work yet for an agent
  that uses the Cayu Gateway: its runs on Gateway models are refused before the
  first model call, as in 0.29.0. Leave the ceiling unset there, and cap
  sessions in code with prices from `GatewayPrices`, as `cayu guide providers`
  shows.

### Upgrade

1. Let these finish on 0.29.0: sessions that are asleep or waiting for an answer,
   parents that wait in the foreground for a subagent, and turns queued through
   `TaskStoreDispatcher`.
2. Deploy 0.30.0. No migration runs.
3. To roll back, let what 0.30.0 paused or queued in the same ways finish first,
   then redeploy 0.29.0. If you moved a stored task series with `requeue=True` or
   `reconcile_task_series`, check its next run afterwards: 0.29.0 skips a time
   whose occurrence was withdrawn.
   Sessions started on 0.30.0 with a changed tool set (the whole `github.tools()`
   list, or `remember_knowledge` with `require_basis=True`) are refused by 0.29.0
   as well.

## v0.29.0

Upgrade: No storage migration is needed when moving from 0.28.0: storage
stays at revision 169 with compatibility floor 161, so a deploy can be rolled
back to 0.28.0 by redeploying it. Server contract stays 94 and app manifest
schema stays 19; no CLI JSON `schema_version` changed. Read Breaking changes
if you build `VirtualCredentialSpec`, grants or credential kind descriptors
directly, read `egress.grant.*` events or egress error codes, script
`cayu check`, `cayu cloud api-keys list` or `cayu cloud` limits and windows,
or keep a project generated before this release.

### Breaking changes

- `VirtualCredentialSpec(destination=...)` is now
  `VirtualCredentialSpec(destinations=[...])`, and
  `VirtualCredentialRegistry.mint(destination=...)` is now
  `mint(destinations=[...])`; `VirtualCredentialGrant.destination` is now
  `destinations`, a set of exact hosts. The `egress.grant.minted` and
  `egress.grant.revoked` events carry `destinations`, a sorted list, instead
  of `destination`. Replace `destination="api.example.com"` with
  `destinations=["api.example.com"]`. Read `destinations` from new grant
  events; events stored before the upgrade keep `destination`, so a reader
  replaying them treats it as a one-item list. A single-host credential keeps
  its egress authority fingerprint, so sessions resume without authority
  adoption.
- A virtual credential kind now applies its credential in one request-level
  step: `CredentialKindDescriptor` takes `apply` (and an optional `refuse`) in
  place of `header_rewriter`, and `rewrite_headers` is removed. The set of
  kinds is closed, so only code that built or called descriptors directly is
  affected. A credential resolution failure now answers 502 with
  `X-Cayu-Egress-Error: credential_resolution_failed` instead of
  `request_denied`; a request shape a kind cannot broker answers 400
  `unsupported_credential_use` before the vault is called, and a failure to
  apply the resolved value answers 502 `credential_application_failed`.
- `cayu check` prints its readable report by default. A script that reads its
  stdout as JSON passes `--json` (or `--format json`); with `--output FILE`,
  add `--json` to keep writing JSON. Without `--json`, an error before the
  check runs is printed to stderr as `error: ...`. Exit codes and the JSON
  report (`schema_version` 2) are unchanged.
- `cayu cloud api-keys list` prints a table of each key's id, name, scopes,
  issuer, creation, expiry, last use and state; scripts that read its JSON
  pass `--json`, which keeps the previous envelope.
- `cayu cloud` inbox, team, gateway, connection, database health, case-writing,
  deploy, activity, Compass, Release, deployment and sandbox commands no
  longer enforce copied service bounds or state service defaults: limits and
  windows are checked for form only and sent as given, and the service's
  refusal is shown in its own words. `team members --limit`, `sandboxes logs
  --limit` and `service database --window` send nothing when left out.
  `compass findings dismiss --rule` tries one bulk request and splits it when
  Cloud refuses that many findings at once. Listings that page automatically
  use the service's page size and fail on a repeated cursor, but still respect
  their result limits: `team members` returns one page (pass its
  `next_cursor` as `--cursor`), and `compass passes list` needs `--all` for
  every pass.

### Deprecations

- `cayu.managed_settings.model_setting()`, deprecated in 0.19.0, and fencing
  a claimed task mutation with only `lease_expires_at`, deprecated in 0.18.0,
  remain deprecated and are due for removal in a future minor release. Use
  `CayuApp.require_model()` with `register_agent(..., model_slot=...)`, and
  pass the claim's `claim_generation`.

### Added

- `credential_kind="aws_sigv4"` lets unmodified AWS SDKs in a virtual-egress
  sandbox call AWS with a stand-in access key id: the broker signs each
  request as sent with the real credential at its own clock, scrubs the key
  id, secret and session token from responses, and refuses SigV4A, streaming
  payloads, presigned URLs and other shapes it cannot sign with 400
  `unsupported_credential_use`. `cayu.egress.AWS_SANDBOX_ENVIRONMENT` and
  `AWS_PLACEHOLDER_SECRET` give the sandbox its placeholder secret and
  settings, and the agent privilege probe admits only the stand-in and the
  placeholder among AWS credential variables.
- `egress.request.authorized` and `egress.request.denied` events carry the
  request body's size (`request_bytes`), the scrubbed response body's size
  handed on (`response_bytes`, at a streamed response's end), the grant's
  secret name (`credential`), and for an `aws_sigv4` request the AWS
  `aws_service`, `aws_region` and `aws_operation`, each only when known.
  `cayu.egress.aws_endpoint_hosts(services, regions, *, s3_buckets=())`
  (needs `cayu[aws]`) derives the hosts an `aws_sigv4` credential binds from
  the AWS SDK's endpoint rules, with no network call.
- `cayu.vaults.AwsRoleSessionVault` and `AwsRoleSession` turn a base AWS key
  into cached STS role sessions (one call shared by concurrent callers,
  refreshed before the signature window runs out, failing closed without
  exposing values), and `cayu.vaults.sign_aws_request` signs an
  application's own AWS calls with the same standard-library SigV4 signer.
- `VirtualEgressEnvironmentFactory(environment=...)` sets fixed, non-secret
  variables in every sandbox, refusing names that collide with credentials or
  the adapter's binding, values in the virtual credential namespace, and AWS
  credential variables other than the placeholder.
- `HttpEgressPolicy(allowed_path_prefixes=...)` admits `(method, prefix)`
  pairs on path-segment boundaries, with denied prefixes still winning,
  projected into the egress authority as prefix operations.
- `KnowledgeChecks(ask_wait=...)` withholds a revision while its can't-tell
  question to a person is open, for at most that long, and the
  `KnowledgeReviewWaitTool` (`await_knowledge_review`) lets the agent sleep
  until the person answers, waking as soon as every question it waits on
  settles. A wake tool may define `may_wake_early` for the same.
- `cayu.connectors.slack.SlackClient` posts to Slack from an Agent's own code
  through its slot, `connections_from_environment()` reads `SLACK_BOT_TOKEN`
  off Cayu Cloud, and `cayu.connectors.slack.testing.FakeSlack` answers tests.
- GitHub connector: `read_pull` and `list_pulls` take `checks=False`,
  `list_pulls` asks again at half the size for a page GitHub gives up on, and
  `pull_facts_fragment` with `pull_facts_from_graphql` read pull request facts
  from a caller's own query; a non-JSON success body raises
  `GitHubUnavailable`.
- `cayu cloud agent call --file FIELD=PATH` and `--form NAME=VALUE` send a
  multipart form to an Agent route.
- `cayu cloud api-keys create --expires-at` sets when a new Organization API
  key stops working.
- `cayu cloud compound at-a-glance` lists each mission's status, kept and
  pending changes, evaluation cost and eval scores, and `cayu inbox
  acknowledge --idempotency-key` sends a Cloud Agent's acknowledgement under a
  caller-chosen key.

### Changed

- The documented `egress.request.*` payload gains the optional
  `request_bytes`, `response_bytes`, `credential`, `aws_service`,
  `aws_region` and `aws_operation` keys; existing keys are unchanged, and
  0.28.0 reads events that carry them.
- A virtual credential binds to a set of exact hosts, with no suffix or
  wildcard form, and the durable egress authority records one binding per
  host.
- A credential kind sees the request as it will be sent: the path and query
  as encoded on the wire, and the `Host` of a routed upstream.
- `S3ArtifactStore` listings by session leave an empty index entry beside
  each artifact they read and skip artifacts an entry proves belong to
  another session; metadata stays authoritative. Releases without this ignore
  the entries.
- An idle task worker logs a lost task store connection once, retries at its
  poll interval and claims again when the store answers, instead of stopping.
- `cayu check` reports `SCAFFOLD_CONTRACT_NEWER_CAYU` with both versions and
  the update command when a project's scaffold plan needs a newer Cayu than
  the CLI, and `cayu check` and `cayu generate preset` read a project's
  recorded coding options through one reader that validates them.
- `cayu cloud cases list` and `confirm` label confirmed cases as stored in
  development or held-out and show the mission coverage Cayu Cloud reports.
- The virtual egress and execution guides name a Cayu Cloud sandbox with agent
  broker egress as the hosted path, and Lambda MicroVM as the option in your
  own AWS account.

### Fixed

- Tool-call recovery: manual recovery of a sibling keeps an external
  receipt's replay; a conflicting approval retry keeps the session's execution
  deadline; a refused manual effect recovery keeps the accepted answer; an
  approval closed by a session limit replays its approved effects; staged tool
  calls no longer count as another dispatch when an approval is retried;
  manual recovery refuses a call whose result is already staged; resuming a
  pending user-input round checks its task first; incomplete-session recovery
  retries a failed workspace copy-back for an interrupted session that still
  holds pending work; and approval resolution checks the attached task before
  it records the decision.
- A task worker keeps its completed-continuation count across task store
  retries, so it doesn't run past `max_tasks`.
- The egress proxy mints leaf certificates for hostnames over 64 bytes,
  keeping the host in the subject alternative name.
- The egress proxy reads origin-form request targets that start with `//` as
  paths instead of dropping their first segment.
- Responses to `HEAD` carry the origin's `Content-Length`, except under a
  content coding or a browser policy.
- Editing or retiring a knowledge entry, or keeping a correction, settles an
  open can't-tell question about the revision it leaves.
- A project generated without a model provider answers a new conversation with
  503 and the setup step instead of 500. In an existing project, import
  `ProviderNotConfigured` from `cayu.providers` and raise it in
  `_ScaffoldPlaceholderProvider.preflight_model_target` in
  `configuration/providers.py`.

## v0.28.0

Upgrade: No storage migration is needed when moving from 0.27.0: storage
stays at revision 169 with compatibility floor 161, so a deploy can be rolled
back to 0.27.0 by redeploying it. Server contract stays 94 and app manifest
schema stays 19; no CLI JSON `schema_version` changed. Sessions started on
0.27.0 with `ModelCompactor` or `PromptCacheCompactor` need an
execution-profile adoption or a new session because both built-in compactors
moved from material version 3 to 4 (and the same applies if rolling back a
0.28.0 session to 0.27.0). Read Breaking changes if you use built-in
compactors, run `cayu` CLI commands without a terminal, script removed
`cayu cloud` commands, `cayu cloud doctor`, `cayu cloud gateway usage agent`,
or client-side CLI limits, run bound knowledge rechecks, declare numeric
managed settings, use fork controllers or queued dispatch, configure provider
failover, resume onto a different model target, use dynamic secret-scope
environments, or run distributed scripted evals.

### Breaking changes

- `ModelCompactor` and `PromptCacheCompactor` now reject compaction summaries
  that the provider ended early (`length`, `content_filter`, or `incomplete`
  status) for every caller with a non-retryable `ModelProviderError`
  (`error_code="compaction_output_truncated"`), instead of keeping partial
  summary text. Completed usage is retained under
  `compaction_outcome="truncated_summary"` without mutating the checkpoint.
  When a compaction attempt fails with a `ModelProviderError` (other than a
  stream deadline) after completing, `context.compaction.failed` (and the
  `compaction_failure` object on `session.failed` and task failure payloads)
  now retains its sanitized provider failure fields (`status_code`,
  `provider_error_code`, `provider_error_type`, `provider_retryable`, and
  `retry_disposition`) while keeping `model.completed` without a duplicate
  `model.error`. Both built-in compactors advanced from execution-profile
  material version 3 to 4, so existing sessions using them require
  execution-profile adoption or a new session on upgrade.
- Removed `cayu cloud admin`, `cayu cloud platform`, `cayu cloud
  access-requests`, `cayu cloud organizations create` and `rename`, and
  platform-admin cross-Organization `--organization` targeting on Agent
  export, import, and database commands (`cayu cloud applications import` now
  enforces the Agent-home check and treats `--organization` as the
  acting-Organization confirmation flag). `cayu cloud doctor` no longer reads
  the platform report or includes `platform` in its JSON result. Organization
  repairs now live under `cayu cloud runtimes hold|release-hold|retire` and
  `cayu cloud activity reader show|setup|restart`; use `cayu cloud deployment
  destroy --wait` in place of `cayu cloud admin cleanup`.
- `cayu` CLI commands run without a terminal now print the once-a-day
  newer-release notice to stderr in the format of the command's own output:
  JSON commands emit one `{"cayu_notice": {...}}` line, text commands print
  the plain sentence, and JSON Lines commands print nothing. `cayu serve` and
  `cayu worker` skip the check and notice completely. Scripts that treat any
  stderr output as a failure should set `CAYU_NO_VERSION_CHECK=1`.
- An agent knowledge recheck run at use under a member binding no longer
  writes its still-correct confirmation, renewal, or observed basis to the
  shared store for other readers. It keeps a process-local shadow for that
  binding instead, so other readers are unaffected and may run their own
  recheck, and a worker restart drops the shadow.
- Bundled OpenAI (including the subscription adapter), Chat Completions, and
  Cayu Gateway adapters now classify usage-policy and safety refusals
  (`content_filter`, `content_policy_violation`, `cyber_policy`,
  `invalid_prompt`, and `moderation_blocked`) with `provider_refusal="policy"`
  and `provider_refusal_code` on `model.error` and `RunOutcome.failure`; on
  `ModelProviderError`, both keys are inside its `provider_refusal`
  dictionary. Policy refusals are now always non-retryable on the refusing
  model and can move to the next configured ordinary-model failover target
  without local retries.
- `int` and `number` managed settings (including floats and declared `default`
  values) outside the signed 64-bit durable JSON integer range (`-(2**63)` to
  `2**63 - 1`) are now refused during validation and before adoption instead
  of failing later when `session.started` is written.
- Resuming a session onto a different model target, or resuming with model
  failover configured, now runs hosted-tool preflight on the target provider
  (and every failover candidate) before admission, rejecting unsupported
  hosted tools without changing the retained session, transcript, or events.
- For environments with dynamic secret resolution scopes, workspace copy-back
  and binding finalization failure evidence now withholds exception messages
  (`"binding finalize failed"`) and extension-defined exception type names
  (`"Exception"`), preserving built-in exception types, `CancelledError`,
  `SyncBindingSourceConflictError`, failure phases, outcomes, and
  committed-output evidence.
- Every continuation of a fork controller's fork (including wakes, recovery,
  host `resume`, and `dispatch`, with or without `host_tool_rule`) now
  enforces the controller's current enrollment, `agents`, and host-tool
  allowance before each step and tool call: steps fail with
  `ForkControllerDenied`, disallowed calls end as `tool.call.blocked`
  (`blocked_by="fork_controller_allowance"`, with no tool hooks), recovery
  closes ambiguous or approval-gated fork calls as refused instead of
  pausing, and `deliver_session_wake` raises `ForkControllerDenied` (leaving
  the wake open) when a fork's controller body agent is no longer registered.
- When only a resume's per-request run settings (`max_steps`, `limits`,
  `retry_policy`, `tool_completion`, `structured_output`, or `budget_limits`)
  differ from those the session was admitted with, the runtime now raises
  `ExecutionProfileRunSettingsMismatch` (a subclass of
  `ExecutionProfileMismatchError`), and the fork controller HTTP route
  answers 409 with code `run_settings_mismatch` instead of
  `execution_profile_mismatch`.
- Queued dispatch now freezes its required execution profile's policy
  component from the dispatch request rather than copying the predecessor's
  policies, matching inline dispatch and resume.
- A queued dispatch's cancellation fence now lets cancellation propagate and
  stops after three refused writes per fence call instead of retrying
  indefinitely; the drain makes up to three fence calls before joining the
  operation and one final call after the operation ends (if not cancelled).
  An unfenced claim stays held until its lease lapses, when reclaim returns
  unstarted claims to `pending` and fences started ones.
- `cayu cloud` compass, cases, isolated eval, gateway USD, and deploy
  candidate commands no longer enforce copied client-side service bounds
  (including the 3600-second minimum on `deploy --no-promote
  --expires-in-seconds`), and `cases` proposal lookups and isolated `eval
  runs list` now follow listing cursors to the end instead of stopping at a
  fixed page cap (failing if a cursor repeats). These commands send typed
  values as given, report Cloud's validation messages directly, match any
  stored candidate expiry on replay when `--expires-in-seconds` is omitted,
  and keep a case-writing request whose expiry is unknown until it is
  answered or dropped with `cayu cloud cases write --forget`. Runtime-owned
  limits remain (`compass grants propose --expires-in-seconds` and `eval runs
  list --on live --limit`), as do gateway `--limit`, `--model`, and `usage
  agent --all` page limits.
- `cayu cloud gateway usage agent` now refuses `--since` at or after
  `--until` with `invalid_input` instead of returning an empty filtered
  result.
- Distributed eval workers now validate and consume scripted providers using
  the run's admitted `max_concurrency` rather than the worker's local slot
  count, rejecting non-concurrent scripted providers even on a worker with
  one local slot.

### Deprecations

- `cayu.managed_settings.model_setting()`, deprecated in 0.19.0, and fencing
  a claimed task mutation with only `lease_expires_at`, deprecated in 0.18.0,
  remain deprecated and are due for removal in a future minor release. Use
  `CayuApp.require_model()` with `register_agent(..., model_slot=...)`, and
  pass the claim's `claim_generation`.

### Added

- `cayu cloud cases status|enable|disable`, `write`, `writes list|show`,
  `list`, `show`, `confirm`, `discard`, and `retry-writers` to turn case
  review on or off for an Agent, start and follow case-writing jobs, review
  proposed cases, and mark failed case writers to run again.
- `cayu cloud gateway usage agent-month` to inspect an Agent's settled
  monthly Gateway requests and cost per day and per model.
- `cayu cloud runtimes hold|release-hold|retire` and `cayu cloud activity
  reader show|setup|restart` for Organization-level runtime artifact holds,
  retirement, and activity reader management.
- `KnowledgeChecks(ask_on_cannot_tell=True)` (off by default) raises one
  `recheck_cannot_tell` flag per revision (a reason code now reserved by
  `KnowledgeChecks`) when an agent recheck answers that it cannot tell,
  settled only by a person's answer or when the revision is edited, retired,
  or deleted; `KnowledgeFlagProducer(settle_only=...)` lets producers own
  reasons for settling only.
- `KnowledgeOutcomeSignals(denied_approvals=..., failed_evals=...)` on
  `CayuApp` (both off by default) records denied tool approvals and failed
  evaluations as rejected-work knowledge outcomes for revisions shown since
  the previous decision or failed eval, and `RejectedWorkFlags(...,
  within=timedelta(...))` can require outcomes to fall within one time
  window.
- Fork controller tool governance options:
  `ForkController(host_tool_rule=ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL,
  excluded_host_tools=...)` to admit an agent's non-MCP, non-pausing
  effect-free tools that run without approval dynamically (and list them
  under `agent_host_tools` in `ForkControllerEnrollment`),
  `simulate_host_tools=True` to expose non-pausing tools outside the
  allowance as simulated calls recorded without running,
  `max_tool_calls_per_fork` to bound real tool calls per fork, and
  `Tool.stand_in(arguments)` with `stand_in_tools` (and matching
  `CAYU_FORK_CONTROLLER_*` environment variables) to let trusted stand-ins
  answer simulated calls off the event loop.
- `KnowledgeStore.newest_change_sequence()` reports a store's newest
  change-log sequence in one indexed read (with a default fallback to
  `read_changes`).
- GitHub connector additions: `GitHubClient.with_permissions(...)` and
  `GitHubClient.permissions` (`PERMISSIONS_HEADER`), exported
  `RAW_MEDIA_TYPE` for raw file/blob reads, `markers_of(...)` to read every
  marker in a body, `file_issue_once(..., assignees=...)` (with
  `WrittenOnce.assigned` and `assignment_error`), richer `PullRequestFacts`
  (`body`, `head_repository`, `default_branch`, `private`), and expanded
  `FakeGitHub` routes and payloads.

### Changed

- `ForkController(allow_model_runs=True)` and
  `CAYU_FORK_CONTROLLER_ALLOW_MODEL_RUNS=true` no longer require a per-fork
  dollar cap: `total_budget_limit` (or `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_USD`
  with the reservation token variables) can be set on its own, uncapped
  controllers no longer require a durable `budget_ledger` or exclude
  provider-hosted tools, and enrollments report unset caps as `None` (`null`
  over HTTP). Adding `fork_budget_limit` to a fork that already spent without
  one fails closed with `ForkControllerDenied`. `cayu cloud compass model-runs
  allow` no longer requires `--fork-budget-usd` or `--total-budget-usd` and
  adds `--reservation-input-tokens` and `--reservation-output-tokens`.
- `cayu cloud service status` no longer emits the retired system-Agent
  mismatch warning.
- `cayu cloud gateway usage agent` with `--since` or `--until` now sends the
  window as `since` and `until` query parameters so Cayu Cloud seeks to the
  window's own pages, stops when Cloud reports `complete: true` (or, on an
  older Cloud that answers 400 `unsupported_request`, falls back to reading
  without those parameters and stops after a non-empty page whose requests
  all came before `--since`), and sets `evaluations_windowed: true` when
  Cloud keeps the window and every returned request falls within it
  (`evaluations_windowed: false` otherwise).
- The Cayu Cloud inventory reporter checks knowledge store change sequences
  on each idle pass and registers again when reported tools, settings, or
  shared knowledge change (including scoped stores built after startup),
  holding usage reports at the event sequence before the check.
- `SandboxBrokerClient.wait_until_ready` polls starting brokered sandboxes
  every 0.25 seconds (or `poll_interval_s` when shorter) for the first five
  seconds after leaving the queue before falling back to `poll_interval_s`
  (default 1 second).
- Session deletion reuses each artifact store's listing within one closure,
  skips the redundant pre-claim listing, and logs per-dependent-store timing
  for set-closure planning and erasure.
- `TaskStoreDispatcher.run_worker` retains a queued dispatch's claim beside
  the loop (up to 16 retained claims) while its finished session releases
  terminal hooks or trailing cleanup, letting the worker claim and run later
  tasks instead of starving the queue.
- Refreshed model and pricing provenance dates in the bundled model catalog
  and price book.

### Fixed

- Forks that keep their source's finalization and structured-output profile
  components now record their source's admitted loop settings (`max_steps`,
  `limits`, `retry_policy`, and `structured_output`) at creation and fall back
  to lineage for older forks, so resuming them without repeating those
  settings is no longer refused.
- Runner workspace operations send their guest program on stdin with exact
  length framing instead of as a command argument, avoiding the Docker
  runner's per-argument limit.
- A stop that cancels a run while it writes a sleep, question, or
  foreground-child pause now publishes the recorded stop from the run itself
  and releases its fence instead of falling back to an abandoned-run
  interruption.
- Recovery accepts a model step's own earlier pre-dispatch budget reservation
  release (with nothing charged and no dispatch fence) instead of failing
  resume on a release conflict.
- Rejected worker metrics validation now releases the shared poller
  subscription and closes the slot's resources inside the cleanup block.
- Queued successor invocations keep their request policies registered under
  the policy owner so receipt recovery with omitted policies succeeds.
- Shared budget checks update their default provider and model when execution
  initializes or switches to a fallback target.
- Managed settings HTTP reports serialize without ASCII escaping so the
  encoded body matches the UTF-8 byte-size check.
- Completed tool results returned while handling cancellation are published
  or durably staged before interruption stops the run.
- Eval workers retry transient store contention when refreshing fenced eval
  run claims instead of abandoning a live claim.

## v0.27.0

Upgrade: Run `cayu storage migrate`: storage goes from revision 167 to 169,
two additive revisions, and the compatibility floor stays 161, so a deploy can
be rolled back to 0.26.1 by redeploying it, skipping that release's `cayu
storage migrate`, which refuses the newer database. Server contract stays 94
and app manifest schema stays 19; no CLI JSON `schema_version` changed. Stop
earlier releases before starting this one on a shared workspace or temporary
directory (see Changed). Read Breaking changes if you write a custom
`NoticeWriter`, repeat queued on-idle messages in a resumed turn, use agent
rechecks or knowledge check defaults, edit knowledge to settle flags, run
`--until-idle` workers, script `cayu cloud eval runs show`, Compass or
Compound reads or the removed `cayu cloud` commands, or register with Cayu
Cloud.

### Breaking changes

- Session messages queued with `delivery_mode="on_idle"` before a new turn's
  first model step is prepared (a run, or a resume that doesn't continue a
  pending tool round) are delivered in that step, after the turn's own input,
  instead of at the turn's end. Callers that copy such a message into a
  resumed turn's input should stop, or the model reads it twice. In eval
  scenarios a "When idle" step, and every step listed after it, waits for the
  turn's first completed model step.
- Knowledge checks: a confirmation lasts until what the entry rests on
  changes, not one hour. Plain checks run at use and rest 60 seconds after a
  confirmation (an hour on a scheduled pass); agent rechecks run only on an
  unconfirmed entry or after a plain check sees a change. `KnowledgeChecks`
  takes `plain_floor`, `recheck_floor` and `unwatched_floor`, a `fresh_for`
  window now means at most that long, and `DEFAULT_KNOWLEDGE_CHECK_FRESHNESS`
  is removed; pass `fresh_for=timedelta(hours=1)` for a one-hour window.
  Registering more until-changed rechecks that may apply to every revision
  than `max_concurrency` is refused.
- An agent recheck started at use reads knowledge with the recheck agent's
  own knowledge scope, not narrowed by the reading agent's, so its verdicts
  can change, and readers under different member bindings no longer share a
  run. Give the recheck agent a `knowledge_scope` no wider than the agents
  that read its entries.
- `NoticeWriter.raise_notice` takes `text_audience=`. A custom writer without
  it fails with `TypeError` when an agent recheck raises a flag, and a
  scheduled pass then fails; add the keyword. A custom `NoticeStore` must
  keep `Notice.text_audience` beside its record.
- A knowledge edit that changes nothing, resending identical text included,
  succeeds with `changed: false`, writes no revision and settles no flags; it
  used to publish a new revision. An edit that keeps the text is refused
  while the revision has an open flag. Settle a flag with `cayu knowledge
  confirm` or an edit that changes the text.
- `cayu cloud eval runs show` exits 2 for an isolated run that failed, was
  cancelled, or completed with no trial that produced a result; the output is
  unchanged. Scripts that treat any non-zero exit as a failed read should
  check `ok` in the `--json` output.
- Registration with Cayu Cloud reports more knowledge entries, each with its
  id, title, kind and the kind of author (`app`, `user`, `model` or
  `system`): entries in stores built with `knowledge_store_for`, entries
  people wrote, and a model's entry once a person's review approved its
  current revision, directly or by keeping a correction of the revision
  before it. Only `app` entries in the application's own store were
  sent before, so more titles now reach Cayu Cloud. Pending, expired and
  archived entries stay out, as do entries with a `user`, `session` or
  `task` visibility; give an entry one of those visibilities to keep its
  title in the app.
- `cayu check --deploy` warns with `WORKER_UNTIL_IDLE_STRANDS_WORK` when a
  `[worker]` command passes `--until-idle` but its entrypoint creates task
  types no pause hook in the app factory creates, so `--fail-on warning` can
  now fail; `cayu cloud deploy` doesn't block on it. `cayu cloud init` writes
  the flag only when a pause hook creates the same task types. Create those
  tasks from a pause hook, as `PauseTimers` does, or remove `--until-idle`.
- `cayu cloud compass` and `cayu cloud compound` reads wait up to 60 seconds
  for Cayu Cloud's answer while the product wakes, and a read that gets none
  is sent again within the 2-minute starting wait, then fails with category
  `agent_starting` and the product's code instead of `api_unavailable`.
  Scripts that matched `api_unavailable` on those reads should match
  `agent_starting` too. `--timeout-seconds`, when given, still bounds every
  request.
- Removed `cayu cloud admin system-agents`, `cayu cloud organizations
  add-member`, and `--organization` on `cayu cloud database query` and
  `statements`: Cayu Cloud no longer serves their routes. An Organization's
  admins invite their own people with `cayu cloud team invite` and query
  their own Agents' databases with `cayu cloud database query`.

### Deprecations

- `cayu.managed_settings.model_setting()`, deprecated in 0.19.0, and fencing
  a claimed task mutation with only `lease_expires_at`, deprecated in 0.18.0,
  are due for removal in the next minor release. Use
  `CayuApp.require_model()` with `register_agent(..., model_slot=...)`, and
  pass the claim's `claim_generation`.

### Added

- `cayu knowledge edit` takes `--kind`, `--metadata KEY=VALUE` and
  `--remove-metadata KEY`, and its text is optional; `POST
  /api/knowledge/{entry_id}/revise` takes `kind` and `metadata`. `cayu
  knowledge show` and `GET /api/knowledge/kept/{entry_id}` say whether the
  registry exempts the entry and which checks apply to it.
- `cayu cloud eval runs list --release RELEASE`, with trials finished and
  each runner's exit, and `cayu cloud compound status` names the command that
  lists a mission's evaluations.
- `cayu cloud compound start --title TEXT --requirement TEXT` starts a plain
  mission without a brief file.
- `ModelProvider.streams_requests` lets an adapter say it streams every
  request.
- `[tool.cayu.improvement]` takes `host_scorers` (a scorer per eval target
  that runs in the evaluator's process, with withheld reference files) and
  `held_out` (a sealed case split per target), both under evaluator-only
  paths. 0.26 refuses a declaration that uses them, so remove them before
  rolling back.
- The bundled model catalog and price book include OpenAI's GPT-6.3 Astra.
- `cayu new` projects with evals get a host scorer, a withheld reference
  file and a held-out split, so an improvement mission can start on them,
  and `cayu objectives validate` reports what a mission still needs
  (`improvement_readiness` in `--json`; the exit status is unchanged). `cayu
  guide improvable-agents` explains each part.
- `CayuApp.get_sessions_cost(query, pricing)` prices every session an
  `EventQuery` selects, with per-session totals, under the caller's access
  bounds.
- `cayu cloud activity runs` lists an Agent's runs with their cost, follows
  every page, and totals cost per currency by UTC day and overall, saying
  how many runs have an incomplete cost.
- `cayu cloud reach grant` lets one of an Organization's Agents reach
  another, naming the calling Agent, the controller and the agents it may
  read, and prints the grant as `cayu cloud reach list` does.

### Changed

- At use, a model whose knowledge scope doesn't cover the audience recorded
  with a flag's evidence is told the revision is flagged, with the flag's
  title and reason, but not the evidence or a proposed correction's text.
  People's views are unchanged.
- An agent recheck that ends without a verdict isn't started again on the
  same revision within `recheck_floor`.
- The flags one knowledge check result raises take turns, at most
  `max_concurrency` at once.
- `cayu cloud compound start` checks a brief before sending it and names the
  wrong field, and fills in a missing `agent_id` or `schema_version`.
- `cayu cloud eval runs show` says when a run's runner failed and no trial
  produced a result, with each runner's exit and missing outputs.
- Per-path lock files (snapshots, exports, bundle containers, Docker coding
  allocation, tree publication and workspace writes) are deleted on release,
  so the temporary directory no longer grows with every name locked. Each
  holder checks after locking that its file is still at the path; an earlier
  release doesn't, so two releases must not share one workspace or temporary
  directory at once.
- The worker `--until-idle` check follows an entrypoint bound under another
  name or imported from another project module. An entrypoint it can't
  read is reported as `WORKER_UNTIL_IDLE_UNVERIFIED` (information) instead
  of `WORKER_UNTIL_IDLE_UNSUPPORTED`, and `cayu cloud init` leaves the flag
  out and says why.
- `load_activation_receipt` on a bound knowledge store accepts the store's
  review scope, as entry, chunk and evidence reads already do; a caller
  passing the bound scope or none reads as before.
- `LocalArtifactStore` documents that its locks hold only on one machine,
  and `cayu check --deploy` reports `LOCAL_ARTIFACT_STORE_ACROSS_MACHINES`
  (information) when `cayu-cloud.toml` runs the app in several containers
  sharing `/data`; use `S3ArtifactStore` there.
- Refreshed the bundled model catalog and price data.

### Fixed

- A compaction call that the provider's HTTP response refused before any
  stream output is recorded with zero usage, so a budget that refuses
  unpriced steps no longer stops its whole scope. This covers 400, 401, 402,
  403, 404 and 429 on a streamed request from an adapter that reports where
  the error came from.
- The publication children `cayu doctor` starts no longer import the
  application and its stores, and its staging cleanup child imports only the
  standard library, so support bundles publish and clean up within their
  deadlines.
- `cayu doctor`'s worker limit starts when the worker has finished importing
  the checks, so a busy machine no longer fails a healthy project's bundle.
  Startup has its own bound equal to the worker limit, so the command's own
  deadline can reach 60 seconds after it starts counting, where it was 40.
- Two PostgreSQL knowledge store tests turn off pgvector's iterative HNSW
  scans, so they keep their premise on pgvector 1.0.
- Runner workspace branch operations send their guest program on stdin, so
  they no longer exceed the Docker runner's command argument limit.

## v0.26.1

Upgrade: No migration or configuration change is needed when moving from
v0.26.0. v0.26.0 was tagged but not published; v0.26.1 carries everything
listed under it below, so read both when moving from v0.25: run `cayu storage
migrate` and follow v0.26.0's upgrade summary and Breaking changes. Storage
stays at revision 167 with compatibility floor 161, so a deploy can be rolled
back to 0.25 by redeploying it. Server contract stays 94 and app manifest
schema stays 19. No CLI JSON `schema_version` changed.

### Breaking changes

None.

### Added

- `cayu cloud init` writes `cayu worker NAME --until-idle` for a declared
  worker whose entrypoint supports it, so Cayu Cloud starts the worker only
  when its work is due and an idle Agent keeps no worker running. A worker
  that creates its own tasks when it runs gets the flag only when the project
  also creates them where a session pauses; otherwise init writes the plain
  command and a note saying why.
- `cayu check --deploy` reports a worker that could be started only when work
  is due but isn't (`WORKER_RUNS_CONTINUOUSLY`, info) and a worker command
  that uses `--until-idle` on an entrypoint that doesn't support it
  (`WORKER_UNTIL_IDLE_UNSUPPORTED`, warning). Neither blocks `cayu cloud
  deploy`.

### Changed

- Projects generated with the long-running preset create a pause's reminder
  and deadline in whichever process pauses the session, through a
  `PauseTimers` runtime hook, so a timer worker started only for due tasks
  finds them. The worker still sweeps once per run for pauses without timers
  and for stalled sessions.

### Fixed

- The PostgreSQL tests pin their PostgreSQL 16 image by digest, as the
  PostgreSQL 18 image already was, so a new pgvector release under the same
  tag no longer changes what the vector tests run against.

## v0.26.0

Upgrade: Run `cayu storage migrate`: storage goes from revision 165 to 167,
two additive revisions, and the compatibility floor stays 161, so a deploy can
be rolled back to 0.25 by redeploying it. Tool-effect records now carry the
call's dispatch time, which 0.25 reads and 0.24 refuses, so roll back no
further than 0.25, and let enrichment jobs whose learning candidates carry a
basis finish before rolling back, since 0.25 refuses their preparations.
Server contract stays 94 and app manifest schema stays 19;
no CLI JSON `schema_version` changed. Scripts that run `cayu knowledge
confirm` must pass `--revision`, and `cayu cloud` now signs in to
`https://cloud.cayu.ai` by default, so run `cayu cloud login` once (see
Breaking changes).

### Breaking changes

- `cayu knowledge confirm` requires `--revision N`, the revision the person
  read, from `cayu knowledge flags show` or `cayu knowledge show`.
- `POST /api/knowledge/{entry_id}/confirm` on a revision with no open flag
  now records a confirmation and answers 200 with `"flags": []` instead of
  404.
- `open_application_stores` now opens a notice store in the same database,
  on the shared pool, and a `CayuApp` built on its session store uses it
  unless given its own (`notices=False` opens none). Knowledge tools and
  automatic recall read open knowledge flags from the app's notice store by
  default and mark flagged entries for the model; `flags=False` and
  `AutomaticRecallContextPolicy(show_knowledge_flags=False)` turn that off.
  `GET /api/knowledge/flags` on such an app answers with an empty list
  instead of 404.
- A custom `NoticeWriter` must accept the new `reopen` keyword on
  `raise_notice`, and a `KnowledgeLookupObserver` bound with
  `knowledge_lookup_scope` now takes one argument, the lookup's payload,
  instead of the namespace and entry ids.
- `remember_knowledge` no longer takes `observed_at` from the model; the tool
  dates each item itself.
- With `mark_unrecheckable=True`, `search_knowledge` shows the mark under each
  hit instead of in a trailing list, and `read_knowledge` shows it above the
  text. `RememberKnowledgePolicy(require_basis=True)` refuses with new
  wording.
- A `KnowledgeStore` of your own that overrides `confirm_entry` must accept
  the new `confirmed_by` keyword. The checks runner passes it, and a store
  that refuses it records no check confirmation.
- A `KnowledgeChecks(exempt=...)` rule that raises now means the entry is
  checked, where it used to mean it was exempt, and `exempt_kinds` given as a
  bare string is refused with `TypeError`. Entries exempt on a schedule are no
  longer in `KnowledgeFlagScan.covered`.
- `agent_knowledge_check(cap=...)` requires `cap.reservation`, the most one
  recheck step may use, so a recheck can't pass its cap by the step in
  flight; as for a capped fork, the recheck agent can't use provider-hosted
  tools or file inputs. An application object passed as `app` must provide
  `knowledge_recheck_caps` (`CayuApp` does).
- A session forked by a fork controller is left out of `GET /api/inbox` and
  its counts, and every route that would approve, deny, answer or dismiss its
  gate refuses it (404 from the inbox, 403 from `/tool-approvals/resolve`), so
  the fork waits for its controller instead of a person.
- Fork-controller fork, resume and snapshot refusals answer 409 or 422 with
  `{"detail": {"code", "message"}}` instead of a bare 422 or a 500, and an
  execution profile mismatch answers 409 `execution_profile_mismatch` instead
  of 500. A fork of a source outside the controller's scope answers 403
  before its state is judged.
- A pending knowledge maintenance publication started by an earlier release
  from sources that have a basis, retried after upgrading, is refused as
  different material for the same operation, because the replacement now
  carries its sources' basis. Publish it again under a new plan, or decide
  the existing proposal as it is.
- The default Cayu Cloud address is `https://cloud.cayu.ai`, a new
  production service. A login saved for the earlier default is refused with
  `login_api_mismatch`: run `cayu cloud login` once. An Agent this machine
  deployed at the earlier address is recorded as living there, so its next
  deploy at the new one answers `agent_organization_mismatch` until it passes
  `--organization ORG`; later commands need nothing. A context made with
  `--api-url` is unaffected.
- With the default saved login and no selected context or API key, a `cayu
  cloud` command refuses with `context_api_mismatch` when
  `CAYU_CLOUD_API_URL` names a Cloud other than production, instead of
  acting on production.
- `cayu cloud deploy`, `cayu cloud init` and `cayu check --deploy` stop with
  `DEPLOY_LOCK_OUT_OF_DATE` when `uv.lock` names another project or leaves
  out a dependency `pyproject.toml` lists. Such a deploy used to fail in
  Cayu Cloud's image build after upload; run `uv lock`.

### Added

- Knowledge entries can say what they rest on: `basis` (typed sources with
  optional fingerprints), `valid_until` and `last_confirmed_at`, from
  `remember_knowledge`, `KnowledgeIndexRequest`, `cayu knowledge add --basis
  KIND REFERENCE [FINGERPRINT] --valid-until` and `POST /api/knowledge`.
  Stores record confirmations without writing a revision
  (`confirm_entry`, `read_confirmation`). Storage revision 166 adds the two
  tables.
- `open_application_stores(knowledge_basis_requirement=KnowledgeBasisRequirement(...))`
  refuses a new entry without a basis on every write path, with exempt
  kinds; entries kept before keep working. `mark_unrecheckable=True` on
  `ListKnowledgeTool`, `FindKnowledgeTool` and `AutomaticRecallContextPolicy`
  marks entries that rest on nothing.
- Knowledge checks: register async `KnowledgeCheck`s on
  `CayuApp(knowledge_checks=...)` to compare entries with what they rest on
  before the model sees them, on a schedule through the flag maintenance pass
  (`knowledge_check_producer`, `run_knowledge_flag_maintenance_worker`), and
  when the application names a changed source (`recheck_knowledge_on_change`,
  `cayu knowledge changed`, `POST /api/knowledge/changed`). Still-correct
  verdicts confirm the entry, wrong ones raise a flag with evidence, and
  undecided entries are marked or withheld. `valid_until_check()` ships
  ready to register.
- `agent_knowledge_check(...)` gets a check's verdict from a run of one of the
  application's agents, charged to a named budget under a required cap and
  timeout, and confined to the entry's own labels.
- `report_knowledge_outcome` records rejected or corrected work against the
  knowledge a session was shown, and `RejectedWorkFlags` flags a revision once
  enough separate outcomes count against it. `cayu knowledge outcomes report`
  and `list` and the `/api/knowledge/outcomes` routes do the same from
  outside. `knowledge.lookup` events record the exact revisions put in front
  of the model and how (`shown_ids`, `shown_revisions`, `shown_as`), apart
  from what a search returned, and outcomes count only what the work could
  have relied on (`--shown` narrows it).
- A wrong verdict can carry a `KnowledgeCorrection`, which goes to review as
  a proposal; until it is kept or dropped the model reads it, marked as
  unreviewed, in place of the stale revision
  (`KnowledgeChecks(wrong="propose" | "withhold")`). Keeping it with `cayu
  knowledge keep` or the inbox publishes the entry's next revision, and the
  approve route's answer names it in `kept_correction`.
- `LearningCandidate` takes `basis` and `valid_until`, so curated entries can
  be rechecked, and a maintenance merge's replacement rests on the union of
  its sources' basis, so merges work when a basis is required.
- `cayu knowledge flags list`, `show` and `summary`, `cayu knowledge confirm`
  and `cayu knowledge edit` review and settle flags on a local store
  (`--sqlite`, `--postgres`) or a deployed agent, with matching
  `/api/knowledge` routes. `cayu knowledge show` lists an entry's open flags,
  and flag details name the check behind a flag and its evidence.
- A confirmation records who or what made it (`KnowledgeConfirmer`: a
  person, the registered checks by id, or whoever else names itself).
  `cayu knowledge show` and the knowledge detail routes show it as
  `last_confirmed_by`; the model is never shown it. Storage revision 167 adds
  the column.
- An agent can recheck kept knowledge when it is about to be shown:
  `agent_knowledge_check(at_use="budget" | "session",
  at_use_wait_seconds=...)` names who pays and how long the model waits, and
  concurrent readers of one revision share one run.
- `KnowledgeChecks(while_rechecking="proceed")`, or the same on one
  `KnowledgeCheck`, shows the model an entry at once, marked "Being
  rechecked", while its check finishes in the background; the verdict is
  recorded as a waited one would be.
- Exemptions from knowledge checks are complete: by kind, by rule, or at use
  only (`KnowledgeChecks(exempt_at_use=...)`,
  `KnowledgeChecks.is_exempt(entry, trigger=...)`). An exempt entry isn't
  marked "Not recheckable" and doesn't take a place in the scheduled pass's
  entry limit.
- A check that finds kept knowledge wrong and knows the fix can publish it as
  the entry's next revision: `KnowledgeChecks(wrong="correct")`, or
  `wrong="propose"` with the application's rule for new knowledge
  (`governance=`, `activation_policy=`). `KnowledgeCheck(
  review_corrections=True)` keeps one check's corrections for review, and an
  agent recheck can give a correction, proposed unless
  `agent_knowledge_check(correct_directly=True)`.
- `flag_knowledge` (`FlagKnowledgeTool`, off unless registered) lets the
  model flag the exact kept revision it was shown as wrong and propose a
  correction for review. A direct change needs the application's grant and
  never overrides a person's confirmation.
- The kept, pending and archived knowledge lists take `text=true` and return
  each entry's whole redacted text and what it rests on within a bounded
  page. `cayu knowledge list --full` and `cayu knowledge export` (JSON Lines)
  use it, and read details one by one only from a server that predates it.
- `cayu guide knowledge-upkeep` walks through basis, flags, checks, scheduled
  passes and rejected work, and generated projects point to it.
- `MessageWindowContextPolicy(keep=...)` keeps every message a predicate
  selects, with the rest of its tool round, ahead of the window.
- Adaptive compaction sizes Cayu Gateway models from the limits the Gateway
  serves, read on the first request that needs them
  (`ModelProvider.serves_model_limits`, `served_model_catalog()`).
  `AdaptiveCompactionContextPolicy(uncompacted_if_unsized=True)` runs a model
  it can't size without compaction and one warning instead of failing, and
  newly generated Gateway projects use it.
- Cursor forks (`transcript_cursor` without the checkpoint) can start from
  interrupted sessions and from sessions waiting on an approval, a question
  or a tool round; the source keeps its pause.
- Fork refusals raise `ForkRefused` with a stable `ForkRefusalReason`.
- Fork controllers: `CAYU_FORK_CONTROLLER_PRICE_BOOK` names a price book for
  both caps; environment-enrolled controllers on the Cayu Gateway price their
  caps from the Gateway's live prices (`ForkCapPricing`,
  `gateway_fork_cap_pricing`, `priced_fork_controller`); and
  `ForkController.total_budget_epoch` (or
  `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_EPOCH`) starts a fresh ledger for each
  period's total. The enrollment reports agents the caps can't price as
  `model_unpriced`.
- `SandboxBrokerClient.create(keep_free=n)` and
  `BrokeredSandboxCodingEnvironmentFactory(keep_free=n)` admit a create only
  if that many places stay free beside it; a refusal raises
  `SandboxPlacesKeptFreeError`, and a Cloud without the field raises
  `SandboxKeepFreeUnsupportedError`.
- `ModelProviderError.limit_refusal` keeps a refusing limit's scope, reset
  time, name and who can change it, on the error and its events.
- `cayu cloud organizations tool-guards` shows and sets an Organization's
  tool guards, exempts one tool of an Agent and dry-runs them; `cayu cloud
  deploy` and `deployment status` show a Release the guards couldn't check.
- `cayu cloud organizations telemetry show`, `enable` and `disable`.
- `cayu cloud sessions chains` and `chain-check` read the event-chain hashes
  Cayu Cloud recorded and check the Agent against them.
- `cayu cloud organizations limits set --run-max-steps N` (and
  `--remove-run-max-steps`) bounds the steps of one run of the
  Organization's Agents; `set` now sends only the ceilings it names.
  `cayu cloud settings list` shows Cayu Cloud's notes.
- `cayu cloud gateway timezone show` and `set`, and `cayu cloud limits set
  --key ID --lifetime-cap USD` for a key's first lifetime cap.
- `cayu cloud compass model-runs show|allow|off` and `cayu cloud compass
  probe plan|run|show`, with `--wait` to follow a probe job.

### Changed

- Tool-effect records carry the call's dispatch time, so the GitHub rerun
  reconciler settles a rerun a restart left unknown instead of answering
  `unsupported`.
- Keyed Cayu Gateway requests follow the Gateway's own retry verdict
  (`x-should-retry`, `retryable`), so errors it marks retryable, such as
  `admission_stale` and `capacity_exhausted`, are sent again under the same
  key. The OpenAI Responses, Chat Completions and Anthropic adapters treat a
  server's no-retry verdict as final.
- `RequireFinalTool` completes the turn with the model's answer when the
  session's tool ceiling leaves out every final tool.
- The flag maintenance pass resolves a flag only for an entry its own scope
  covers, and an incomplete pass still settles flags on deleted, edited and
  archived entries.
- Newly generated projects size context-overflow recovery from the model
  catalog instead of fixed 96,000 and 48,000 token figures; a model the
  catalog can't size gets a startup warning and no overflow recovery.
- `cayu cloud compound start` shows Cayu Cloud's own message for
  `sandbox_limit_below_mission`, which also covers a mission already open.
- `cayu cloud compass` and `reach list` explain a Compass paused because
  continuous improvement is off, and report `compass_paused` and
  `reach_paused` as stable codes.
- `cayu cloud init` names the project field, the slug rule and a name that
  works when it refuses a project name.
- A transcript search index built under another Python's Unicode database
  raises `SchemaError` naming both Unicode versions, and `cayu check` says how
  to move a disposable local store aside.
- The scaffold and Cloud docs say that Cayu Cloud sets a deployed Agent's
  memory evidence key and Gateway provider variables.
- The `cayu` command loads only the command being run, so `cayu --version`
  and `--help` answer in a fraction of a second instead of after importing
  the whole runtime.
- A person's confirmation of a knowledge entry leaves an acknowledged mark
  that outlasts a check's later confirmation and a reopened flag.

### Fixed

- A task handler interrupted for cancellation whose cleanup also failed no
  longer stops the worker.
- Resume checks a failover model's thinking support before admitting the
  turn.
- Manual tool outcome recovery and foreground subagent reattachment keep the
  Gateway call identity, so the parent continues.
- Receipt recovery keeps request-scoped loop policies.
- Closing an approval after its foreground child finished clears the child's
  state, so a later question completes.
- Completion replay accepts a directory created by a published
  file-to-directory change.
- Approving a call under a tighter model-step limit no longer rejects the
  steps already taken.
- A task dispatcher no longer logs another dispatcher's queued receipts, or
  one it can never settle, as an error on every pass.
- `cayu knowledge flags list|show|summary --postgres` opens the notice store
  read-only instead of failing.

## v0.25.0

Upgrade: Run `cayu storage migrate`: storage goes from revision 163 to 165,
both revisions additive, and the compatibility floor stays 161, so a deploy
can be rolled back to 0.24 by redeploying it. Server contract stays 94 and
app manifest schema stays 19. No CLI JSON `schema_version` changed;
`cayu version --json` is new at schema version 1. Generated projects that run their verified task
with `build_verified_task_worker` or `run_verified_tasks` must register its
handler instead (see Breaking changes).

### Breaking changes

- Generated projects no longer have `build_verified_task_worker` or
  `run_verified_tasks`: the ordinary task worker now runs tasks bound to a
  work contract. A project generated with them registers the handler in
  `register_verified_work` with
  `app.register_verified_task_handler(contract.contract_id, CitedReplyHandler(app))`,
  moves `CitedReplyHandler` beside it in `operations/completion.py`, and runs
  its tasks with any `run_task_worker` entry.
- `snowflake_execute` calls that carry an idempotency key append
  ` cayu.call:<digest>` to the statement's `QUERY_TAG`, after a space, so a
  restart can find the statement. A tool or dashboard that parses
  `QUERY_TAG` (for example as JSON) must strip that suffix. A tag with no room
  left under Snowflake's 2,000-character limit is sent unchanged. Each such
  call also reads the session's `QUERY_TAG` first, and fails before running
  if that read fails.
- `cayu session start` and `cayu session send` with `--application` on a Cayu
  Cloud Agent now sign in as the signed-in person through the Agent's Cloud
  sign-in instead of the shared operator login, so the session records that
  person. A person with the Agent's `member` role is refused
  (`role_forbidden`); only developers and admins start or continue sessions
  this way. Agents on their own sign-in, API keys and older Clouds keep the
  operator login, and the command says the session names no person. JSON
  output adds `signed_in_as` and `role`, and `subject` is what the Agent
  recorded.
- `cayu cloud connections bind` exits 3, not 0, when Cayu Cloud keeps the
  binding waiting for an admin's approval; `--json` prints the request with
  `"status": "pending_approval"` and `"bound": false`.
- `cayu cloud deploy` no longer stops with `release_not_selected` when the
  source was already built as a Release the Agent doesn't select: it selects
  and publishes that Release. The `release_not_selected` error `deploy` can
  still return no longer carries `commands.rollback`;
  `cayu cloud deployment wait --live` keeps it.
- `cayu serve` and `cayu worker` now log at the level `LOG_LEVEL` names, INFO
  when it is unset, unless the process configured logging itself. Logs grow by
  the application's INFO lines and one line per runtime event; use
  `LOG_LEVEL=warning` for the old output, or pass
  `CayuApp(enable_logging=False)` to drop only the event lines.
- A CLI command that prints JSON now writes one `{"cayu_notice": ...}` line to
  standard error, at most once a day, when a newer release is out. Standard
  output is unchanged; a script that treats any standard error output as a
  failure turns the check off with `CAYU_NO_VERSION_CHECK`. CI and JSONL
  output never get it.
- In `cayu cloud gateway models show --json`, `follows_catalog` now describes
  only the Organization's policy. An Agent that names no models of its own
  reports `follows_organization: true`.

### Added

- `MessageWindowContextPolicy(keep_first_user_message=True)` keeps the
  message that states the task when the window would drop it, and
  `max_messages=None` sizes the window from the run's `max_steps`, or sends
  the whole transcript when the run has none. Context policies read the step
  limit from `ContextRequest.max_steps`.
- `cayu.tools.SaveItemsTool` saves many items in one call: it checks each one,
  keeps the accepted ones through the caller's `keep`, and returns only the
  refused ones with their problems so the model resends just those.
- `ToolContext.max_terminal_payload_bytes` gives a tool the exact output bound
  the runtime enforces on the call, and `cayu.tools.fit_items` lists as many
  whole items as fit in it and counts the rest. `terminal_payload_limit` and
  `tool_result_payload_bytes` are public too.
- `CayuApp.application_stores` exposes the `ApplicationStores` the app was
  handed for its session store, so workers, routers and tools can call
  `knowledge_store_for` on the same database and pool. It is `None`
  otherwise.
- `CayuApp.register_verified_task_handler(contract_id, handler)` lets the
  ordinary task worker run tasks bound to that work contract, including
  taking over unfinished attempts. Tasks whose contract has no handler stay
  parked as before.
- `cayu new` projects with tasks include a task bound to a work contract whose
  deterministic verifier must accept the reply, with a test that shows a
  rejected reply going back to the agent with its gaps.
- Each stored session event carries a SHA-256 chain hash over the previous
  event's hash and its own content, in both stores. `cayu session
  verify-chain`, the stores' `verify_event_chain` and
  `GET /api/sessions/{session_id}/chain` name the first sequence where the
  chain breaks. `cayu session chain-head` and `chain-heads`, the stores'
  `read_event_chain_head` and `list_event_chain_heads`, and the matching
  routes read a session's latest hash and page through the sessions whose
  latest hash changed. Session exports name the chain hash they were taken at.
- Tools declare `untrusted_content_source`; Cayu's web, browser, GitHub and
  Slack reading tools do. `cayu check` warns with
  `UNTRUSTED_SOURCE_UNTAINTED` when such a tool can steer an external action
  that no taint policy protects, and its JSON lists the diagnostic codes it
  can report.
- An approval records the tool's declared effect, which policy asked for it,
  the matched taint labels and the calls whose results added them. The inbox
  API, `cayu inbox list` and `show`, and the Developer dashboard's approval
  card show them.
- `OpenTelemetryEventSink(meter_provider=...)` records counters for tool
  calls, approvals, policy blocks and limit refusals, plus the GenAI token and
  duration histograms. `OpenTelemetryEventSink.from_environment()` builds the
  sink with OTLP over HTTP from the standard `OTEL_*` variables, or returns
  `None` without an endpoint. The `otel` extra now includes the OTLP/HTTP
  exporter, and generated projects use it when a collector is configured.
- `cayu.providers.GatewayPrices` prices Cayu Gateway models from the
  Gateway's own model list, cached for a bounded time, and
  `PriceBook.with_fallback` adds one book's prices only where another has
  none. The long-running preset prices its spend cap this way for
  Gateway-routed agents.
- `github_comment` ends each comment with a hidden marker naming its call,
  and the GitHub merge, branch update, rerun and comment tools and
  `snowflake_execute` bring reconcilers, so a call a restart left unknown is
  settled from GitHub or Snowflake instead of waiting for a person.
  Reconcilers get the call's arguments in their context. The call's dispatch
  time is recorded from the next minor release, so 0.24 can still read the
  records this release writes; until then the rerun reconciler answers
  `unsupported` and leaves a lost rerun to a person.
- `cayu session rollover --application` rolls over a deployed Agent's
  session.
- `cayu version --json` reports the installed version and any newer release.
- `cayu cloud service quarantine --application AGENT --reason TEXT` asks Cayu
  Cloud to stop an Agent and refuse its connections, Gateway key, reach and
  sandboxes; `quarantine lift` restores them, and `service status` warns
  while a quarantine holds.
- `cayu cloud service pause --reason TEXT` records why an Agent is paused;
  `service health` shows the reason and who paused it.
- `cayu cloud connections requests`, `approve` and `decline` handle bindings
  waiting for an admin; `connections add --binding`, `connections binding`
  and `connectors personal --asker-binding` choose who may bind a connection.
- `cayu cloud admin connections checks` shows whether background connection
  checks keep up.
- `cayu cloud compound changes pull MISSION_ID CHANGE_ID` records a change a
  Compound mission kept as one commit on its own local branch, without
  touching the working tree. `cayu cloud deploy --acknowledge-dropped-change
  CHANGE_ID` deploys source that drops a promoted change on purpose, and the
  refusal names both commands.
- `cayu cloud deploy` from a git checkout sends the commit, branch, push
  remote URL without credentials and whether the upload has uncommitted
  changes, so Cayu Cloud can record them with the Release.
  `--no-git-provenance` leaves them out.
- `cayu cloud agent routes` lists an Agent's own routes, which a Cayu server
  now describes at `GET /api/project-routes`. `cayu cloud agent call` keeps
  the Agent sign-in between runs, and `--batch` sends many requests over one
  connection.
- `cayu cloud hosts` lists the hosts a proxy or sandbox allowlist needs for a
  Cloud login and Agent calls.
- `cayu cloud reach rotate` gives a grant between Agents a new token.
- `cayu cloud gateway models set --application AGENT --follow-catalog` lets
  an Agent follow its Organization's models.
- `cayu cloud login` signs in through the install's portal when Cayu Cloud
  offers it, as installs with their own identity provider do.

### Changed

- Every release can be rolled back to the previous minor release by
  redeploying it: the storage floor rises only to a revision that release
  shipped, and each release's upgrade summary names it.
- Storage revision 164 drops seven indexes on events, sessions and tasks that
  other indexes already cover, checking the database first so older schemas
  keep the ones they still need. Opening a store no longer requires three
  indexes that repeat a unique constraint.
- `cayu cloud compound status` names a mission root that keeps failing on
  standard error, and `compound watch` reports it and returns after five
  failed root turns in a row.
- A Cloud login that can't connect names the host and the kind of failure,
  and says to allow that host.
- `cayu cloud` shows the code and message of a Cayu Cloud refusal it doesn't
  know yet, instead of only the HTTP status.
- `cayu cloud connections remove` says when the provider still lists the app
  and links the page where the person removes it.
- The help for `organizations limits set` says what Cayu Cloud does above the
  ceiling, and Compass `verify` and `pass` on a disabled enrollment say so.

### Fixed

- Closing a session whose recorded provider is no longer registered now
  finishes it instead of failing; resuming it still refuses.
- `cayu eval runs list` and `cayu cloud eval runs list --on live` list every
  eval target's runs when no `--target-key` is given.
- The Gateway price-book lookup retries and bounds its waits like a Gateway
  model call, so one 502 or 503 no longer fails every waiting caller.
- Inbox cards keep an unsent answer, reason or edited arguments through a
  sign-in reload.
- The self-approval check finds approval types imported inside a function.
- The import check accepts classes built on inert standard-library bases such
  as `ast.NodeTransformer`.
- Image builds retry their source downloads within a bound.

## v0.24.3

Upgrade: No migration or configuration change is needed; scripts that pass
`--allow-model-runs` or `--fork-budget-usd` to `cayu cloud compass enroll`
must drop them (see Breaking changes). v0.24.2 and v0.24.1 were tagged but not
published; v0.24.3 carries everything listed under them below, so read both
when moving from v0.24.0. Storage stays at revision 163 with compatibility
floor 161, server contract stays 94 and app manifest schema stays 19. No CLI
JSON `schema_version` changed.

### Breaking changes

- `cayu cloud compass enroll` no longer takes `--allow-model-runs` or
  `--fork-budget-usd`: Cayu Cloud no longer lets an enrollment allow model
  runs, so a script that still passes either now exits 2 with
  `invalid_input` before sending anything. Drop the two options; a person
  starts a Compass fork that runs models. `compass show` keeps printing what
  Cloud answers.

### Added

- `cayu cloud organizations limits show` lists the install's limits and use,
  the Agents that count and the Organization's ceilings with who set them;
  `cayu cloud organizations limits set --compass-mission-budget-usd USD` (or
  `--remove-compass-mission-budget`) sets the ceiling on a Compass
  enrollment's mission budget. A Cayu Cloud without these routes gets a clear
  message.
- An Agent forwards the signed-in person's verified `X-Cayu-Identity` to Cayu
  Cloud's connection broker, unchanged, while that person's own request is
  served, so Cloud can bind a slot to the asking person's own connection. A
  session's tool run forwards it only for the person who started the session;
  workers, schedules, queued tasks and recovery never forward it, and it is
  never logged. Cloud's refusals for asker-bound calls are exported as
  `ASKER_REFUSALS` and reach the tool with Cloud's message.
- `cayu cloud connections` manages a person's own connections:
  `connect CONNECTOR --own`, `--own` on `list`, `authorize`, `activity` and
  `remove`, `bind SLOT --asker --connector CONNECTOR`, and
  `cayu cloud connectors personal CONNECTOR --on|--off`.

### Fixed

- A resource-journal contention test waited a fixed five seconds for a
  spawned process to take the journal lock, which a busy runner could exceed;
  it now waits while that process lives.

## v0.24.2

Upgrade: v0.24.1 was tagged but not published; v0.24.2 carries its changes,
listed under v0.24.1 below, so read both when moving from v0.24.0. No
migration or configuration change is needed. Storage stays at revision 163
with compatibility floor 161, server contract stays 94 and app manifest
schema stays 19. No CLI JSON `schema_version` changed.

### Breaking changes

None.

### Added

- `ApplicationStores.knowledge_store_for(scope)` builds a knowledge store
  bound to its own access scope in the application's database: in the same
  SQLite file, or on the shared PostgreSQL pool, so it adds no connections to
  `connection_budget`. Cayu enforces that scope on every call, and `close()`
  closes these stores too.

### Fixed

- Projects generated by `cayu new` before 0.24.0 import the removed
  `cayu.model_policy` and fail to start on 0.24.0 and later with `No module
  named 'cayu.model_policy'`. Delete the generated wiring: in `app.py`, the
  line `from cayu.model_policy import configured_model_policy` and the
  `model_policy=configured_model_policy(...)` argument to `CayuApp(...)`; in
  `configuration/storage.py`, the line `from cayu.model_policy import
  model_policy_enabled`, the `and not model_policy_enabled()` line in
  `build_stores` and the `model_policy=model_policy_enabled(),` argument to
  `open_application_stores(...)`. `cayu check` now reports these imports as
  `SCAFFOLD_IMPORT_REMOVED`, and `cayu serve` and `cayu worker` name the step
  when they hit one.
- Deleting a session (`delete_session` with recursive children) while
  `delete_sessions` erases the same tree as a set no longer fails with
  `Session not found`: a session the other erase already deleted counts as
  gone. A root whose descendants change while they are being listed is
  refused with a message to delete it again, instead of being deleted with a
  descendant left unchecked.
- A data move whose final check raises is left continuable: its report is
  marked complete only after the check passes, and continuing it repeats only
  the last page and the check.
- Recovery keeps a parent session whose foreground child is waiting on a
  scheduled wake, instead of abandoning the parent and failing it before the
  child wakes.
- Concurrent `GatewayProvider.price_book()` calls share one lookup per
  Gateway URL and key instead of each fetching the price book. A failed
  lookup reaches every caller waiting on it and is not kept, and one caller
  cancelling does not cancel the lookup for the others.

## v0.24.1

Upgrade: No migration or configuration change is needed; v0.24.0 processes can
share a store with v0.24.1. Storage stays at revision 163 with compatibility
floor 161, server contract stays 94 and app manifest schema stays 19. No CLI
JSON `schema_version` changed.

### Breaking changes

None.

### Added

- `cayu session start --application NAME` (or `--server-url URL`) starts a
  session on a deployed Agent, and the new `cayu session send SESSION_ID
  --message TEXT` continues one. Both follow the run until it ends and print
  its outcome and the agent's reply; `completed` and `waiting` exit 0,
  `failed` and `interrupted` exit 1 and a timeout exits 124. Both are safe to
  retry: a repeated start with the same `--session-id` can't open a second
  session, and `send --operation-id` sends only once.
- `cayu cloud reach list` shows which Agents of an Organization may reach
  which, with the command that ends each grant, and `cayu cloud reach end
  --application AGENT` removes an Agent's fork controller. A Cayu Cloud
  without the list route gets a clear message.
- `cayu cloud database` works with an Agent's database through Cayu Cloud,
  with no database credential on the machine: `snapshot`, `snapshots` and
  `delete-snapshot` keep copies; `dump --output FILE` streams only the
  database out of a snapshot (`--include-files` writes the whole archive);
  `restore --snapshot ID` restores one after Cloud takes a safety snapshot,
  and `--stop` stops the Agent first and starts it again afterwards; `query`
  runs one recorded read-only statement, and `query --write --yes-write` a
  recorded break-glass write; `statements` lists the record. A Cayu Cloud
  without these routes gets a clear message.

### Fixed

- A Cayu Cloud manifest may declare `capabilities = []`, so an Agent that
  calls no model no longer has to declare one. The field is still required
  and must be an array.
- A session whose model request is over the 16 MiB durable document limit
  resumes instead of failing with `json_value_too_large`; only the request
  fingerprint's hash is kept, and the digest is unchanged.
- Session lists are faster: the validated-row cache holds 1,024 entries and
  PostgreSQL session rows use it, and a message's content is validated once
  as it passes through model fields. A third-party `SessionStore` or context
  policy that mutates a validated message in place must rebuild it before
  storing it, as the built-in stores do.
- Session closure erases of different sessions run at the same time instead
  of one per application at a time; erases of the same session still take
  turns.
- Deleting sessions by query (`delete_sessions`) erases finished session
  trees as a set: each tree is checked and claimed once, and every record
  class is read, guarded and deleted for the whole set in a few statements in
  bounded transactions, instead of one closure per session. A tree the set
  path doesn't take still goes through the per-session closure. Stores declare
  support with `supports_session_closure_sets`; a custom store without it
  keeps the per-session path.

## v0.24.0

Upgrade: Run `cayu storage migrate` before using a notice store; v0.23.x
processes can keep sharing a migrated store. Check the breaking changes before
upgrading: execution-profile fingerprints change once, so sessions paused under
v0.23.x need an execution-profile adoption or a new session; Claude providers
send larger output caps; provider calls wait longer by default; a run that
stops at its output token limit now fails; and the Gateway model policy reader
is removed. Storage advances from revision 162 to 163 (additive); the
compatibility floor stays 161, server contract stays 94 and app manifest
schema stays 19. No CLI JSON `schema_version` changed.

### Breaking changes

- Execution profiles no longer hash settings that only decide how long or how
  often something runs: provider timeouts and stream deadlines, credential
  sources, the Gateway's URL, compactor retry policies, environment lifecycle
  deadlines, checkpoint caps and runner host paths. Tool timeouts count only
  when they differ from the default. The `provider_adapter`,
  `context_compaction`, `execution_environment` and `tool_implementations`
  fingerprints change once, with no adoption shim. The execution environment
  also pins a `LocalArtifactStore`'s declared `store_id` instead of its path
  and inode, so processes and deploys that keep the store in different
  directories agree. Sessions and pending approvals paused under v0.23.x,
  including those with automatic recall or a `LocalArtifactStore`, need an
  execution-profile adoption or a new session. A context view with retained
  resources from a turn completed before the upgrade can't be published
  again; start a new turn. After that, changing those settings no longer
  blocks a resume.
- `ModelPolicyController`, `CayuApp(model_policy=...)`,
  `CAYU_MODEL_POLICY_CONFIG`, `cayu.model_policy`,
  `open_application_stores(model_policy=...)` and the
  `CayuApp.start_model_policy`, `stop_model_policy` and `model_policy_lifespan`
  methods are removed; model slots bound in Cayu Cloud choose an agent's
  model. Generated projects no longer wire the policy reader. The shutdown
  step that stops Cayu Cloud pollers is now `cloud_workers`, so
  `app.shutdown_outcome.step("model_policy")` becomes
  `step("cloud_workers")`. Sessions that recorded a policy selection still
  read and replay.
- Provider HTTP calls default to a 600-second timeout (was 60) with a
  5-second connect timeout, following the official Anthropic and OpenAI SDKs,
  and a silent stream socket ends after 600 seconds (was 300). The protocol
  idle, semantic progress and absolute stream clocks and
  `max_concurrent_streams` are unset by default (were 300, 300 and 600
  seconds and 1,000 streams), so a slow call waits longer instead of failing.
  `DEFAULT_MAX_CONCURRENT_PROVIDER_STREAMS`,
  `DEFAULT_PROTOCOL_IDLE_TIMEOUT_SECONDS`,
  `DEFAULT_SEMANTIC_PROGRESS_TIMEOUT_SECONDS` and
  `DEFAULT_ABSOLUTE_STREAM_TIMEOUT_SECONDS` are removed. To keep a bound, set
  `timeout_s` or `ProviderStreamDeadlines(...)` on the provider, or an
  `execution_deadline` on the run.
- `AnthropicProvider`, `VertexProvider` and `BedrockProvider` built without
  `max_tokens` now send the model's catalogued output ceiling (32,000 for a
  Claude model the catalog doesn't know) instead of 4,096 tokens, so long
  answers are no longer cut off and can cost more. Pass `max_tokens=4096` to
  keep the old cap.
- A model step that stops at its output token limit without tool calls now
  fails the run with failure code `model_output_limit` instead of completing
  with the cut-off text. A before-stop policy can return
  `BeforeStopDecision.accept_truncated(...)` to keep the old result, or
  `continue_with(...)` to continue the turn. Structured output cut off at the
  limit fails at once instead of being repaired under the same limit.
- Each model step's request is held to the output tokens its budget
  reservations fund: a larger or missing cap is lowered, and a request that
  can't be held, such as an Anthropic thinking budget at or above that figure,
  fails before anything is reserved.
- Automatic recall has no deadlines by default: `source_timeout_seconds`,
  `overall_timeout_seconds` and every `semantic_timeout_seconds` default to
  `None`, so recall is bounded only by the run's `execution_deadline` unless a
  value is set. A set overall timeout keeps the sources that finished. Recall's
  execution-profile identity no longer covers its timeouts or
  `max_parallel_sources`, so a session paused under v0.23.x with automatic
  recall needs an execution-profile adoption to resume, or a new session.
- Approving a paused tool call no longer refuses when only settings the call
  never reads changed (context selection, recall, compaction, the system
  projection, and the provider unless the tool uses auxiliary inference). The
  call runs under its recorded profile, then the whole profile is compared
  before the model continues, and a change there fails the session instead of
  leaving the approval pending.
- `CheckpointCompactionContextPolicy(enforce_recent_context_target=False)` now
  keeps compacting toward its target within `max_compaction_passes`. Its
  identity changes, so sessions started under it need an adoption to resume.
- A task series row written by this release (with a retry policy or a
  missed-occurrence count) is refused by v0.23.x workers, so rolling back
  workers that share a task store needs care.
- `cayu cloud connections add`, `check`, `rotate` and sign-ins exit 2 when
  Cayu Cloud leaves the connection in error (they exited 0), and
  `cayu cloud compass pass --wait` and `verify --wait` exit 2 with
  `compass_job_failed` when a job failed.
- `cayu cloud gateway models show --json` now gives in `allowed_models` only
  the models the policies list, which is empty for an Organization that
  follows the install's catalog. Scripts that read what a scope may use should
  read the new `admitted_models`.
- `cayu cloud deploy` never uploads `.cayu/`, and outside a Git repository it
  now honours `.gitignore` files when Git is installed. A nested Git
  repository is left out there too.

### Changes

Runs and providers:

- `RunOutcome.failure` carries a failed run's error type, failure
  classification and the provider's name, status code, error code and retry
  facts; `RunOutcome.finish_reason` gives the last step's finish reason.
- Run ceilings cap every run's steps and limits, explicit values included:
  `RunDefaults.ceiling` and the managed settings `config.run.ceiling.*`.
  `budget.ceiling.app-day` and `budget.ceiling.app-month` add application USD
  limits whether or not the code declares a budget.
- `GatewayProvider` has a portable execution-profile identity, so its sessions
  resume after a worker restart. Sessions saved with the old process-local
  identity are adopted once on upgrade when nothing else changed and no
  `ExecutionProfilePolicy` is configured.
- `GatewayProvider` sends an `Idempotency-Key` derived from the model step and
  request body, and retries rate limits, Gateway unavailability, upstream
  overload and keyed requests that got no answer, never after content started.
  A step resumed after a crash whose request already ran fails with
  `response_unavailable` instead of being charged twice.
- `ChatCompletionsProvider` sends the cache affinity key as `prompt_cache_key`
  to OpenAI's API by default; `prompt_cache_key=True` turns it on for other
  endpoints and for `GatewayProvider`.
- Chat Completions keeps the complete tool calls of a step cut off at the
  output limit and drops only the cut one.
- Slow stores no longer fail sessions: a tool result's artifact write,
  compaction's event-store writes and dispatch's wait for a runner renewal
  have no deadline of their own until the run is cancelled, and explicit
  compaction waits at most its claim lease.
- Model provider HTTP clients no longer cap connections below stream
  admission, and a pool timeout says the request was never sent. Each Bedrock
  stream reads on its own thread, so concurrent streams no longer wait on the
  default executor.

Context and knowledge:

- `AdaptiveCompactionContextPolicy` decides when to compact from the active
  model's context window and output limit in the model catalog.
- `PlanTool` (`update_plan`), `PlanContextPolicy` and `RequirePlanDone` let an
  agent keep a plan, see its open steps on every request and not finish while
  steps are open.
- `CayuApp.roll_over_session` and `cayu session rollover` start a fresh
  successor from a completed session's compaction summary. When the summary
  would not fit the successor's model, the source is compacted first, and
  the rollover is refused, naming the bound, when even that can't make it fit.
- `register_agent(knowledge_scope=AgentKnowledgeScope(...))` narrows what an
  agent's knowledge tools and recall read and write; child sessions and forks
  keep their coordinator's scope.
- `cayu knowledge prune` and `StorageRetentionPolicy.knowledge` remove expired
  knowledge entries.
- `cayu.knowledge.flags` records that a knowledge revision may be out of date,
  as an inbox notice.
- A tool result projection policy can decline a call (`applies_to`), and
  `ArtifactExternalizingToolResultPolicy(keep_inline_without_artifact_store=True)`
  leaves results inline where there is no artifact store.

Sessions, tasks and inbox:

- Inbox notices: `CayuApp(notice_store=...)` with `raise_notice`,
  `resolve_notice` and `acknowledge_notice`, SQLite and PostgreSQL notice
  stores, the inbox kind `notice`, `cayu inbox acknowledge` and dashboard
  notice cards. The attention handoff sends open notices to receivers that ask
  for them.
- `compare_session_forks`, `cayu session forks` and
  `POST /api/sessions/{session_id}/forks` compare a session's forks: status,
  usage, cost, workspace changes and verifier decisions.
- A fork can run on an isolated workspace branch
  (`ForkSessionRequest.workspace`), and `cayu session workspace list`,
  `changes`, `publish` and `discard` manage fork branches.
- Task series take a `retry_policy` their occurrences copy and record the
  occurrences skipped after an outage (`missed_occurrences`,
  `last_missed_at`).
- A tool can carry its own effect reconciler (`Tool.tool_effect_reconciler`).
  The Slack post tool ships one that finds a post whose outcome a restart left
  unknown.
- `cayu check` warns about asyncio timeouts around runs, `allow_unpriced=True`
  and approvals a worker resolves itself, and `cayu guide authoring` lists the
  part to use for each kind of durable work.

Sandboxes and egress:

- Lambda MicroVM and Kubernetes sandboxes end a command that would exhaust
  memory or processes and keep the sandbox running. `ExecResult.ended_by` says
  why, for Cayu Cloud's brokered sandboxes too.
- Sidecar runners keep the end of a long command's output with
  `exec(output_tail=True)`.
- `CloudAgentBrokerEgressAdapter` runs the egress broker behind Cayu Cloud's
  sandbox proxy for `network_access="brokered_egress"`. Its listener serves up
  to the tunnel limit Cayu Cloud publishes for a ready sandbox (above the
  default of 64, up to 512), and `AgentBrokerEntryRefusedError.code` carries
  Cloud's refusal reason.

Generated projects:

- New projects' agents use `AdaptiveCompactionContextPolicy` for models the
  catalog lists (and warn and keep whole history for others), keep large tool
  results as artifacts the model reads with `read_file`, register a
  context-overflow policy with checkpoint compaction,
  give service operations an hour, run four timers at once, read CI runners
  from a `CI_RUNNER` variable and install uv 0.13.10 in CI (older uv bundles a
  compromised certificate authority).
- The organizations app's conversation page no longer shows a streamed reply
  twice.

Cayu Cloud:

- `cayu cloud agent call` calls an Agent's own routes as the signed-in person.
- `cayu cloud admin gateway usage` reports a month's Gateway usage for the
  whole install, and `cayu cloud admin gateway policy` manages an
  Organization's Gateway model policy.
- `cayu cloud gateway models set --follow-catalog` lets an Organization's
  Gateway models follow the install's catalog.
- `cayu cloud features list`, `show`, `enable` and `disable` read and switch
  an Organization's built-in features.
- `cayu cloud models list` shows each model's token bounds and marks Agents on
  their own provider as not gated.
- `cayu cloud eval runs show` explains incomplete cases, the failed provider
  call and spend. Eval trials record identifiers of a provider failure; its
  message is published only when the evidence policy sets
  `include_provider_error_text`.
- `cayu cloud compass` and `compound` commands wait and resend reads and keyed
  writes while Compass or Compound starts.
- Device-code sign-ins print their code, and `cayu cloud deploy` prints the
  compressed upload size.
- When a person's proxy sign-in lapses, the server answers with its own
  sign-in challenge instead of the operator login's Basic prompt. The
  generated web app, the Developer dashboard and `client.js` reload the page
  once on a 401 marked `X-Cayu-Sign-In: required`; `connect({ renewSignIn:
  false })` turns that off.
- The bundled model catalog and price book refresh their provenance, add
  Google's `gemini-4-neon` and Gemini 4 Argon's prices from December 1, 2026,
  lower Gemini 3.5 Flash-Lite's batch cache-read price to $0.015 per million
  tokens, and drop the deprecated `anthropic/claude-fable-5`; a budget that
  prices it needs its own price. The catalog check accepts Google's Gemini
  docs on aistudio.google.com.

### Fixes

- The lockfile moves wcmatch to 11.2 and bracex to 3.2.4 for
  GHSA-53pm-wgxf-c6qf, a regular-expression denial of service reachable only
  through the E2B extra.
- Recovered task continuations count in active-handler metrics.
- Receipt reconciliation keeps a Gateway call's model-facing attribution, so
  reconciled calls continue.
- An approval retried after an upgrade is refused while its round holds an
  unresolved external effect, so the version that prepared the effect can
  still reconcile it.
- The Docker egress fence reads process names with spaces or parentheses and
  no longer skips a zombie leader whose threads still run.
- A limit that closes an approval round releases its publication capacity.
- A parallel tool cancelled on its own, while its siblings succeed, keeps its
  runner cleanup receipts in its result, and after-tool hooks see the failures
  synthesized for abnormal ends in parallel rounds.
- Recovery settles a session left running after an approved call's round
  closed when the new build's profile refuses the model step: it fails the
  task and session once instead of leaving it running.

## v0.23.0

Upgrade: Run `cayu storage migrate` before starting this release's workers or
servers. Storage advances from revision 159 to 162 and the compatibility floor
from 146 to 161, so a v0.22.x binary can't open a migrated store: upgrade every
process that shares a store together. Server contract advances from 92 to 94;
upgrade independently deployed clients and dashboards to the matching contract.
App manifest schema stays 19. The bundled dashboard and parts package already
match.

### Breaking changes

- Storage revision 161 adds recurring task series and is breaking: every writer
  that ends an occurrence must queue the next one in the same transaction, which
  older binaries don't. The compatibility floor is 161, so v0.22.x refuses a
  migrated store. Revisions 160 (task progress) and 162 (tool-call
  preauthorizations) are additive.
- Server contract 93 reports whether a server hosts tool authorization grants
  (`capabilities.surfaces.tool_authorization_grants`), and contract 94 adds
  `GET /api/knowledge/pending/clusters`. Regenerate OpenAPI clients and rebuild
  independently deployed dashboards and applications against the matching
  contract. Older contract-bound dashboards must not be used with the new
  server.
- `cayu cloud --organization ORG` (and `CAYU_CLOUD_ORGANIZATION`) now acts in
  that Organization for the one command, instead of refusing a command whose
  login acts in another. The saved login is left as it was.
- `open_cloud_agent_readers` signs in and finds the Agent when opened; an Agent
  that is stopped or serves no address now fails on the first read instead.

### Changes

Tasks:

- Recurring task series: cron or interval rules in a time zone, deterministic
  occurrence ids, pause and resume, kept in the task store and advanced in the
  transaction that ends an occurrence. `cayu task series` and agent API routes
  list, show, pause, resume and delete them.
- Scheduled tasks can be restartable after worker loss; a restart keeps the
  occurrence it was admitted to.
- Task steps can be claimed before an effect and settled with a probe on a
  later run, for calls to systems without idempotency keys.
- An outbox row written in the application's own transaction queues a task
  once that transaction commits.
- `create_task_once` takes a function that chooses task IDs.
- `TaskQuery` takes `labels`; `cancel_tasks` cancels every match and waits for
  them to settle. The task API and the CLI serve both.
- A task progress store keeps done, total and counts by outcome; the task API,
  `cayu task show` and the Cloud activity contract read it.
- Applications can hear of a restartable task cancelled at its restart cap.
- A retry attempt lost with its worker can be settled as a retryable failure.
- On Cayu Cloud the task worker settles fenced tasks of workers Cloud recorded
  as stopped, and the Agent's server lists and settles them from the CLI.

Tools and approvals:

- `cayu serve` can host tool authorization grants
  (`app.host_tool_authorization_grants`). `cayu inbox approve --remember`
  makes a grant, `cayu grants` lists, shows and revokes them, and
  `cayu new --with remembered-approvals` generates the wiring.
- A person can preauthorize one exact tool call for a task. It's kept in
  SQLite and PostgreSQL, used at most once and never over a denial, and issued
  through `cayu preauthorizations` or the HTTP routes `cayu serve` mounts.
- A custom tool policy can name the tools whose decision it owns
  (`application_owned_tools`).
- A tool can run another agent on a file through its `ToolContext`.
- `run_isolated` and `open_isolated_runner` run one fixed command on files in
  a network-disabled runner.
- Provider stream capacity failures and oversized tool output carry stable
  codes.

Knowledge:

- `remember_knowledge(same_as=<id>)` records the calling session as another
  source of an existing entry instead of writing a near-identical one.
- A swappable knowledge similarity part, `LexicalKnowledgeSimilarity` by
  default, and a read-only `find_knowledge` tool that returns titles, statuses
  and source counts, never an unreviewed proposal's text.
- `cayu knowledge list --status pending --group` groups the review queue by
  similarity and orders it by corroboration; `cayu knowledge drop-duplicates`
  drops a group in one step.

Applications and data:

- Data moves copy and reshape application records with paging, idempotent
  steps, a dry run and resume from a recorded run. `cayu cloud data-move` runs
  a deployed Agent's declared moves.
- A migrated scratch PostgreSQL database for tests and evals, as a library
  part, a generated fixture and a command.
- Large multipart uploads and streamed artifact downloads for app routes.
- App routes map application exceptions to API errors; generated routers use
  it by default.
- The generated app runs app-database work off the event loop and adds
  row-creation locks.
- `EventQuery` takes `task_id` and `labels`; `delete_sessions` deletes every
  session a query matches.
- `canonical_durable_json_bytes` is public from `cayu.storage`.
- A scaffold can declare capabilities it uses without model tools
  (`runtime_only`). `cayu check` accepts common SQLAlchemy model forms, skips
  imports under `TYPE_CHECKING` and accepts pure builtins over plain data at
  import.
- The generated conversation page reads a conversation again after it waits
  for a person.

Cayu Cloud:

- `cayu.storage.agent_health` sums up another Agent's tasks, inbox and service,
  and `cayu cloud service health` prints it. The readers use Cloud's forwarding
  route, so a `read`-scoped key is enough where Cloud offers it.
- An Agent can read its Organization's People directory with its own
  credential.
- `cayu cloud deploy OWNER/NAME` deploys from a repository through a GitHub App
  connection, and `cayu cloud deploy --paused` starts a release paused.
- New command groups: `cayu cloud gateway`, `compound`, `inbox`,
  `ai-connections`, `team`, `console`, `compass grants`, and more under
  `cayu cloud admin`. `cayu cloud schedule runs` and
  `schedule run --wait-for` follow schedule runs.
- `cayu cloud applications archive` asks before archiving when run by hand.
- The Cayu Cloud sign-in docs point webhook paths to the `[webhooks]` table.
- The bundled model catalog and price book add OpenAI's `gpt-6.2-astra` and
  `gpt-6.2-sol`, and refresh model and price provenance.

### Fixes

- Registered secrets that Python quotes or escapes in exception messages are
  redacted from tool results.
- A fresh governed continuation no longer replays the previous interaction's
  structured output during recovery.
- Every task store reports the expiry of scheduled tasks waiting on
  dependencies or their group in its next wakeup.
- Broker clients a coding backend creates are closed once every workspace
  factory sharing them has shut down.
- A run or budget limit reached during a structured-output submission ends the
  run interrupted at the limit instead of failing the session.
- Local artifacts publish on filesystems that refuse `RENAME_NOREPLACE`.
- Bulk session deletion keeps a refused match's descendants on later pages.
- With a human-review policy, the grant approve route takes a review reference.
- Opening the project Evals store says why it failed.

## v0.22.0

Upgrade: No database migration is needed. Storage revision stays 159 and the
compatibility floor stays 146, so `cayu storage migrate` has nothing to apply
from v0.21.1. Server contract advances from 91 to 92 and app manifest schema
from 18 to 19; upgrade independently deployed clients and dashboards to the
matching contract, and record persisted manifests again before an older Cayu
reads them. The bundled dashboard and parts package already match. Upgrade
workers before or together with code that creates labelled tasks outside a
session. Scripts that read `cayu cloud connections bound` need `--json`, and
scripts that run `cayu cloud connections add` or `authorize` for a sign-in
connector without a person at the browser need `--no-wait`.

### Breaking changes

- App manifests are schema 19, which adds `connection_slots`. Schema 18
  manifests still parse, but a release before this one can't read a schema 19
  manifest, and the generator plan schema is 19.
- Server contract 92 adds `POST /api/knowledge`. Regenerate OpenAPI clients and
  rebuild independently deployed dashboards and applications against the
  matching contract. Older contract-bound dashboards must not be used with the
  new server.
- `cayu cloud connections bound` prints a table of the bound slots and the
  declared slots nobody bound. `--json` prints the previous output.
- `cayu cloud connections add` and `authorize` for a connector that signs in,
  such as Slack, now wait (up to `--wait-seconds`, 600 by default) while the
  person approves in the browser, and finish the sign-in themselves. `--no-wait`
  keeps the previous behavior of printing the approval link.
- A child session of a labelled parent carries the parent's labels unless it
  sets its own, and a child run naming another value for a key the app's
  knowledge scope pins (`session_label_keys`) is refused with
  `ResourceAccessDenied`. A durable subagent refused this way returns a
  `submission_failed` tool result and no child is created. This closes a gap in
  organization isolation: a durable subagent or a child resumed later by a
  worker read knowledge without its parent's pins.
- Tasks created outside a session's member binding keep the labels they run
  as: those of their parent task, then of the running session, then
  `TaskCreate.labels`, and conflicting labels are refused. The worker runs
  them pinned to those labels, and a session they start carries them. An older
  worker refuses such a task, so upgrade workers first. An unbound event task
  created inside a labelled session gets a different event key than before.
  This is a fix for the same organization isolation gap.

### Deprecations

- `ModelPolicyController`, `CayuApp(model_policy=...)` and
  `CAYU_MODEL_POLICY_CONFIG` are still deprecated and may be removed in the next
  minor release. Bind model slots in Cayu Cloud instead.

### Changes

- Connector toolkits declare the connection slots their tools call, with the
  connectors and scopes they need, and `CayuApp.require_connection(slot, ...)`
  declares any other slot, so Cayu Cloud offers them when someone binds the
  Agent's connections. An application without toolkits or declarations
  registers as before.
- `cayu.connections.tools("<toolset>")` gives an Agent the tools of any Cayu
  Cloud connector package, read from Cayu Cloud's `cayu.connector-tools/v1`
  API, so a new connector or a fix to its tools needs no Cayu release. Write
  tools are offered only with `writes=True` and need approval through the new
  `Tool.approval_reason`. `cayu cloud connectors tools TOOLSET` lists and saves
  a toolset, and `cayu cloud connections run-tool` runs one tool on an Agent's
  slot. `CAYU_CONNECTOR_TOOLS=snapshot` pins tests to a saved catalog. These
  are provisional.
- Host filesystem isolation accepts Cayu Cloud's `own_kernel` guarantee
  (guarantees version 3), so a trusted coding agent, such as the one
  `cayu new --preset coding` generates, runs in a gVisor sandbox. Untrusted
  code still needs a virtual machine, and version 2 records behave as before.
- `cayu cloud sandboxes logs [SANDBOX_ID] --application APP` reads the sandbox
  broker's own lines (egress refusals, failed preflights, sandboxes that became
  ready, failed or were destroyed) for one sandbox or an Agent, with filters,
  cursors, `--follow` and `--json`.
- `cayu cloud connections add` and `authorize` also finish sign-ins that Cayu
  Cloud completes by polling: the command opens the approval link and asks
  Cayu Cloud until the connection is connected. `--no-wait` refuses such a
  connector. A Cayu Cloud that doesn't offer this keeps the loopback sign-in.
- `cayu cloud connections activity NAME` lists the recent calls Agents made
  through a connection, with paging. `cayu cloud connections repositories NAME`
  lists the repositories a GitHub App connection reaches, and
  `connections bind` shows Cayu Cloud's repository refusals.
- `cayu cloud connections add` and `rotate` take any field Cayu Cloud describes
  as not secret as a plain `--credential FIELD=VALUE`, and name the connector's
  fields when one isn't recognised. Secret and multi-line fields still come
  from files.
- `cayu knowledge add` (and `POST /api/knowledge`) adds a knowledge entry
  through the running server's knowledge scope, active by default or for
  someone else's review with `--pending`.
- `cayu cloud eval run --max-run-cost AMOUNT` caps an isolated run's model
  spend in USD, held at Cayu Cloud's Gateway. It needs a Cayu Cloud that
  supports the cap.
- `cayu storage migrate --backup-managed` accepts
  `pitr:<provider>:<RFC 3339 UTC timestamp>`, so a platform such as Cloud SQL or
  Azure Database for PostgreSQL can cite its point-in-time recovery in the
  migration receipt.
- The package ships a Cayu Cloud skill for Claude Code and Codex. `cayu guide
  cloud` prints it, and `cayu guide --plugin-dir` prints the plugin marketplace
  directory to install it from.
- A `cayu cloud login` to production also writes an unselected context file,
  reported as `context_file`, so `--context PATH` can name production.
- Add `KubernetesSandboxEgressAdapter`, the `KubernetesSandboxAllocator`
  protocol and `PodNetworkProxyExposure` for virtual egress in Kubernetes
  sandbox pods. `TransparentEgressProxyServer.restrict_peer` treats
  IPv4-mapped peers as IPv4.
- The Kubernetes-mode command sidecar no longer needs `nsenter` or `env` in the
  agent image, and commands get a working directory on alpine images. A
  command killed by a signal reports that signal.
- Security: the bundled and editable dashboard and the web app `cayu new`
  writes use Vite+ 1.6.0 instead of the 1.0.0-rc.1 release candidate, which
  fixes published advisories against the development and test server. An
  existing generated web app can take `web/package.json` and
  `web/package-lock.json` from a freshly generated project.
- Security: OpenTelemetry API and SDK require 1.45.2. Earlier versions parse a
  `traceparent` header in quadratic time.
- Refresh bundled model catalog and price provenance.

### Fixes

- A pending approval whose execution profile was adopted during a runtime
  upgrade no longer gets stranded when a storage failure hits before dispatch.
- Approval continuations rebase adopted run-budget limits instead of
  interrupting before the approved tool runs.
- When a limit closes an approval round during recovery, results that were
  already staged are published instead of being reported as skipped.
- A non-external tool that cancels itself in a deferred parallel round gets a
  tool error instead of failing the whole round.
- Resume checks native structured-output support for every failover
  candidate, as a first run does.
- Automatic-recall anchors survive the finishing step before a run limit.
- The dispatch worker keeps running when reading the next schedule wake time
  fails, such as on a locked SQLite database.
- Concurrent reclaimers no longer deadlock on retry-key locks.
- A running orchestrator without a workspace binding can own the shared
  allocation scope of its subagents, and the allocation is recorded for
  recovery.
- Durable local workspace branches with the same name in two sessions no
  longer collide; a failed binding claim release leaves later releases
  retryable; and a rollback racing a private write reports a journal conflict.

## v0.21.1

Upgrade: v0.21.0 was tagged but never published to PyPI, so upgrade from
v0.20.0 straight to v0.21.1 and follow the v0.21.0 instructions below. The
package is the same as v0.21.0 apart from its version; no additional storage or
manifest migration is required.

### Breaking changes

None.

### Fixes

- Install ripgrep in the PostgreSQL 18 test job, which generates a coding
  project whose preflight needs `rg`. On stock runners the job failed, which
  held back the v0.21.0 publication.

## v0.21.0

Upgrade: Stop workers and servers that open the database, take a restorable
backup, and run `cayu storage migrate` before restarting. Storage revision
advances from 157 to 159 with two additive index revisions, which PostgreSQL
builds concurrently. The compatibility floor stays 146, server contract stays
91 and app manifest schema stays 18, so no breaking-revision acknowledgement is
needed from v0.20.0. Clients that read `total_count` from `GET /api/sessions`
must now ask for it with `include=total`. Scripts that run
`cayu cloud eval run` or `cayu cloud eval runs list` against the live Agent
need `--on live`. Ejected dashboards upgraded to this release build with Vite+
and need Node.js 22.18+, 24.11+ or 26+.

### Breaking changes

- `GET /api/sessions` returns `total_count` only when the request includes
  `include=total`. It used to be returned for every unfiltered list and cost a
  full count on each request. `cayu session list` asks for it.
- `RunRequest` and `ForkSessionRequest` refuse the metadata keys
  `cayu:tool_policy_reauthorization` and `cayu:approved_arguments_reauthorization`,
  and tool policies no longer see them when a caller sets them anywhere else.
  Only the runtime sets them now. This is a security fix: a caller could make a
  fresh tool call look like one a policy or a person had already approved.
- The bundled and editable dashboard and the web app `cayu new` writes build,
  lint, format and test with Vite+ (`vite-plus` 1.0.0-rc.1, a release candidate
  pinned exactly) instead of Biome and plain Vite. `biome.json` is gone, lint
  and format settings live in `vite.config.ts`, and Node.js 22.18+, 24.11+ or
  26+ is required. An existing generated web app can keep Biome. To switch,
  copy `web/package.json`, `web/package-lock.json`, `web/vite.config.ts`,
  `web/tsconfig.base.json` and `web/scripts/check-build.mjs` from a freshly
  generated project, delete `web/biome.json`, and rebuild `web/static`.
- `cayu cloud eval run` runs the suite in an isolated environment by default
  (`--on isolated`), against the Agent's selected Release, instead of on the
  live Agent and its stores. `cayu cloud eval runs list` lists isolated runs by
  default. Add `--on live` to keep the old behavior; it now warns that the run
  writes into the live Agent's stores. The isolated default needs a Cayu Cloud
  whose evaluation service runs corpus suites; an older one refuses with
  `isolated_runs_unavailable` and names `--on live`.

### Deprecations

- `ModelPolicyController`, `CayuApp(model_policy=...)` and
  `CAYU_MODEL_POLICY_CONFIG` are still deprecated and may be removed in the next
  minor release. Bind model slots in Cayu Cloud instead.

### Changes

- `cayu new` gives the agent, coding and long-running presets a web app for the
  Agent's team, served at `/` with the Developer dashboard at `/cayu/`. The
  agent preset's app has a Conversations area. Leave it out with
  `--without web-app`. The service preset has no web app.
- Add the `organizations` capability: people from separate organizations share
  one deployment and see only their organization's data. The b2b preset is the
  web app plus organizations, and the agent preset accepts
  `--with organizations`. b2b projects no longer get knowledge or memory stubs.
- Add `cayu.memberships`, the membership store and access policy that
  organizations projects used to carry as copies, and `cayu memberships list`,
  `add` and `remove`. New organizations projects import it. `cayu check` notes
  an unedited copy in an older project (`MEMBERSHIPS_GENERATED_COPY`); the b2b
  guide says how to move. No database migration is needed. Memberships have
  organizations, members and roles; departments are left to the application.
- Scope knowledge and memory by organization with
  `KnowledgeAccessScope(session_label_keys=("organization",))` and
  `MembershipAccessPolicy(..., knowledge=True)`. Work in a session labelled with
  an organization reads and writes only that organization's knowledge, with or
  without a member binding. Under such a scope, active or pending entries
  written without the label are refused with a message that names it.
- Add `cayu.server.operator_sign_in`, which gives an Agent's own routes the
  signed-in operator and applies Cayu Cloud's roles, and `cayu.server.etag` for
  ETag answers. Generated `/app` reads answer unchanged requests with 304.
- `cayu new` writes `.github/workflows/ci.yml`. Projects with application
  tables get a PostgreSQL service in it, and their organization isolation tests
  fail instead of skipping when PostgreSQL is required
  (`CAYU_REQUIRE_POSTGRES_TESTS=1`).
- Add `cayu dev postgres up`, `url` and `down` to run a throwaway PostgreSQL in
  Docker for a project's tests.
- `cayu inspect` and `cayu eval run` lend a throwaway memory evidence key in a
  fresh checkout, as `cayu check` does. `cayu eval run` lends one only to a new
  local store and otherwise refuses with `MEMORY_EVIDENCE_KEY_REQUIRED`.
- `cayu cloud deploy` runs the worker process checks of `cayu check --deploy`
  before uploading, and refuses a worker command `cayu worker` would refuse or
  one that would start several processes when one is required.
- A plain `cayu check` reports a service's unset access settings as
  information, so a fresh service project passes its documented check.
  `--deploy` and `cayu serve` still treat them as errors. A malformed
  `PRODUCT_AUTH_TOKENS_JSON` or `CAYU_OPERATOR_BEARER_TOKEN`, or an operator
  token that reuses a product token, is an error in every check.
- `cayu storage migrate --progress` prints one line per committed revision.
  Code that migrates a store can use `observe_migration_progress`.
- Every `cayu` command says on stderr, at most once a day, when a newer release
  is on PyPI. It stays quiet in CI, when stderr is not a terminal, for JSON
  output, and with `CAYU_NO_VERSION_CHECK=1`.
- Session lists filtered by overview state, eval trials, forks or text filter
  in SQL on the summary rows and return full pages. Revision 158 adds the sort
  indexes. `GET /api/sessions/overview/counts` groups summary rows by state,
  and `sessions?ids=` resolves public aliases.
- Revision 159 adds a covering index for environment activity, and collapsed
  specialist cards read one session instead of five.
- The Sessions page and Home hide tool-proposal sessions by default, with a
  toggle to show them. `GET /api/sessions` and the overview counts leave them
  out with `include_tool_proposals=false`. A proposal session is titled after
  its tool and the call's title.
- Isolated `cayu cloud eval run` takes `--release`, `--target`, `--trials`,
  `--isolation trial|run` and `--database postgres|none`, and gives each
  allocation its own database where Cayu Cloud offers one.
- `cayu cloud env list`, `set` and `unset` take `--scope eval` for values only
  isolated eval runs get, such as a sandbox key or a test data feed. The
  Agent's service never reads them. `--scope agent` stays the default. It needs
  a Cayu Cloud that serves eval-only values; an older one answers 404 or 503.
- `cayu cloud eval environment show [--release RELEASE]` says what an isolated
  eval run of a Release would get: its eval targets, the database each
  allocation gets, the seed step and fixtures, the Agent's eval-only variable
  names, the model keys brokered to its trials and the installation's limits. It
  only reads. `cayu cloud eval run --max-parallel-trials N` (at most 10) lets up
  to N of a run's `--trials` allocations run at once; `--on live` refuses it.
- The command sidecar example (`examples/aws/lambda_microvm_sidecar`) gains a
  Kubernetes mode, `CAYU_SIDECAR_MODE=kubernetes`, for sandbox pods that require
  non-root containers and refuse added capabilities. The same image runs as two
  non-root containers: a supervisor that holds the token, TLS and command
  records, and an agent-side executor that runs the commands. `lambda` stays the
  default, and any other value stops the sidecar at startup.
- Add `cayu.runners.KubernetesSandboxRunner`, which drives that sidecar in a
  sandbox pod your control plane manages. It speaks the same command protocol as
  `LambdaMicroVMRunner` (owner claims, carried and detached commands, resume,
  cleanup, port forwards and limits), connects over HTTPS only with a bearer
  token that may rotate, and refuses a sidecar that isn't in Kubernetes mode.
- In Kubernetes mode, the command sidecar relays sandbox egress from the pod's
  loopback. Commands that name an egress proxy get proxy settings pointing at
  `127.0.0.1:18080`, and the supervisor adds the proxy's transport token there,
  so the token never reaches the agent container. The relay holds port 18080
  from startup and follows a new owner to its proxy on handover, so carried
  commands keep working. The proxy may be at any non-public address, which
  covers pod networks such as `100.64.0.0/10`. Ports 8080 and 18080 are reserved
  in Kubernetes-mode pods.
- Virtual egress brokers API keys sent in their own header. The credential kinds
  `opaque_x_api_key` (`x-api-key`, as Anthropic's API takes it) and
  `opaque_x_goog_api_key` (`x-goog-api-key`, as Google's Gemini API takes it)
  take a virtual value in that header and forward the real key in the same
  header, so a sandboxed agent calling these APIs no longer needs the real key.
  Such a header counts as a presented credential only when it holds a Cayu
  virtual value; any other value there is left alone, as before.
- An Agent with knowledge gets a Knowledge area in its web app: what the Agent
  knows, what is waiting to be remembered, and Correct and Forget for the
  people allowed to change it. With organizations, members see only their
  organizations' knowledge. The agent and coding presets and the agent preset
  with organizations get it.
- Dashboard tables use the full window width. Sessions keep state and last
  update in view, and Tools shows session titles. Inbox approval and knowledge
  cards fold repeated policy text and details.

### Fixes

- Upgrading PostgreSQL through revisions 152 and 157 no longer deadlocks with
  running event writers. Those revisions lock their tables first, so readers
  also wait during the backfill, and revisions that hit a lock wait are retried.
- `cayu storage migrate` and PostgreSQL stores work on PostgreSQL 18, whose NOT
  NULL constraints were read as schema conflicts. PostgreSQL 16, 17 and 18 are
  supported.
- Under `cayu serve`, Cloud members reach project routes that apply their own
  role rule instead of getting 403.
- Order artifact lists by the filename a reader is shown, so a redacted name
  doesn't reveal its hidden text through its place in the list.
- Keep runner completion events from showing command arguments while sibling
  calls in the same round may still resolve secrets.
- Count a stopped approval or question round as a recovery item in Inbox
  counts, matching the list.
- `cayu dashboard upgrade` keeps a file whose name changes only in case on
  case-insensitive filesystems.
- Fix task and recovery cases that could leave work stuck: a cancelled
  operation child now settles its dispatch claim; reclaiming continues until
  every expired claim is handled; group cancellation of a retry member no
  longer makes claiming fail repeatedly; and a runtime failure's cancellation
  is fenced by its claim generation, not a lease time a heartbeat can renew.
- Fix interruption and recovery cases: an operator interruption during
  completion copy-back settles; closing a whole-turn wait stream no longer
  releases the writer early; live interruption keeps a provider-owned
  interaction recoverable; a released predecessor binding no longer blocks
  recovery; and an unclaimed egress adoption handoff is parked again when
  resume exits early.
- Keep target grant lifecycle events in audit after authority adoption.
- Close browser recording store connections after each transaction.
- A run paused for user input no longer fails when the same round has an
  authorized tool-search call.
- Cancelling a caller after a binding's finalization succeeded no longer
  replays finalization against the disposed binding.
- `cayu cloud sandboxes` messages say what an older Cayu Cloud lacks in plain
  words.
- A verified task worker that loses its lease while it recovers an attempt
  reports the lost claim as an `ExceptionGroup`, instead of a
  `BaseExceptionGroup` that `except Exception` doesn't catch.

## v0.20.0

Upgrade: Stop workers and servers that open the database, take a restorable
backup, and run `cayu storage migrate` before restarting. Storage revision
advances from 148 to 157 with additive usage-event, alias-key history, task
index/count, knowledge lookup/order, artifact-index, trace-event, session-summary,
evaluation-summary, and stored usage/tool-total tables; the compatibility floor
remains 146 and no additional breaking-revision
acknowledgement is required from v0.19.1. App manifest schema remains 18. Server
contract advances from 90 to 91; upgrade independently deployed clients and
dashboards to the matching contract. The bundled dashboard and parts package
already match. When upgrading from v0.18.0, also follow the v0.19.0 migration
instructions below. Applications using GitHub connections need the corresponding
GitHub App connection support in Cayu Cloud.

When regenerating an existing b2b project, replace `integrations/web.py` and its
router registration with `ui = "web/static"` in `[tool.cayu.serve]`, move
`integrations/http.py` into the generated `integrations/http/` package, and move
custom `web/src/app.tsx` changes into an area under `web/src/agent/` before
replacing the web shell.

### Breaking changes

- Server contract 91 adds human-review requirements and purpose to app info.
  Regenerate OpenAPI clients and rebuild independently deployed dashboards and
  applications against the matching contract. Older contract-bound dashboards
  must not be used with the new server.

### Changes

- Give freshly scaffolded memory-enabled project tests a temporary evidence key
  when CI has no configured key or local key file. Keep deployed applications
  dependent on their own configured key and leave the key file untouched.
- Refresh generated b2b task and overview pages from scoped task-list changes
  instead of fixed page timers. Add `cayu task list` filtering by exact input
  and metadata values, using the same value-matching contract as server reads.
- Refuse deployment checks when a worker requires one process but its Cloud
  command would launch several. Set `--processes 1` or configure the worker's
  process count explicitly; report invalid worker commands before deployment.
- Read Usage rollups, session token totals, and tool totals from trigger-maintained
  rows introduced by revision 157. Compare stored accounting with source events
  using `cayu usage rollup --recompute` or `POST /usage/rollup/recompute`.
- Bound dashboard polling with shared query defaults, ETag revalidation, scoped
  session refreshes, and backoff for unchanged pages. Cancel requests when their
  last observer leaves and refresh paginated lists without resetting their
  full-refresh interval.
- Read trace and event-head pages from narrow trigger-maintained event rows,
  load transcript payloads on demand, and page large histories. Revision 154
  backfills retained trace events; `cayu storage check-trace SESSION_ID` compares
  projections with their source events.
- Read session overviews from trigger-maintained summary rows and extend usage
  incrementally while source generations remain current. Revision 155 fills
  retained session rows; derived overviews populate on first read. Compare
  stored overviews with `cayu session overview SESSION --recompute` or `--all`.
- Read evaluation catalogs, results, cases, trials, and comparison history from
  maintained summaries introduced by revision 156. Refresh newly published
  runs and page large result sets within response limits.
- Page and search artifacts through a maintained metadata index, including
  redacted visible-value filtering and indexed session counts. Revision 153
  adds the index; run `cayu artifact reindex` to refresh artifacts written by
  older binaries or outside the indexed store path.
- Decode trusted stored events without repeating payload validation, reuse
  unchanged stored payload text when copying events, and read narrow usage rows.
  Keep validation at ingestion boundaries and provide `cayu storage verify-events`
  to check retained rows without displaying their payloads.
- Upgrade ejected dashboards with `cayu dashboard upgrade`, preview source
  updates, and refuse conflicting local edits. Report dashboard source drift
  during project checks and skip inaccessible project directories safely.
- Filter, sort, keyset-page, and count task lists in SQL. Maintain task counts
  and prerequisites with database triggers, add batched task detail reads, and
  expose count consistency checks through the CLI. Revision 151 backfills the
  existing tasks without raising the storage compatibility floor.
- Read Inbox counts and knowledge lookups from stored totals maintained with
  database triggers. Revalidate unchanged Inbox counts with ETags, batch title
  and receipt reads, and page knowledge without counting all entries. Revision
  152 backfills lookup totals and entry ordering; `cayu knowledge lookups check`
  compares the stored totals with retained events. Empty hidden pages offer
  "Continue scanning" instead of scanning ahead automatically.
- Share the Inbox and protected human review as application components through
  an injected parts host. Vendor the matching `@cayu-tech/dashboard-parts` package
  with `cayu dashboard parts`, then run `npm install` and rebuild the application.
  Report drift between the installed parts package and the Runtime version.
- Register proposal-only tools without exposing them to model calls. Preview and
  submit explicit tool proposals through the CLI, then read their persisted
  outcomes with the existing policy, approval, and recovery checks.
- Exercise deployed sign-in locally with `cayu serve --identity-proxy`. Expose a
  subject-scoped inbox through resource routes and CLI commands while preserving
  tenant access checks. Development identity settings are refused in deployments.
- Add connection-backed GitHub clients, typed pull-request facts, and connector
  tools with approval for writes. Comment and issue creation can recover without
  duplicating a write, and pull-request readers report divergence from their
  recorded head.
- Add list and map managed settings with environment defaults. Keep a restart
  setting's environment value stable for the lifetime of the process.
- Route tool calls through per-tool policies with `ToolPolicyRouter`, and read
  policy decisions from enum or map settings with `SettingToolPolicy`. Invalid
  settings fall back to restrictive decisions and surface configuration findings.
- Serve application web apps from the root path, pass configured authentication
  into project routers, and verify generated b2b applications against reference
  fixtures. Explain unavailable providers and local store keys in diagnostics.
- Expose task failure summaries, individual task fields, deployed task and
  session readers, and Arena enrollment schemas through the CLI. Validate Cloud
  manifests locally and preserve hand-written schedule settings.
- Claim several task types in one worker query, read the latest tasks and the
  latest result per key, and queue work once per retry key. Add matching task
  list and latest readers to the CLI and server.
- Add a zero-cost demonstration provider with scripted turns and marked canned
  responses, available for local development without a model service. Start
  sessions and answer inbox questions through the CLI.
- Watch filtered task lists through the browser client, using input and metadata
  filters, ETag revalidation, and visibility-aware polling.
- Speed up dashboard usage and overview reads with narrow event rows and bounded
  aggregate reads. Simplify conversation headers and tool summaries.

### Fixes

- Keep independent PostgreSQL event writers from waiting on an uncommitted shared
  price identity. Retain each event's actual identity binding so concurrent
  deletion, rewriting, and projection rebuilding preserve accounting totals.
- Invalidate artifact indexes when writes may have committed during cancellation
  or failure. Fence refill completion against concurrent invalidation, including
  PostgreSQL marker changes, so retained artifacts cannot stay hidden.
- Open PostgreSQL task stores read-only for CLI queries and count consistency
  checks. Include pending count changes without compacting them on a read-only
  connection.
- Accept postponed variable annotations during project import checks while
  continuing to inspect assigned values and annotations used by runtime class
  machinery.
- Keep grouped latest-task reads bounded and exclude groups derived from hidden
  input values. Reject task-filter keys containing an equals sign before sending
  a browser-client request.
- Capture the selected agent's next-session settings when a fork changes agents,
  keeping authorization decisions stable after environment changes.
- Recover retained work after worker loss and preserve handler failures,
  cancellation ownership, terminal decisions, and environment disposal during
  interrupted recovery.
- Bind local alias resets to the validated database file, preserve encoded path
  delimiters, and report writes with uncertain outcomes conservatively.
- Synchronize preparation expiry, recovery claims, and hold-heartbeat tests at
  their intended ownership boundaries, and expire attached recovery claims after
  the worker is killed. Preserve injected lookup failures inside
  concurrent exception groups, and make sealed-cursor tampering deterministic.
- Update certificate trust, PDF parsing, and dashboard serialization dependency
  requirements to patched releases.

## v0.19.1

Upgrade: No additional storage or manifest migration is required from v0.19.0.
When upgrading from v0.18.0, follow the v0.19.0 migration instructions below.

### Breaking changes

None.

### Fixes

- Keep timed heartbeat reconciliation outside numbered fault-injection traces,
  so baseline and replay cover the same foreground boundaries.
- Revalidate current Vertex Claude pricing against the official partner-model
  pricing page while preserving historical price schedules.


## v0.19.0

Upgrade: Stop all workers, dispatchers, and servers that open the database, take a
restorable backup, and run `cayu storage migrate --acknowledge-breaking 145
--acknowledge-breaking 146` before restarting. Storage revision advances from 144
to 148 and the compatibility floor from 144 to 146. App manifest schema advances
from 17 to 18; regenerate persisted manifests, evaluation baselines, and snapshots.
Server contract remains 90. Older binaries must not reopen migrated stores.
Before using the new Cloud approval-replacement CLI behavior, ensure the Cloud
installation has the corresponding source-consent support deployed.

### Breaking changes

- Storage revision 145 extends durable terminal decisions to failed and
  interrupted runs. Revision 146 binds task-group execution obligations to the
  claim generation that started them. Acknowledge both revisions when upgrading
  from v0.18.0. Rollback requires restoring the pre-upgrade backup. Revision 147
  adds PostgreSQL event-sequence reservations; revision 148 pins the search path
  of their database functions. Both apply through the same migration.
  PostgreSQL migration requires backup evidence or an explicit backup waiver.
- App manifest schema 18 declares model slots and each agent's slot. Schema 17
  manifests no longer parse; record persisted manifests again with this release.

### Deprecations

- Replace `cayu.managed_settings.model_setting()` with
  `CayuApp.require_model(slot, default=...)` and `register_agent(..., model_slot=...)`.
  Existing declarations continue through the documented deprecation window.
- `ModelPolicyController`, `CayuApp(model_policy=...)`, and
  `CAYU_MODEL_POLICY_CONFIG` are deprecated in favor of Cloud-bound model slots
  and are scheduled for removal in the next release.

### Changes

- Generated projects declare model slots and close owned resources if app
  construction fails. `cayu.runtime.close_on_failure` is available in the package,
  allowing current scaffolds to use a released dependency.
- Static tool exposure narrows its configured allow-list to each run's ceiling,
  including an empty ceiling, while still rejecting unregistered configuration.
- Workers refuse single-worker abandoned-task recovery under known multiple or
  invalid supervised process metadata. Select one worker process explicitly.
- `cayu check --deploy` includes the Cloud serve-preflight findings for the local
  web command and preserves source checks before loading custom authentication.
  Source checks include parent packages and the exact raw import target.
  Scheduling documentation distinguishes managed schedules from restartable
  ordinary delayed jobs.
- Declare exact agent/tool approval pauses that the serving Cloud release may
  discard during replacement. Explicit session choices keep their protection;
  the CLI preserves declarations during forced initialization and distinguishes
  confirmed publication effects from unknown policy provenance. This requires
  the corresponding Cloud source-consent support.
- Filter Cloud service logs by structured event names and field values, with
  newest-match search and cursor-safe follow behavior.
- Bind an Agent's model slots through Cayu Cloud and manage bindings with the CLI.
  New sessions resolve current approved bindings; resumed sessions retain their
  selected model. A missing binding without a default, or an unapproved bound
  model, refuses new sessions.
- Add Slack and Snowflake connector toolkits and read-only SAP S/4HANA tools;
  connect Slack through the Cloud sign-in flow.
- Preserve cancellation and cleanup ownership across nested workers, model and
  tool streams, workspace teardown, and recovery. Settle failed and interrupted
  runs from durable terminal decisions and reconcile orphaned sessions at startup.
  Forwarded cancellation is delivered once across nested task handlers, and
  settlement/cancellation checks cover every Runtime module.
- Prevent cross-session PostgreSQL event cursors from skipping late commits.
  Fence task-group settlement to claim generations and reconcile task holds
  during worker heartbeats.
- Enforce aggregate source/export and session-store budgets, retain latest tool
  attachments, and group usage pricing by the effective price. Improve expired
  approval, exhausted model-retry, and proposal-outcome diagnostics.
- Tighten Git/workspace recovery and command validation, preserve executable
  modes, and disable repository hooks for index commands. Download release SBOMs
  with the CLI, inspect retained copy archives, and follow Cloud deployment retries.
- Preserve recovery checkpoints and execution acknowledgements during worker
  draining. Keep recoverable tasks queued across nested shutdown refusals and
  continuation fences, and honor operator pauses and cancellations at settlement.
- Keep retry leases alive through final settlement, bound stalled handoffs by
  their deadlines, and preserve model retry budgets across overflow recovery.
  Reconcile attested lost executions without inactivity grace and isolate expired
  schedules from unrelated queued work.
- Preserve completion after copy-back and keep partial-transfer retry budgets
  stable. Recover deferred Docker bindings and avoid repeating disposal after
  retirement checkpoint failures.
- Pin Git directory traversal against symlink escapes, support long filenames in
  conditional replacement, reject incomplete revisions for growing files, and
  release bulk-read locks when their event loop shuts down.
- Scrub credential byte variants and persisted before-stop continuations; reject
  encoded credential-bearing bodies. Correct decoded partial-response ranges and
  attribute same-model cross-provider fallback to the correct model slot.
- Refresh the bundled model catalog.

## v0.18.0

Upgrade: Stop all workers, dispatchers, and servers that open the database, take a
backup, and run `cayu storage migrate --acknowledge-breaking 142
--acknowledge-breaking 143 --acknowledge-breaking 144` before restarting with this
version. Storage revision and compatibility floor advance from 139 to 144; older
binaries must not reopen migrated stores. Server contract advances from 89 to 90;
upgrade servers, generated HTTP clients, and custom dashboards together. Manifest
schema remains 17. Redeploy Cloud Agents with this runtime to enable the new
session-inspection, recovery, and knowledge-pagination capabilities.

### Breaking changes

- Storage revision 142 adds durable task claim generations; revision 143 records
  recoverable completed-turn decisions; revision 144 stores invocation receipt
  ledgers separately from checkpoint rows. Acknowledge all three when upgrading
  from v0.17.0. Rollback requires restoring the pre-upgrade backup. Revisions 140
  and 141 are additive and are applied by the same migration.
- PostgreSQL revision 142 validates the task-generation constraint while holding
  an exclusive table lock; allow maintenance time proportional to the task table.
  PostgreSQL migration also requires backup evidence or an explicit backup waiver.
- Server contract 90 adds evaluation reviewer identity and the
  `awaiting_approval` execution outcome. Update clients and result consumers to
  handle trials that stop awaiting approval without scoring an unfinished answer.

### Deprecations

- Fencing a claimed task mutation with only `lease_expires_at` is deprecated.
  Custom workers calling task stores directly should pass the claim's
  `claim_generation`; runtime workers and dispatchers already do so.

### Changes

- Inspect session execution ownership, lost owners, run epochs, active model
  stages, provider operations, and session/task timing from the CLI. Read remote
  runtime timing, environment phases, event-loop lag, sandbox usage, and Cloud
  Agent request and infrastructure diagnostics. Runner events link to their
  sandbox command records without exposing private execution evidence.
- Cancel, resume, and replay tasks from the CLI, and scrub recognized credentials
  from stored task errors with `cayu task scrub-error`. Task listings include
  error codes. Usage inspection shows estimated costs by default.
- Inspect and settle inbox items by session, page inbox decisions and pending
  knowledge with sealed cursors, and read knowledge text previews alongside
  titles. Archive kept knowledge with a reason and read archived entries through
  authorized review scopes. Repeated Drop requests replay their recorded result
  while preserving access checks and reviewer privacy.
- Configure explicit sandbox reuse across compatible application agents and
  trusted brokered sessions. Copy back changed files, batch file and search
  operations, compress archive uploads, and forward line reads and text edits.
  Docker coding workspaces can run setup commands, and multiprocess workers
  support workspace copying.
- Manage Cloud organizations and connections, call connected services from an
  application, export and import Agent data, redeploy services, and sign in to
  other installations. Inspect platform revisions, rollout history, runtime
  records, release holds, and paged Compass findings and passes. Cloud commands
  preserve server refusal reasons and show progress while waiting for sleeping
  Agents; individual commands require corresponding Cloud server capabilities.
- Let a trusted evaluation target approve a bounded number of its trial's pending
  tool calls. Corpus data cannot grant approval authority, and the reviewer cannot
  approve production sessions. Trials stopped awaiting approval retain their
  evidence and are not scored as completed answers.
- Reduce checkpoint decoding and rewriting, move receipt ledgers out of hot
  checkpoint rows, batch tool-result publication, pipeline PostgreSQL reads, and
  bound activity-page reads. Reuse provider clients across rounds and send
  incremental input over persistent Responses WebSocket connections.

### Fixes

- Finish completed turns after crashes or cancellation from durable completion
  decisions, settling their tasks and sessions without rerunning completed work.
  Recover abandoned sessions and orphaned model work without requiring the
  original environment, including recorded answers and background operations.
- Fence task writes by durable claim generation, retain renewal through handler
  disposition, deliver cancellation to running handlers, and reconcile late
  heartbeat acknowledgements without releasing a successor's claim.
- Preserve durable stages when parallel rounds are interrupted, settle setup and
  checkpoint-read failures, and allow new input after interrupted pauses.
  Failed-session recovery items can be dismissed without a registered environment.
- Stop run-limited commands only after confirmed runner cleanup. Fence repeated
  MicroVM owner claims behind command shutdown and preserve running commands
  during handoff. Serialize retained cleanup and preserve cleanup ownership across
  cancellation and publication failures.
- Preserve targeted authority on synthesized failures, clear stale grants at
  queued interaction handoff, restore active tool markers, and map recall anchors
  correctly through projected model history.
- Redact complete credentials and response-header bytes in durable diagnostics,
  preserve non-ASCII headers and HEAD/bodyless response semantics, and recheck
  review permissions before replaying observations.
- Keep branches usable after rejected conditional writes, support file-to-directory
  publication, and deduplicate shared-ancestor conflicts. Reject repeated cursors
  instead of silently returning incomplete decision history.

## v0.17.0

Upgrade: Stop older workers and servers, back up the database, and run
`cayu storage migrate --acknowledge-breaking 139` before starting the new runtime.
Storage revision and compatibility floor advance from 137 to 139; older binaries
must not reopen migrated stores. Server contract advances from 79 to 89; upgrade
servers, generated HTTP clients, and custom dashboards together. Manifest schema
remains 17. Replace Microsandbox configurations with Docker or another supported
runner before upgrading.

### Breaking changes

- Storage revision 139 is a breaking writer boundary requiring
  `--acknowledge-breaking 139` and matching runtime binaries. Rollback requires
  restoring the pre-upgrade backup. PostgreSQL migrations also require backup
  evidence or an explicit backup waiver; see the storage migration guide.
- Server contract 89 requires matching clients and dashboards.
- Microsandbox runners, workspaces, egress adapters, and the `microsandbox` extra
  are removed. Use a supported backend such as Docker, E2B, or Lambda MicroVM.

### Changes

- Run journaled command steps in workflows and inspect individual workflow runs,
  step finish reasons, and token usage from the CLI. Public workflow events name
  steps and expose resolvable child-session references while retaining secret
  redaction; redacted names never correlate different command results.
- Share Docker, brokered sandbox, or Lambda MicroVM allocations across workflow steps through
  application-selected scopes, with fork isolation and retryable cleanup.
  Supported deferred and virtual-egress factories can share allocations while
  attaching separate stores, knowledge scopes, and MCP servers per session.
  Workflow commands can join the same scoped allocation as agent steps.
  Opt into per-step copy-back and serialized writers; failed publication keeps
  unpublished work available for recovery.
  Durable workflow and agent-session records reconnect supported allocations
  after restart and preserve cleanup retries. Recover interrupted creation
  through durable allocation intents, and retain interrupted owners' suspended
  allocations for resume. Factories without reconnect support start fresh
  allocations, losing work that existed only in the old sandbox.
- Author, run, calibrate, import, and inspect evaluation suites and corpora from
  the CLI, including production scenarios and captured sessions.
- Read Cloud application data, download verified release source bundles, update
  environment variables together, manage organization API keys, and run operator
  checks from the CLI. Source extraction preserves partial files on publication
  failure so concurrent replacements cannot be deleted by cleanup.
- Inspect Cloud system agents and identify service settings that require a
  restart, preserving the selected connection context in restart guidance.
- List and release retained shared sandbox allocations through the application
  API, server, and CLI, with leased cleanup and active-run checks. Recovery
  and operator cleanup share exclusive disposal leases. Lost or expired leases
  stop cleanup while preserving unpublished work and retry records; recovery
  continues with the remaining allocations. Interrupted Docker commands require
  verified termination before their runners can be reused.
- Allocate Lambda MicroVMs through the library environment factory with
  recoverable creation, pinned image replacements, and durable disposal.
- List and filter application sandboxes with allocation provenance and identify
  their owning release without changing replay-safe creation requests.
- Return bounded, redacted first-message previews with session overview rows.
  Read previews and overview counts in batches and expose session overviews
  through `cayu session list --overview`.
  A failed preview leaves only that row's title unavailable and preserves the list.
- Apply label, parent-session, and causal-budget filters to usage charts and
  overview counts, matching the selected session population.
- Open dashboard sessions on Trace by default, retain conversations for human
  input, and give untitled sessions concise names from their first user message.
- Close sessions waiting for human input without deleting their history, and
  inspect model request controls alongside provider-reported values.
- Spread durable evaluation trials across workers and restore trial workspaces
  from recorded commits and case fixtures.

### Fixes

- Preserve user scrolling while dashboard transcripts load and keep the end
  of a followed conversation visible when its layout shrinks.
- Explain worker-loss task settlement in CLI inspection output, including the
  lost worker, lease expiry, settlement time, and reconciliation evidence.
- Fence lost task owners, settle interrupted work, and preserve sandbox runners
  across broker handovers.
- Bound in-flight work by elapsed run limits and warn before implicit retry
  budgets expire.
- Replay session closure aliases consistently, inspect every child page before
  closing a parent, and resume interrupted nested closure exactly once per session
  while preserving original attribution and independent forks. The abandonment
  sweep finishes stopped closures and retries retained cleanup once the closed
  root passes its inactivity window.
- Converge identical concurrent workspace publications and release local capacity
  after competing publications finish.
- Batch overview and artifact-store reads across each page, preserving pending
  actions and rechecking session incarnations during concurrent changes. Keep
  shared reads bounded and drain abandoned work when callers cancel.

## v0.16.3

Upgrade: Storage revision and compatibility floor remain 137; no database migration
is required from v0.16.2. Server contract advances from 77 to 79; upgrade servers,
generated HTTP clients, and custom dashboards together. Re-export portable eval
corpora for schema 6 and update published-result readers for schema 12 and assertion
evidence schema 6. Manifest schema remains 17. Scripts reading Cloud service logs
as JSON must now pass `--json`.

### Breaking changes

This release uses the scoped [v0.16.3 exception](stability.md#v0163-exception).

- Server contract 79 requires matching clients and dashboards.
- Portable eval corpora require schema 6; published eval results require schema 12,
  and assertion evidence requires schema 6. Older schema versions are not accepted.
- Application-evaluator and structured-output assertion details share a 12 MiB
  per-suite publication budget, replacing the 16 MiB application-evaluator budget.
- `cayu cloud service logs` prints readable text by default. Use `--json` to retain
  machine-readable envelopes.

### Changes

- Portable eval corpora can assert on structured-output fields using JSON pointers,
  exact comparisons, membership, numeric comparisons, existence, and bounded patterns.
  Assertions bind to the configured structured-output contract.
- Evaluations distinguish candidate startup failures and run-limit interruptions
  from evaluator errors, retaining terminal evidence, usage, and the reached limit.
- Cloud service logs include time, process, and release, with filters, pagination,
  and follow mode. Unsupported options are refused on older Cloud servers.

### Fixes

- Expired approvals retain the elected worker's handoff identity, and unfinished
  continuations fail with the correct ownership fence.
- Workspace checkpoint failures close attribution windows and prevent retained
  checkpoint work from publishing after writer isolation ends. Grouped settlement
  failures continue to block subsequent tools until settlement is proven.
- Proxy telemetry is quarantined when captured tool output is unsafe to publish.
- Release verification handles shared PostgreSQL eval history and waits for actual
  worker-lease expiry before testing recovery after process loss.

## v0.16.2

Upgrade: Stop older workers and servers, back up the database, and run
`cayu storage migrate --acknowledge-breaking 134 --acknowledge-breaking 135
--acknowledge-breaking 137` before restarting. Storage revision and compatibility
floor advance from 133 to 137; server contract advances from 67 to 77; manifest
schema remains 17. Upgrade servers, generated HTTP clients, and custom dashboards
together. Re-export portable eval corpora with this version and update result readers.

### Breaking changes

This release uses the scoped [v0.16.2 exception](stability.md#v0162-exception).

- Storage revisions 134, 135, and 137 are breaking writer boundaries for referenced
  tool results, task restart history, and parked task handoffs. Older binaries must
  not open the upgraded store; rollback requires restoring the pre-upgrade backup.
  Revision 136 adds saved task step results. PostgreSQL migrations also require
  backup evidence or an explicit backup waiver; see the storage migration guide.
- Server contract 77 requires matching clients and dashboards. The bundled dashboard
  is rebuilt with this release.
- Portable eval corpus schema 5 rejects schema-4 imports. Published eval result
  schema 11 requires updated readers; schema-10 readers reject the new result detail.

### Changes

- Tasks can restart after confirmed worker loss, retain named session and step
  results across reruns, and park while a session or subagent sleeps until a durable
  deadline. Server and worker loops service external-event waits.
- CLI commands inspect tasks, sessions, Knowledge entries, approval inboxes,
  environments, and pricing. Model connectivity checks report bounded diagnostics.
- Evaluation commands manage suites, runs, session additions, and baseline approvals
  locally or through Cloud. Portable corpora can call application evaluators, and
  comparisons explain inconclusive results and baseline incompatibility.
- Usage views expose filtered time series, provider/model costs, and ranked sessions.
  Reworked Environments, Artifacts, and System pages expose native details and activity.
- Cloud commands expose worker drains, task handoffs, release inspection, service
  transition waiting, and publication refusal details.
- Bundled model data adds Gemini 4 Argon and its scheduled December pricing change,
  with refreshed verified provider records and documented coverage limits.

### Fixes

- Pending tool approvals can adopt compatible runtime upgrades while retaining
  argument bindings and policy checks. Hook-modified arguments preserve type changes.
- Eligible tool approvals stranded by incompatible application changes can be
  denied without continuing the paused round. The denial ends the session,
  preserves human-review bindings, and repairs missing settlement events on retry.
- Completed external tool results survive telemetry cancellation, and deferred
  execution rejects evidence that expires during asynchronous publication.
- Recovery preserves finalization evidence when progress publication fails and
  avoids duplicate work after interrupted task execution.
- Cloud authentication refresh works inside async commands. Dashboard drafts,
  reading positions, and sidebar preferences survive navigation.
- Large tool results are stored once, overview queries avoid unnecessary work,
  and SQLite migrations check available disk space before starting.

## v0.16.1

Upgrade: No storage migration is required from 0.16.0. Storage revision and
compatibility floor remain 133, server contract remains 67, and manifest schema
remains 17. Custom retry policies with long backoffs may now run longer: set
`max_retry_elapsed_s` explicitly when a fixed retry time budget is required.
New implicit task event budgets no longer impose a 30-minute timeout; use worker
`execution_timeout_s` or an explicit event budget to bound long handlers. Events
already admitted under 0.16.0 retain their recorded budget.

### Breaking changes

This release uses the explicit v0.16.1 exception in the
[stability policy](stability.md#v0161-exception) for these budget behavior fixes.

- The implicit task event budget still allows three attempts but no longer has
  an elapsed-time cap. Workers without `execution_timeout_s` can run longer than
  30 minutes. Explicit `TaskRetryBudget()` values still impose 1,800 seconds.
- Custom retry policies whose configured backoff exceeds the implicit
  300-second retry budget now receive all their requested delays and attempts.
  Set `max_retry_elapsed_s` explicitly to retain a fixed limit.

### Changes

- Cloud reporting exposes upcoming scheduled work and external-event waits,
  including wakeup times, pending maintenance, and work awaiting application
  processing, without claiming tasks or advancing waits.
- `cayu keys generate` creates alias keyrings and can safely update a dotenv
  file while preserving exports, file ownership, and unrelated settings.
- Approval inbox items explain why arguments are withheld. Protected human review
  can read selected long fields in full, subject to the existing authorization
  and secret checks.
- `ToolArgumentReview` can derive its binding key from the application's alias
  keyring; explicit binding keys remain supported.
- Event watcher cursors and delivery state persist with application stores.
  `open_application_stores()` exposes the watcher store, and `CayuApp` uses the
  companion store for persistent session backends.
- `MatchingSessionAccess` accepts `same_labels` and `exclude_same_labels` to
  compare target sessions with the caller's labels. Missing caller labels deny
  access.
- Brokered sandbox creation accepts `queue_seconds`; capacity responses expose
  queued requests and their positions when the broker supports them.
- Brokered sandboxes can request access to named private git repositories while
  credentials remain with the broker.

### Fixes

- Long task handlers are no longer cut off by the implicit event budget. Workers
  warn when a declared or previously recorded budget is shorter than their
  handler timeout, and budget exhaustion identifies the applicable limit.
- Custom retry backoffs that exceed the implicit 300-second retry budget keep
  their requested delays and attempts. Explicit budgets remain enforced, and
  resumed sessions retain their recorded policy.
- Sessions renewed after a human wait retain the renewed handler deadline when
  a later task event continues them.
- Read-only SQLite and PostgreSQL inspection works without alias keys. Writable
  stores still require their existing keyring, and setup errors name the key
  environment variables.
- `cayu check` excludes an unused root `conftest.py` from application scanning,
  checks explicitly loaded factories, and identifies findings that block import.
- Deployment polling tolerates bounded transient failures. Cloud API errors
  identify the transport failure and request without exposing query strings.
- Failed brokered staged copies include the broker's bounded diagnostic message.

## v0.16.0

Upgrade: stop 0.15.x writers, back up the store, and run `cayu storage migrate
--acknowledge-breaking 133`. Regenerate HTTP clients and rebuild custom
dashboards. Storage revision 133 (was 131), compatibility floor 133 (was 127),
server contract 67 (was 66), manifest schema 17 (unchanged). Custom task stores
need `supports_task_event_execution`; custom session stores need
`replace_execution_deadline`.

### Breaking changes

- Storage revision 133 is a breaking writer boundary; rolling back needs a
  restore.
- Root tasks get a default event budget (three attempts, 1,800 seconds);
  resubmissions share it via `TaskCreate.event_id` or `input["event_id"]`.
  `TaskRetryBudget.unlimited()` opts out.
- Server contract 67: clients and dashboards built for 0.15.x refuse this
  server.
- Human waits no longer count against a task handler's default run deadline.
- Sandbox broker requests wait 45 seconds (was 30), with longer archive retry
  delays.
- New `cayu check` warnings: `TOOL_KNOWLEDGE_STORE_UNAVAILABLE` and
  `TASK_EVENT_RETRY_POLICY_UNDECLARED`.
- Docker admission probe timeouts report `admission_probe_timed_out`.

### Changes

- Managed settings for Cayu Cloud (`cayu.managed_settings`, `cayu cloud
  settings`).
- `cayu new --preset b2b`: a multi-organization starter with sign-in, API and
  web UI.
- `linux_agent_launch` confines external-agent CLIs on Linux without Docker.
- `ToolArgumentReview`, explicit `execution_deadline` on resume and approvals,
  fenced-task reconciliation, and knowledge tools in coding environments.
- Evals suite editor and CLI run reporting.

### Fixes

- In-memory task stores retain graph member identities after session cleanup.
- Local launcher cleanup recognizes stopped Linux zombies when container PID 1
  has not reaped them.
- Brokered sessions release their workspace after a failed release.
- Security floors for Pillow, pypdf, Brotli and OpenTelemetry.

## v0.15.0

Upgrade: stop every 0.14.x process that writes to or claims from the store, back
the store up, and run `cayu storage migrate --acknowledge-breaking 126
--acknowledge-breaking 127` before starting 0.15.0. Regenerate HTTP clients and
rebuild custom dashboards together with the server, and check the breaking
changes below for new runtime defaults. Storage revision 131 (was 125),
compatibility floor 127 (was 124), server contract 66 (was 49), manifest schema
17 (unchanged). Revision 129 backfills a new column on every transcript row in
one statement, so on a large PostgreSQL store the migration can take a while;
plan the maintenance window for it. Sessions started on 0.14.x with a built-in
streaming provider need an `ExecutionProfilePolicy` that adopts the new profile
to resume.

### Breaking changes

- Storage revisions 126 and 127 are breaking writer boundaries (continuation
  claim bindings and declared task creation receipts). 0.14.x writers must not
  run against a migrated store, and rolling back needs a database restore.
  Revisions 128 to 131 are additive; task stores require 128, session stores
  129 and eval stores 131.
- Server contract 66 (was 49). Browser clients, generated API clients and
  custom dashboards built for 0.14.x refuse this server. Custom dashboards: the
  `src/Layout.tsx` shell and the `agents`, `dashboard`, `evals`, `knowledge`,
  `pending-actions`, `run`, `session-detail`, `sessions` and `tasks` modules in
  `src/routes/` were removed; port your changes to `src/app/` and
  `src/next/routes/`.
- Provider stream defaults changed (see below), so built-in streaming providers
  have a new execution profile. `CayuApp.resume` refuses a 0.14.x session with
  `ExecutionProfileMismatchError` unless an `ExecutionProfilePolicy` adopts it.
- New defaults: `max_steps` 1,000 (was 64) for SDK, HTTP, resume, subagent and
  product-service runs; the 600-second model-stream deadline counts from the
  last output; `ProviderStreamDeadlines(max_concurrent_streams=)` 1,000 (was
  100); `RetryPolicy` spends up to 300 seconds on rate limits and overloads and
  `max_delay_s` is 60 (`RetryPolicy(max_retry_elapsed_s=None, max_delay_s=30.0)`
  restores the old behavior); MCP calls time out after 300 seconds; Docker
  coding `cancel_timeout_s` is 30 seconds; Docker and sandbox transfer limits
  are 100,000 files, 256 MiB per file, 4 GiB in total and an 8 GiB archive;
  the `SyncBinding` staging domain allows 16 transfers and 4 GiB; Lambda
  MicroVM requests time out after 120 seconds and sandboxes have 180 seconds to
  become ready, and suspend and terminate wait `lifecycle_timeout_s` (120
  seconds); egress brokers and the Docker egress proxy allow 64 concurrent
  operations (maximum 512, was 64) and an upstream operation may take 3,600
  seconds (was 600); `GitChangesTool` waits 120 seconds for git (was 30); and
  `BrokeredSandboxCodingEnvironmentFactory` without `transfer_limits` allows
  each file up to the sandbox's staged-copy `max_bytes` less 64 KiB. The
  `RetryPolicy` budget also applies to automatic compaction.
- A foreground subagent's child round is no longer guaranteed admission by its
  parent's lease; it is refused when the shared terminal pool can't fit it.
- A `SyncBinding` whose copy-back tree is too large for its completion record
  (about 20,000 files) is refused when it binds instead of when the session
  completes.
- A brokered command without a timeout asks for the sandbox's remaining
  lifetime less 60 seconds, and retries once with the broker's limit when
  refused.
- Setting a `LambdaMicroVMEgressAdapter` option both as an argument and in
  `runner_options` raises `ValueError`.
- A tool without `ToolSpec.max_terminal_payload_bytes` reserves 1,984 KiB of a
  shared 512 MiB terminal pool per call instead of taking the whole pool.
  Registering such an application tool logs a warning and `cayu check` reports
  `TOOL_TERMINAL_PAYLOAD_UNBOUNDED`, so `cayu check --fail-on warning` fails on
  tools generated by 0.14.x until they declare a bound.
- `run_task_worker(execution_timeout_s=...)` now includes the grace period:
  with 600 and 30, new runs are refused from 570 seconds, runs without their
  own deadline end at 570, and the handler is cancelled at 600 (was 630). An
  `execution_grace_s` not smaller than the limit raises `ValueError`.
- With a session store that has no public authority alias keyring, an agent
  with a workspace-mutating tool and an environment that resolves secrets
  dynamically is refused at registration or before the first model call,
  instead of failing on the tool's first call.
- `GET /api/sessions` and `POST /api/sessions/summary` with `q` or an overview
  filter return `total_count: null`, refuse `offset` and may return an empty
  page with a `next_cursor`.
- Run, resume and fork request `metadata` refuse the `cayu:title`,
  `cayu:summary` and `cayu:summary_tone` keys; use `title=` and
  `SessionStore.set_summary`.
- A validated structured answer adds a `structured_output` part to its
  transcript message.
- With `ControlPlaneRoles` on a custom auth dependency, roles without full
  access can no longer change arguments or approval revisions when deciding.
- A `read_file` `image_region` of one pixel or less reads the whole image.
- A closed runner whose sandbox is gone is refused with
  `reason_code="runner_lost"` (was `runner_closed` or `runner_poisoned`).
- `CayuApp.task_store` and `CayuApp.knowledge_store` are read-only
  properties; assigning to them raises `AttributeError`.
- Custom stores: `EvalStore.save_authored_suite` takes
  `parent_suite_revision=`, and `TaskStore` gains `create_task_operation` and
  `task_replay_sources_for_session` for declared tasks.

### Changes

- Dashboard: a new shell with session search and themes; Home, Inbox,
  Sessions, Session (Conversation and Trace), Tasks, Specialists, Tools,
  Knowledge and Evals pages. Members can read them; actions need full access.
- Sessions: titles (`RunRequest(title=)`), summaries, overview lists and
  counts, follow-up turns that reuse the session's settings, `GET
  /api/sessions/{id}/trace`, and the `ListSessionsTool` and `ReadSessionTool`
  tools.
- Tasks: declared task types with idempotent create and replay
  (`register_task_type`, `create_task_operation`), an exact task index with
  counts, cancel and dependents, and retry budgets
  (`TaskCreate(retry_key=, retry_budget=)`, `TaskRetryBudgetExhausted`).
- Approvals and watchers: `app.propose_tool_call(...)` asks a person to approve
  an exact tool call without a model turn, and `app.register_event_watcher`
  runs watchers in servers and workers.
- Tools: optional `ToolSpec.display` labels, per-tool usage and recent calls
  (`GET /api/tools/usage`, `GET /api/tools/calls`), masked exception messages
  in tool failure events, clearer `run_command` failures and policy denials,
  and `read_file` ignores image and PDF options on text reads.
- Evals: suite views, run comparisons, adding a finished session to a suite,
  and `parent_suite_revision` on suite saves.
- Knowledge: `GET /api/knowledge` and `POST /api/knowledge/{id}/retire`.
- Environments and runners: per-agent `register_agent(environment_name=)` and
  `NO_ENVIRONMENT`, `LaunchedRunner` for your own command launcher, HTTPS
  allowlist egress for Cayu Cloud sandboxes, one coding toolchain for Docker
  and Cayu Cloud (`select_coding_backend`), cleanup of abandoned process-local
  Docker containers, `runner_lost` diagnostics, and Lambda MicroVM HTTP 429
  retries.
- Environments can be removed with `CayuApp.unregister_environment` and
  rebuilt in another process from a recorded `rebuild_record` with
  `register_environment_rebuilder`, and `ForkControllerEnrollment` reports
  which agents this process can fork.
- Egress fixes: the guest CA file is always mode 0644, hardened Docker egress
  works on Docker Engine 27.5 or later and reports an inconclusive probe as
  `egress_host_isolation_unverified`, and root helpers run `python3 -I`.
- Storage: `cayu storage migrate --backup-dir/--keep-backups`, `cayu storage
  prune --apply --vacuum` on SQLite, transcript-level compaction, a startup
  warning when a store grows without retention, and a fix for receipts broken
  by compaction.
- CLI and scaffolds: `cayu serve --reload`, `cayu new --with app-database`,
  `cayu generate preset`, `--without` drops the capability's files, `cayu new`
  warns about a newer release (`CAYU_NO_VERSION_CHECK=1` keeps it offline),
  comma-separated `cayu session events --type`, and generated projects read
  `OPENAI_BASE_URL` and ignore `.env`.
- `SandboxBrokerClient.capacity()` reports how many Cayu Cloud sandboxes an
  Agent can get now and which limit applies.
- Cayu Cloud: `[database] migrate` in `cayu-cloud.toml`, `cayu cloud service
  pause|resume`, `cayu cloud schedule run`, schedule `input`, up to 100
  schedules, `cayu cloud compass`, and deploys of a sleeping service finish.
- Extras: `cayu[claude-agent-sdk]` accepts `claude-agent-sdk>=0.2.168,<0.3`,
  and `ExternalCleanupIncomplete` is exported from `cayu.external_agents`.
- About 15 to 20% less runtime CPU per tool call.
- The bundled model catalog adds `gpt-6.1-terra` and is re-verified for this
  release.

## v0.14.0

Upgrade: rebuild Lambda MicroVM images from this release's sidecar
(`cayu lambda-microvm sidecar export`). `LambdaMicroVMRunner` now requires sidecar
protocol 7 and refuses an image built from an earlier release at readiness.

Upgrade: run `cayu storage migrate` against each SQLite or PostgreSQL store and
confirm revision 125. Revision 125 is additive: it adds the `cayu_store_identity`
table that Cayu Cloud reporting needs. The compatibility floor stays 124, so this
build still starts on a revision 124 store, but until the store is migrated
`GET {api}/cloud/contract` returns `store_id: null` and `GET {api}/cloud/v1/activity`
answers 501. Server contract 49 and manifest schema 17 are unchanged.

Upgrade: brokered coding sandbox images now need `git`, or their factory must
set `git_baseline=False`. Direct binding users must also check the workspace
requirements below. An Agent reports to Cayu Cloud once
`CAYU_CLOUD_READER_TOKEN_SHA256` is set in its environment, and hands human
attention to it once `CAYU_ATTENTION_HANDOFF_URL` and `CAYU_ATTENTION_HANDOFF_TOKEN`
are both set. Set both handoff variables or neither.
If you set `run_task_worker(execution_timeout_s=...)`, it now bounds the whole
handler call: check that delivery and retry work fits within it plus
`execution_grace_s` (see the breaking change below). Hardened Docker egress now
refuses an engine that cannot keep the guest off the Docker host, and portable
snapshot materialization refuses on Windows (both below). The Agent also trusts
a sign-in proxy identity header when the `CAYU_PROXY_IDENTITY_*` variables are set.

### Breaking changes

- `LambdaMicroVMRunner` requires sidecar protocol 7. An image built from the 0.13.0
  sidecar fails readiness with a protocol version mismatch until it is rebuilt.

- `BrokeredSandboxCodingEnvironmentFactory` and `BrokeredSandboxCodingBinding`
  now enable `git_baseline=True` by default. Existing sandbox images without
  `git` fail at environment binding: install Git in the image or explicitly
  pass `git_baseline=False` to keep the previous behavior. Direct binding
  users must supply a `LocalWorkspace` source and a `RunnerWorkspace` target
  on the bound sandbox runner, both excluding `.git`, or opt out of the
  baseline. Invalid workspaces are refused before copying; a failed baseline
  abandons the sandbox binding.
- `run_task_worker(execution_timeout_s=...)` is now the longest one handler call
  may take, not only a default deadline for the runs it starts. Once it passes,
  new runs in the call are refused, including ones with their own
  `execution_deadline`. `execution_grace_s` later (new, 30 seconds by default)
  the handler is cancelled, and a task it did not settle fails with
  `ExecutionDeadlineExceeded` (`scope` `task_handler`). A handler that delivers
  or retries after its runs end now has to fit in the limit plus the grace
  period. The default is still `None`.
- `DockerEgressAdapter(workload_restrictions=...)` now refuses a runner unless it
  can show that the guest cannot reach the Docker host. Its networks need a
  Docker engine that honors `com.docker.network.bridge.inhibit_ipv4`; Docker
  Engine on Linux and Docker Desktop do. On an engine that doesn't, a hardened
  runner that started on 0.13.0 now fails with `egress_host_reachable`. See the
  fix below.
- `PortableAgentSnapshotComponentProvider` materialization, both of its recovery
  paths, and portable bundle materialization through `AgentBundleCoordinator`
  now refuse with `AgentBundleError("materialization_durability_unavailable")`,
  before touching the filesystem, where the POSIX descriptor and directory
  operations they need to make a result durable are missing. That includes
  Windows, where 0.13.0 materialized on a best-effort basis. There is no flag to
  restore that. Constructing the provider and verifying packages still work.
- A `DockerRunner` with runtime evidence that admits `python3` now reports its
  process transport as `python_subreaper_supervisor_v3` (was `_v2`) in its
  execution profile, because its supervisor now stops a timed-out command's
  whole process tree. The default resume policy adopts only a change to the
  `runtime` component, so `CayuApp.resume` refuses a session created on 0.13.0
  with such a runner with `ExecutionProfileMismatchError`. To adopt the change
  between invocations, configure an `ExecutionProfilePolicy` that returns `adopt`
  with `authority_decision="authorized"`, and pass an
  `ExecutionProfileAdoptionIntent` in `ResumeRequest.profile_adoption`.
  Alternatively, start a new session.

### Changes

- A Claude Code or Codex run through `runner_agent_launch` can now reach the model
  through `ExternalAgentGateway` without a public gateway URL or any route from the
  guest to the host. `runner_port_forward` opens a listening address in the guest
  and relays its connections to the gateway on the host's loopback, over the
  runner's own authenticated channel; grant with `public_base_url=forward.guest_url`.
  Runners expose this through the new provider-neutral
  `RunnerPortForwardCapability`, and `LambdaMicroVMRunner` implements it with
  sidecar protocol 7. Brokered sandboxes have no port forwarding.
  `runner_agent_launch` also takes `mcp_servers` and
  `codex_config_overrides` for settings that name the guest address. The
  external-agents guide shows the setup and what a leaked run token can and
  cannot do.
- Lambda MicroVM port forwards report closure only once it is true. `close()`
  returns once the sidecar has torn down the forward's listener and every
  connection it accepted, a second close or a close-all waits for the same
  teardown, and a socket that fails to close keeps the forward retained and is
  reported instead of acknowledged. After an ownership takeover, the old
  owner's `close()` succeeds once the sidecar has closed the forward, and the run
  keeps its original error; while the takeover's teardown is still unfinished it
  raises, and `runner_port_forward` reports `ExternalCleanupIncomplete` so the
  cleanup is retried. The suspend and terminate hooks close forwards even when
  command cancellation fails, and forward long polls use their own thread pool,
  so busy polling cannot stall teardown or traffic. These are sidecar changes:
  rebuild MicroVM images from this release.
- Run Claude Code or Codex as Cayu sessions without Docker or a credential
  gateway. `local_agent_launch` (`cayu.external_agents`) starts the vendor CLI
  on the host as the current user, for trusted code and tests. It is not a
  sandbox. `CodexAgentAdapter` no longer requires `base_url`; without it, Codex
  uses its own login and provider settings. The external-agents guide now opens
  with what a run needs (the SDK, a launcher, a task store and a deadline), what
  is optional (the gateway and a sandbox), what you give up without the gateway,
  and a local quick start. `cayu[claude-agent-sdk]` now pins
  `claude-agent-sdk==0.2.170`, which bundles Claude Code 2.1.306, instead of
  0.2.168, and package CI installs the built wheel with that extra and runs the
  adapter against the pinned SDK. The README, the `cayu guide` index and the
  package description now point to these runs.
- The gateway accepts the requests the pinned vendor CLIs send for current models:
  Claude Code's system-role messages carrying inline text and an effort setting,
  and Codex's client-tool declarations as an input item with a reasoning context.
  Provider-hosted tools in either are still refused.
- When `CAYU_CLOUD_REGISTRY_TOKEN` is configured, an Agent registers its tools
  and active, shared knowledge created by the application with Cayu Cloud and
  reports their usage. Registration excludes model-written memories, personal
  knowledge, prompts, argument schemas, arguments, results, and knowledge text.
  Usage cursors identify each session store so reporting can recover when a
  store restarts, is replaced, or is restored from a backup. Migrate stores to
  revision 125 to provide the identity needed for this tracking.
- `search_knowledge` and automatic knowledge recall now record a
  `knowledge.lookup` event containing the namespace and entry IDs, without
  knowledge content.
- Report run summaries and human touches to Cayu Cloud through the versioned
  `cayu.cloud-agent` contract. With `CAYU_CLOUD_READER_TOKEN_SHA256` set to the
  digest of Cloud's reader token, `cayu serve` and `mount_cayu` serve
  `GET {api}/cloud/contract` and `GET {api}/cloud/v1/activity`. The token is not
  the Developer dashboard login and reads nothing else. Each page holds the current summary
  of every session that changed after a cursor (status and what it waits on,
  start and end, estimated cost, Release, agent and counts) and the touches that
  settled in the same range (approve, edit, deny, expire, answer, recover,
  interrupt and steer, with who, why and whether a person stepped in), without
  conversation content. `cayu.cloud_reporting.read_cloud_activity` reads the
  same pages in process.
- Activity cursors name the session store they came from. `GET {api}/cloud/contract`
  reports the store's `store_id`, and a cursor is `{store_id}.{sequence}.{mark}`,
  where the mark identifies the event at that position. Activity answers 410
  with code `activity_cursor_stale` for a cursor from another store (a replaced
  database, or an in-memory store after a restart), for one whose position now
  holds a different event because the database was restored from a backup and
  written past it, and for a bare sequence number issued by an earlier
  development build. The reader then reads again from the start. A restored
  database keeps its `store_id`, so discard the reader's cursor after a restore
  as well: a restore the Agent has not yet written past is not detected.
  `SessionStore.read_store_identity()` returns the identity, chosen once: SQLite
  and PostgreSQL keep it in `cayu_store_identity`, and an in-memory store picks a
  new one each time it starts. A custom store that doesn't implement it reports
  `store_id: null` and gets 501 from activity.
- Run summaries carry `eval`, which is true for an eval trial session and every
  session created under it (its subagents and forks, at any depth). Runtime marks
  each session an eval trial creates with the runtime-owned metadata
  `cayu:eval_trial`, which run, fork and metadata requests refuse, so a caller
  cannot take its own runs out of the measures. The contract's measures leave out
  forked sessions, such as Compass copies whose `root_run_id` names the run they
  were copied from, and `eval` runs, with their cost and touches.
- A server can trust a sign-in proxy in front of it to say who is calling.
  `cayu.server.ProxyIdentityAuth` verifies the short-lived JWT the proxy adds to
  each request as `X-Cayu-Identity` (ES256, `typ` `cayu-proxy-identity+jwt`, at
  most 120 seconds, with a `jti`) against the proxy's JWKS, and returns an
  `AuthContext` with the person (`sub`), their Organization (`org`, as `tenant`)
  and their `role`, `name` and `email`. A request with the header must verify or
  gets 401; one without it goes to a fallback, such as the Developer dashboard
  login. On the control plane `admin` and `developer` use every route and
  `member` may only read and decide: approvals, questions, inbox items and
  knowledge proposals, plus the read routes and the Developer dashboard; the
  runtime contract lists every route a member may use. `ControlPlaneRoles` holds
  that rule, and `product_dependency(roles=...)` gives a product the person and
  limits it to some roles. `cayu.server.environment_auth:OPERATOR_BASIC_AUTH`
  builds it, with the Developer dashboard login as the fallback, when
  `CAYU_PROXY_IDENTITY_ISSUER`, `CAYU_PROXY_IDENTITY_AUDIENCE` and
  `CAYU_PROXY_IDENTITY_JWKS_URL` are set (optionally
  `CAYU_PROXY_IDENTITY_HEADER`); setting only some of them stops the server at
  startup. Cayu Cloud uses it to sign people in to an Agent's app and Developer
  dashboard with their Cloud login. The `server` and `server-settings` extras now
  include PyJWT. See
  [trusted proxy identity](runtime-contracts.md#trusted-proxy-identity).
- An Agent deployed to Cayu Cloud can declare in `cayu-cloud.toml` how people
  sign in and which page they land on. `[sign_in] mode = "cloud"` has Cayu
  Cloud sign them in, `mode = "own"` keeps the Agent's own login, and
  `public_paths` (only with `"cloud"`) lists path prefixes anyone can open.
  The top-level `home` names the page people land on when they open the Agent
  from Cayu Cloud. Both need `schema_version = 2`, and `home` or `"cloud"`
  must be in the deployment root's `cayu-cloud.toml`. `home` and each public
  path must be a same-host path starting with `/`; `cayu cloud deploy` refuses
  anything else with `manifest_invalid`. An Agent that declares nothing keeps its
  own sign-in. `cayu cloud init` writes `[sign_in]` with no `home`: `mode = "cloud"`
  when `cayu serve` uses `cayu.server.environment_auth:OPERATOR_BASIC_AUTH`, and
  for a worker; `mode = "own"` for a public service (`service_factory`), a project
  with an auth target of its own, or the generated `server_auth.py`. The init
  result reports the mode as `sign_in`. Cayu Cloud acts on these settings once
  its router sign-in ships.
- The bundled `/cayu/` UI is now called the Developer dashboard, locally and on
  Cayu Cloud, and an application's registered agents are called specialists in
  its pages, CLI output, error messages, generated project guidance and docs.
  The Agents page is now Specialists, the Dashboard page is now Overview, and the
  sessions, usage and New Run filters and selectors are labelled Specialist.
  Python names (`CayuApp`, `register_agent`, `AgentSpec`), API fields, `/agents`
  routes and the `CAYU_OPERATOR_*` login settings are unchanged. Browser
  automation that finds dashboard elements by the old "Agents", "Agent" or
  "Dashboard" labels needs the new names.
- Fix: a Docker egress container could reach the Docker host through its
  internal network's gateway address, so a host service listening on all
  interfaces was reachable from a hardened guest. `DockerEgressAdapter` now
  creates its networks with `com.docker.network.bridge.inhibit_ipv4=true` and
  without IPv6, so the host has no address on them. With
  `workload_restrictions`, the adapter also checks the live network and probes
  from the guest's network namespace, at creation and after an authority
  cutover, and refuses the runner if the host may be reachable. The probe runs
  from the sidecar image, so a custom `sidecar_image=` must provide `timeout`,
  `socat` and `awk`; one that lacks a tool is refused with
  `egress_probe_tool_missing` naming it, not `egress_host_reachable`.
  Allowlisted hosts still work through the broker.
- Smoother hardened Docker egress. `DockerWorkloadRestrictions` sorts its tmpfs
  mounts by target instead of rejecting another order. A `DockerTmpfsMount` you
  add stays `noexec` unless it sets `noexec=False`; set that on a resized mount
  that holds a virtual environment, as the default `/tmp` and `/workspace`
  mounts do. When a guest's temporary storage cannot hold a streamed workspace
  archive, the guest stages it in memory if it is at most 128 MiB and the
  guest's memory limit leaves room for twice its size; otherwise it fails with a
  clear error before reading the stream. The runner from
  `VirtualEgressEnvironmentFactory` now has `exec_stream`, reports binary
  streams through `binary_stream_capability()` when its backend supports them,
  and forwards the backend's `name`. `DockerEgressAdapter` pins its default
  socat sidecar by digest (`DEFAULT_SIDECAR_IMAGE` in
  `cayu.egress.docker_adapter`). The untrusted-code guide explains how to supply
  that image offline and why `memory_bytes` must stay below the memory the
  Docker engine has.
- A timed-out or cancelled Docker command can stop without removing its
  container. `DockerCodingEnvironmentFactory(command_cleanup="command_or_sandbox")`,
  and the same `timeout_cleanup` and `cancellation_cleanup` value on strict
  `DockerRunner.create` and `DockerRunner.reconnect_strict`, stops the command's
  whole process tree and keeps the container when Cayu can verify the stop, and
  removes the container otherwise. The default stays `"sandbox"`, which always
  removes the container as before, so sessions saved by 0.13.0 keep their
  configuration fingerprint; only `"command_or_sandbox"` changes it. Shell
  commands under an evidence-bearing runner with `python3` admitted now also run
  under the Python supervisor, which adopts every orphaned descendant. To verify a
  stop, an observer run as UID 0 reads `/proc` and finds that supervisor by the
  launch arguments the host recorded, a helper signals it, and the observer
  confirms that it and every orphan started since are gone; nothing the command
  can write counts as evidence. The
  container is removed whenever that cannot be shown, including for runners
  without the supervisor or whose restrictions allow a writable root, set-UID
  programs or added capabilities. A command with a durable receipt always
  removes the container under either setting, and inside an app's tool call
  `run_command` and `run_check` always have one, so the kept container applies
  to `ExecCommandTool`, direct `DockerRunner.exec`, and those tools called
  outside an app. `confirmed_cancellation` reports `command_tree_cleanup` and
  `receipt_command_tree_cleanup: false`, and `exec_command` says whether the
  command was stopped or its sandbox removed.
- `OpenAIProvider` accepts a `base_url` that ends in `/v1`, the form the
  OpenAI SDK's `OPENAI_BASE_URL` uses. It used to add its own `/v1` on top and
  send requests to `.../v1/v1/responses`; now `https://host` and
  `https://host/v1` both reach `https://host/v1/...`. `ChatCompletionsProvider`
  still takes the base with its version path (`https://host/v1`), and now reads
  a bare `https://api.openai.com` as `https://api.openai.com/v1` instead of
  posting to a path OpenAI doesn't serve. The providers guide says which form
  each one expects.
- `CayuApp` wires `cayu.human_attention_handoff` by itself when
  `CAYU_ATTENTION_HANDOFF_URL` and `CAYU_ATTENTION_HANDOFF_TOKEN` are set, as Cayu Cloud
  sets them for every Agent: every approval, question and recovery item is handed to
  the receiver with no application code, and the server runs its repair loop. Pass
  `CayuApp(human_attention_handoff=...)` to configure it in code, and read the handoff an
  application owns from `app.human_attention_handoff`; an application that already puts the
  handoff's sink in `event_sinks` keeps owning it, and passing both is refused. Without
  either variable nothing changes. Pass a disabled `HumanAttentionHandoff(None)` to opt an
  application out; Runtime does this for its judge, replay, acceptance, benchmark and
  campaign apps. The handoff also skips eval trials, sessions whose metadata sets
  `cayu:attention_handoff` to `false`, and every session created under either (Runtime
  copies both marks to each subagent and fork), so eval cases a server runs inside the
  deployed app never reach the receiver. Leave the variables out of separate evaluation
  processes and coding workspaces.
- `CayuApp()` now fails at construction when only one of `CAYU_ATTENTION_HANDOFF_URL` and
  `CAYU_ATTENTION_HANDOFF_TOKEN` is set, instead of starting without the handoff. Set both or
  neither.
- `HumanAttentionHandoff.bind` refuses a second, different `CayuApp`: one handoff reports one
  application's sessions.
- Settle approvals, questions and knowledge proposals from one inbox, and see
  recovery items there. Recovery items must be settled in the Developer
  dashboard. A decision made in Cayu Cloud, the agent's own app or the Developer
  dashboard shows as settled in the other two and names the person.
  `GET {api}/inbox` lists what the agent is waiting on a person for, with a
  cursor; `GET {api}/inbox/{item_id}` reads one item's state wherever it was
  settled; `POST {api}/inbox/{item_id}/settle` approves (optionally with changed
  arguments), denies, answers, keeps or drops as the authenticated caller.
  `client.js` gains `listInbox`, `getInboxItem`, `settleInboxItem` and
  `watchInbox`, and `create_server` and `mount_cayu` take an optional
  `inbox_access` rule that decides who may see and settle each item.
- The inbox pages to its end with no configuration, `cayu serve` included. A
  caller no inbox access rule limits gets plain keyset cursors that work on any
  worker. A caller the rule limits reaches its own items however many of other
  people's come first: `GET {api}/inbox` and `GET {api}/pending-actions` return a
  sealed cursor (AES-256-GCM, bound to the caller and the listing, valid for 15
  minutes) instead of stopping. `inbox_cursor_key` on `create_server`,
  `mount_cayu` and `create_router` is optional; without it the server generates a
  key when it starts, so a sealed cursor gets 422 after a restart or on another
  worker. Restart the listing from no cursor, and pass the same key to every
  worker that serves an inbox with an access rule. When a later page's cursor
  gets 409 or 422, `client.watchInbox` starts that refresh over from the first
  page once, without repeating items; if the restarted listing is refused too,
  the watch stops and reports the error through `onError`.
- A task handled by `run_task_worker` no longer stays `claimed` forever when its
  handler catches failures and retries runs that are not attached to the task.
  With `execution_timeout_s` set, the worker refuses new runs at the limit,
  cancels the handler after `execution_grace_s`, and fails the task with the IDs
  of the sessions the call started. A task with a `TaskRetryPolicy` records a
  retryable failed attempt instead, a pending cancellation still settles as
  cancelled, and a restartable task is not requeued. A handler that ignores the
  cancellation keeps its lease, and its task shows a cancellation request with
  code `task_handler_timeout`. The limit also ends the drain after an operator
  cancels the task or the worker is cancelled, which used to wait for such a
  handler forever. `cayu.deadlines.HandlerTimeLimit` is the same limit for a
  hand-written worker, and `current_handler_time_limit()` lets a handler see
  that it has passed. The long-running guide's "Time limit for worker runs"
  section now shows the shape most handlers use (unattached runs, deliver, then
  complete) and says which limit ends what.
- Every built-in tool except `subagent` with a foreground child declares a
  terminal payload bound, between 64 KiB and 1,984 KiB, and its constructor takes
  `max_terminal_payload_bytes=` to set or tighten it. A deferred round of those
  tools no longer takes the process-wide exclusive lease, so one long
  `exec_command` round can't hold every other session's rounds. A round that
  includes a foreground `subagent` still takes it unless the application sets
  `max_terminal_payload_bytes` on `SubagentTool`. Most built-ins cut a larger
  result to fit, with a visible notice (`terminal_payload_truncated`), instead
  of failing; the runtime contract lists the ones that never cut. Recovery has no invocation
  registry to redact with, so it never cuts text again: a recovered `run_command`
  or `run_check` result comes back unchanged under the same bound, and one that no
  longer fits because the bound was lowered omits both output previews
  (`recovered_output_omitted=true`). A recovered `apply_patch` result lists its
  leading operations the way a live one does (`manifest_truncated`), or keeps
  only its short outcome fields when not even that fits.
- `BrokeredSandboxCodingEnvironmentFactory` commits each copy-in to an
  ephemeral local Git repository in the sandbox, as the Docker coding factory
  does, so coding agents see their changes as a diff. Pass `git_baseline=False`
  for an image without `git`. In both factories, `git add` and `git commit` now
  get 60 seconds plus 0.25 seconds per MiB and 10 seconds per thousand files
  copied in, at most 30 minutes, instead of a fixed 60 seconds.
- A brokered sandbox can take a real checkout. When Cayu Cloud's sandbox record
  offers staged copies (`staged_copies`), `BrokeredSandboxWorkspace` moves a tree
  or a file larger than one 8 MiB archive as one copy through a signed storage
  URL, checked by size and SHA-256, and `BrokeredSandboxCodingEnvironmentFactory`
  accepts `transfer_limits.max_file_bytes` up to 64 MiB; at setup it refuses and
  destroys a sandbox whose staged copies can't carry that size. Without the
  offer, copies use the archive routes as before. `SandboxBrokerClient` gains
  `copy_in` and `copy_out` (and the steps under them), and
  `BrokeredSandboxRunner.copy_in` and `copy_out` wrap them so an Agent can copy a
  tree that includes `.git` itself. Requests to the signed URL never carry the
  broker credential, and nothing in the sandbox receives the URL. A broker outage
  during a staged copy is retried until the copy's own deadline instead of
  poisoning the runner, a seekable archive is uploaded without a second host
  copy, and a copy-back over the sandbox's staged-copy limits names those limits.
  New exports: `SandboxCopy`, `SandboxCopyFailedError`, `SandboxSignedTransfer`
  and `SandboxStagedCopies`.
- `BrokeredSandboxRunner` implements `RunnerInteractiveProcessCapability` over
  Cayu Cloud's interactive sandbox commands, so `runner_agent_launch` can run
  Claude Code or Codex in a sandbox brokered by Cayu Cloud. Stdin and stdout
  cross the broker as offset-addressed requests that are safe to retry, and
  closing a process returns once the broker confirms its whole process tree
  has exited. `SandboxBrokerClient` gains `write_command_stdin`,
  `read_command_stdout` and `start_command(interactive=True)`. The runner offers
  the capability only when the sandbox record sets `interactive_commands`
  (new on `SandboxRecord`), which needs a Cayu Cloud whose broker supports
  interactive commands. Against any other Cloud only `runner_agent_launch` is
  refused, before anything starts, with a message saying the Cloud must
  advertise `interactive_commands`; other brokered sandbox use is unaffected.
- `runner_agent_launch` sets the guest's `HOME` in the command it starts
  instead of in the process environment, because a runner may own that
  variable; a brokered sandbox refuses it. The guest sees the same `HOME`.
- Fix: a closed or poisoned runner was admitted at the next pre-exposure check
  while its evidence was still fresh, and then failed every tool call; once the
  evidence expired the session failed as `stale_evidence`. The check now reads
  the runner's lifecycle first and refuses it as closed or poisoned. A brokered
  runner whose lease was lost, or whose sandbox stopped being ready, is now
  poisoned instead of closed, so it is refused as `runner_poisoned`.
- Fix: a factory that wrapped Cayu's Docker coding factory and nested its
  metadata lost the allocation identity, so recovering a lost model call
  failed. `EnvironmentFactoryResult.allocation_fingerprint` now carries it as a
  typed field that wrappers pass through. Each identity is checkpointed with a
  digest of the reconnect metadata beside it, so one left behind when a 0.13.0
  process replaced the allocation, as in a mixed-version deployment, is ignored
  instead of failing reconnect.
- A long conversation uses about a third less CPU per turn: a validated
  invocation receipt ledger is reused instead of validated again on every read,
  and canonical JSON is encoded in C. The process-local cache keeps only the
  latest ledger of each session and at most 8 MiB of ledger JSON. Durable
  formats and recovery are unchanged.
- The built-in `search_text` and `read_file` tools accept the calls that models
  which fill in every schema field send. Release 0.13.0 added batched forms to
  both tools and its notes left them out: `search_text` takes `patterns` (up to
  10 regexes; a line matches any of them) next to `pattern`, and `context_lines`
  in content mode. `read_file` takes `files` (up to 20 text files, each with its
  own `offset` or `start_line` and `end_line`) next to `path`, and `start_line`
  and `end_line` for a single file. On 0.13.0 a call that sent both forms failed
  with `invalid_arguments`, even when both named the same target, so such a
  model could not search or read any file. Now a `pattern` repeated in
  `patterns`, a `path` that is empty or names a `files` entry, an empty
  `artifact_id`, and a top-level range that matches the entries are accepted. A
  top-level range also applies to entries without their own, and `pages`,
  `image_region` and `max_attachment_bytes` are ignored for a batch. Forms that
  name different targets are still rejected, with a message saying what to
  send, and tool policy still checks every pattern and file before the call
  runs. The schemas stay flat objects, since Anthropic rejects `oneOf` and
  `anyOf` at the top of a tool's input schema and OpenAI-compatible backends
  differ in what they keep. They now allow a blank `pattern` and an empty
  `patterns` or `files`, which the tools read as left out.
- Delete finished sessions from a long-running app with
  `CayuApp.delete_session(session_id)`. It runs the same closure as
  `DELETE /api/sessions/{id}`, which now calls it, and by default accepts only
  completed or failed sessions. `InMemorySessionStore` now stays bounded when
  sessions are deleted: it drops a closure's progress record and the session's
  public aliases once the session is gone, and keeps at most
  `closure_receipt_limit` closure receipts (10,000 by default), evicting the
  oldest. Eviction drops erase replay evidence and frees only the standalone
  session-store reservation. App run and fork admission still refuse IDs retired
  by task-store deletion claims; use fresh IDs with dependent stores. SQLite
  and Postgres receipt retention is unchanged.
- `cayu check` no longer reports ordinary declarations as import side effects.
  Its import-safety analysis now accepts more declarative forms, among them
  Pydantic `Field(...)` and `PrivateAttr(...)` defaults, lambdas for
  `default_factory`, quoted forward references, `@model_serializer` and
  `@field_serializer` with literal options, `@dataclass` with literal options,
  and `datetime(...)` with integer literals. `cayu guide applications` lists them all. Each
  cause is reported once: a use of a failing definition is no longer a finding
  of its own, though it still blocks importing the application. A base class
  that is inert but cannot be inherited from, such as one with
  `__init_subclass__`, is reported once with the reason
  `unproven_base_definition`, and the `unproven_class_base` finding no longer
  carries `blocking_modules` or `blocking_module_count`.
- Fix: portable component materialization could acknowledge a published
  component before its files, receipt and directory entries were flushed, and a
  retry of a retained result verified its bytes without finishing an uncertain
  publication. `PortableAgentSnapshotComponentProvider` now flushes them before
  returning from a fresh publication or an exact recovery, and checks the named
  files around those barriers. The root `.cayu-materialization.json` path is
  reserved for the receipt: a package that declares it is refused with
  `materialization_reserved_path` before any filesystem change.
- Fix: a filesystem snapshot object write could acknowledge a rename before its
  directory entries were flushed, and an exact retry returned without flushing
  the object it found. Both paths now flush the object, its shard, the objects
  directory and the store root before returning, and an interrupted object
  directory creation is recovered.

## v0.13.0

Upgrade: rebuild Lambda MicroVM images from this release's sidecar
(`cayu lambda-microvm sidecar export`). `LambdaMicroVMRunner` now requires sidecar
protocol 6 and refuses an image built from an earlier release at readiness.
Storage revision 124, compatibility floor 124, server contract 49 and manifest
schema 17 are all unchanged.
Check the breaking change below if you catch `ModelStreamDeadlineError` from
`app.run` or `app.resume`.

### Breaking changes

- A model stream that hits its idle or absolute deadline on an ordinary assistant
  turn now fails the session instead of leaving it `running`. `app.run` and
  `app.resume` yield `interaction.failed` and `session.failed` rather than
  raising `ModelStreamDeadlineError`, and a linked task fails. The in-flight
  stage is settled as `provider_effect_outcome_unknown` with its reserved budget
  charged in full, and the request is never sent again. The `session.failed`
  payload carries the deadline evidence and `provider_effect_outcome: "unknown"`.
  Before, these sessions stayed `running` until incomplete-session recovery and
  explicit stage settlement. Provider-operation stages, contracted tasks and
  combined failures keep that fence and still raise. A `model.http_cleanup`
  receipt for a response that closes after the session failed is no longer
  written.

### Changes

- Dashboard ejection cleanup checks that a pinned directory still occupies its
  claimed path before deleting its contents. If the directory is displaced,
  cleanup stops and preserves the recoverable tree regardless of filesystem
  enumeration order.

- The Lambda MicroVM command sidecar closes each command's pipes and releases
  its process as soon as the command finishes, instead of holding them until
  the result expires five minutes later. Sustained command traffic, such as a
  long coding turn, no longer exhausts the sidecar's file descriptors and fails
  commands with `OSError: [Errno 24] Too many open files`.
- Workspace revision observations made from a tool, such as `run_check`, hash a
  runner workspace in one guest operation instead of listing it and reading
  every file. File hashes are taken from the files' own bytes, as in direct
  observations of the same workspace.
- `cayu guide external-agents` now ships with the package. It starts with a
  complete example that runs Claude Code through `cayu[claude-agent-sdk]`, or
  Codex through `cayu[codex]`, as a Cayu session with recorded tokens and cost, a
  deadline, a USD cap and secret scrubbing, and says what the launcher needs
  today. The README extras table now lists both extras.
- `run_task_worker` takes `execution_timeout_s` to bound the runs each handler
  call starts. A hung run ends `session.interrupted` with `limit_reached`, an
  attached task fails with `ExecutionDeadlineExceeded` instead of staying
  `claimed`, and a retry in the same call is refused. A `RunRequest` with its
  own `execution_deadline` keeps it, and resumed sessions keep their stored
  deadline. The default stays `None` because the deadline also counts time
  paused for a person. `cayu.deadlines.default_run_deadline(...)` applies the
  same default to runs started outside the worker. The long-running guide and
  the generated timer worker now set a limit.
- Run untrusted code locally in a hardened container with allowlisted egress:
  `DockerEgressAdapter(workload_restrictions=DockerWorkloadRestrictions())` with
  `VirtualEgressEnvironmentFactory`. `DockerRunner.create` now accepts
  `workload_restrictions` without `image_identity`, on any network; it verifies
  the live container and runs Cayu's own guest helpers and `setup_commands` as
  the restricted user. Such containers report `guest_privilege_containment` and
  `unprivileged_guest` as available and still report `untrusted_code_isolation`
  as unsupported, because they share the host kernel. Strict, evidence-bearing
  Docker creation still requires `network="none"`, and Docker egress reconnect
  refuses `workload_restrictions`. `cayu guide untrusted-code` explains which
  path to use locally and in production.
- A `DockerTmpfsMount` with `noexec=False` (the `/tmp` and `/workspace`
  defaults) is now mounted executable. Docker mounts tmpfs `noexec` unless told
  otherwise, so these mounts used to be non-executable despite the setting.
  Containers created before this change still verify on reconnect.
- Add `runner_agent_launch`, which runs Claude Code or Codex through the external
  agent adapters inside any runner that can open interactive processes, with no
  Docker daemon. Runners expose this through the new provider-neutral
  `RunnerInteractiveProcessCapability`, and `LambdaMicroVMRunner` is the first
  implementation: sidecar protocol 6 streams a command's stdio and runs it in its
  own PID namespace, so closing it confirms every descendant has exited.
  `docker_agent_launch` remains available, and the external-agents guide now
  explains how to write your own launcher.
  Failed interactive starts retain their process cleanup handles when cancellation
  is unavailable, so external runs cannot settle before cleanup is confirmed.

## v0.12.1

Upgrade: no storage migration is needed from 0.12.0. Allow for batched display
deltas and handle session failure if a tool round waits ten minutes for capacity.
Storage revision 124, compatibility floor 124, server contract 49 and manifest
schema 17 are all unchanged.

### Breaking changes

- Text and readable reasoning deltas are now batched before durable publication.
  The first delta is immediate; later batches flush at 4,096 characters, on the
  first arrival at least one second after the previous publication, or at a
  semantic boundary. An indivisible larger provider chunk remains intact.
  Consumers must not depend on one event per provider chunk. Completed
  transcript text, signed thinking boundaries and usage accounting are preserved.
- A tool round waiting for terminal-publication capacity now fails with
  `ToolRoundAdmissionTimeoutError` after 600 seconds, before any of its tools
  run, instead of waiting indefinitely. A warning is logged after 60 seconds;
  `session.failed` records content-free capacity counts when the wait expires.

### Changes

- Keep sibling tool rounds in queue order so overlapping siblings cannot starve
  unrelated work, while allowing nested rounds to proceed without deadlocking
  their parents. Cancelled rounds with no staged results close promptly.
- Keep task workers running while acknowledgements settle slowly, and allow
  Docker recovery to settle a lost model call after its container is disposed.
- Add brokered sandbox coding environments with bounded command execution,
  lease renewal and workspace synchronization.
- Reduce repeated JSON validation and copying while preserving mutation
  isolation, and support large filesystem identities in local admission.
- Enforce fork input caps across the complete request, including structured
  output and provider options.
- Accept async `aclose()` resources in `CayuApp(owned_resources=...)`, including
  built-in model providers. Resources with an async `close()` retain that path.

## v0.12.0

Upgrade: stop every 0.11.x process that writes to or claims from the store,
back the store up, and run `cayu storage migrate --acknowledge-breaking 121
--acknowledge-breaking 122 --acknowledge-breaking 123 --acknowledge-breaking 124`
before starting 0.12.0. Then check the breaking changes below if you catch
`ExecutionDeadlineExceeded`, rely on the default step cap for task-backed runs,
run the Lambda MicroVM sidecar, or use `cayu cloud deploy --no-promote`. Storage
revision 124 (was 118), compatibility floor 124 (was 115), server contract 49
(unchanged), manifest schema 17 (unchanged). Existing sessions continue without
an `ExecutionProfilePolicy`; the runtime-only profile change is adopted on resume
as before.

### Breaking changes

- Storage revisions 121, 122, 123 and 124 are breaking writer boundaries. They
  add restartable-task policy, retired-session fences, durable retention epochs
  for session abandonment, and task concurrency keys, and every task claimant
  must understand them. Migrate session and task stores with all 0.11.x
  processes stopped; 0.11.x writers must not run against an upgraded store, and
  rolling back needs a database restore. Revisions 119 (tool authorization
  grants) and 120 (PostgreSQL agent snapshots) are additive.
- An admitted run whose execution deadline expires now ends normally with
  `session.interrupted` (`reason="limit_reached"`, `limit="execution_deadline"`)
  after its cleanup joins, instead of raising `ExecutionDeadlineExceeded` from the
  iterator. Read the terminal event instead of catching the exception.
  Pre-admission expiry and lower-level deadline scopes still raise, and a
  deadline a tool opens for its own work still fails only that tool call.
- Task-backed SDK runs no longer get the implicit 64-step cap. Explicit request
  and application caps still apply, HTTP runs and product services keep the
  application cap (64 by default), and sessions keep the cap they recorded. Set
  `max_steps=64` on task-backed requests to keep the old bound.
- Security fix: the Lambda MicroVM sidecar applies an agent command's
  environment only after the network-namespace entry and privilege drop. Before,
  the root-owned launchers inherited variables such as `LD_PRELOAD`, so anyone
  who could set an agent command's environment could run code as root in the
  guest. Agent commands whose program or environment variable names contain `=`
  are now refused. Rebuild sidecar images from this release's manifest.
- `cayu cloud deploy --no-promote` now stages a candidate release that Cayu Cloud
  builds and smoke-tests but publishes only on `cayu cloud deployment promote`,
  and it requires `--evaluated-against DEPLOYMENT_ID|none`. Before, Cloud
  published the release anyway. Against a Cloud without candidate releases it
  exits `2` with `candidate_unsupported` and deploys nothing.
- Some limits are now checked where a value is admitted instead of failing
  later in the run. `ArtifactExternalizingToolResultPolicy` rejects
  `max_inline_bytes` above the 64 KiB projection ceiling; egress policies reject
  operation, destination and denied-prefix lists over their limits when built;
  strict hosted Tool Search raises a size error before the session exists; and a
  run whose request budget limits plus a copy of every reserving policy limit
  exceed 1.5 MiB is rejected when its execution profile is resolved, even on a
  provider that would not have copied them.
- Fork controllers are new in this release; this only affects code written
  against development builds. `ForkController(allow_model_runs=True)` now
  requires `fork_budget_limit`, a hard session-scoped `BudgetLimit` with a
  `reservation`, and with a durable session store the app needs a durable budget
  ledger. Provider-hosted tools cannot be named in `host_tools`, and a capped
  fork needs a provider that declares `ModelProvider.output_token_option_path()`.
  Environment enrollment with `CAYU_FORK_CONTROLLER_ALLOW_MODEL_RUNS=true` also
  needs `CAYU_FORK_CONTROLLER_FORK_BUDGET_USD`,
  `CAYU_FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS` and
  `CAYU_FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS`.

### Changes

#### Approvals and supervision

- Approve a tool call with changed arguments. `ToolApprovalRequest.arguments`
  (`arguments` on `POST /api/tool-approvals/resolve`) carries replacement
  arguments, at most 64 KiB, for an approve decision. They are checked against
  the tool's schema and re-authorized on the run's own context before the
  decision is accepted; an edit the policy would not allow under the same gate
  is refused with `ToolApprovalArgumentsRefused` and the approval stays pending.
  The approved arguments are stored before dispatch, so they run exactly once
  across restarts and lost acknowledgements. `tool.call.approved` records
  `arguments_revision`, the terminal publishes `approved_arguments`, and every
  result of that call tells the model a person changed it, including results
  recovered from a receipt. See
  [tool policy](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/runtime-contracts.md#toolpolicy).
- Add reusable tool authorization grants. `ToolAuthorizationGrantPolicy` wraps
  any `ToolPolicy` and turns `require_approval` into `allow` only for a call that
  matches an active grant bound to the same agent, environment, workspace and
  principal; workspace grants need a workspace the application named. It never overrides a denial, never grants mandatory
  controls, supports sampled review, and records every use before allowing.
  `ToolAuthorizationGrantService` creates grants from pending approvals and
  activates them only after the runtime durably approves the call. In-memory,
  SQLite and PostgreSQL stores are included (storage revision 119), and
  `create_server(..., tool_authorization_grants=...)` mounts opt-in routes under
  `/api/tool-authorization-grants`. See
  [tool authorization grants](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/tool-authorization-grants.md).
- Query supervision events across sessions with
  `SessionStore.query_supervision_events(SupervisionEventQuery)`,
  `CayuApp.query_supervision_events`, scoped access and
  `POST /api/supervision-events/query`. Each record is one settled human touch
  (`approve`, `edit`, `deny`, `expire`, `answer`, `recover`, `interrupt`,
  `steer`) in durable order, filtered by time window, session filters, kinds,
  actor sources, execution profile fingerprint and Release. Records name the
  human-attention request they settled, the authorization grant they created or
  sampled, and the joined model-step usage; `price_supervision_events` prices
  them. Applications can declare an edit they made outside Cayu with
  `approval_revision_metadata`. Background subagent interrupts that cascade
  from a parent interrupt carry `interruption_origin="background_cascade"`, so an
  operator interrupt counts once. Memory, SQLite and PostgreSQL stores support
  the query with no migration.
- `GET /api/human-attention/{attention_id}` reports the settled state of a
  human-attention request (`active`, `resolved`, `cancelled`, `superseded`,
  `expired`, `unavailable`) without request content, scoped to the caller's
  verified tenant.
- Record which Release each run came from. A host states the Release a process
  runs with `CAYU_RELEASE_ID` and optionally `CAYU_RELEASE_SNAPSHOT_ROOT`, or with
  `CayuApp(release_identity=...)`; when both are set they must agree. The process
  records it as `release` on `session.started`, `session.resumed` and every
  `model.started`, so a session resumed after a rollout reports the Release of
  each part of its work. Supervision events report `release_id` and
  `release_snapshot_root`, and `SupervisionEventQuery.release_id` filters by
  Release. Cayu never acts on the Release. `cayu serve` labels Evals results with
  the same id, and an invalid `CAYU_RELEASE_ID` fails application construction.
  See [release identity](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/runtime-contracts.md#release-identity).

#### Fork controllers

- Let an enrolled outside controller, such as a supervisor, fork a host session
  with its own instructions, memory and MCP-served tools through a fork overlay,
  without shipping controller code to the host or changing the source session.
  Hosts enroll it with `ForkController` and `CayuApp.enroll_fork_controller`;
  `CayuApp.fork_controller_access(subject)` is the only entrance that attaches an
  overlay, and `create_fork_controller_router` serves it over HTTP. Controller
  forks hold only the host tools named in `ForkController.host_tools` (none by
  default), and `ForkControllerBearerAuth` authenticates controllers from token
  digests. See [fork overlays](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/fork-overlays.md).
- Controllers can read the sessions, events and supervision events of the agents
  they are enrolled for and of their own forks, through
  `/fork-controller/sessions`, `/fork-controller/events/query` and
  `/fork-controller/supervision-events/query`. Reads carry stable correlation
  ids keyed from the host's alias keyring, so a reader can pair each start with
  its terminal without seeing private ids. Sessions written before this release
  are placed in their lineage at read time; no migration is needed.
- Enroll a controller from the environment. When `CAYU_FORK_CONTROLLER_NAME` is
  set, `create_server`, `mount_cayu` and `cayu serve` enroll that controller for
  `CAYU_FORK_CONTROLLER_AGENTS`, authenticate it with the digests in
  `CAYU_FORK_CONTROLLER_TOKEN_SHA256`, and serve its routes at
  `<api path>/fork-controller`. Malformed configuration stops the server from
  starting. See [enrolling from the environment](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/fork-overlays.md#enrolling-from-the-environment).
- Controllers run their forks' models only when enrolled with
  `allow_model_runs=True`, and every fork is held to the controller's
  `fork_budget_limit` before each model step, compaction and auxiliary call,
  whoever starts the run. Output is capped through the adapter's output-token
  option and oversized input is refused before dispatch. See
  [running forks](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/fork-overlays.md#running-forks).
- Optionally cap what all of a controller's forks spend together with
  `ForkController(total_budget_limit=...)`, a hard `BudgetLimit` of the same
  shape as the per-fork cap. Every session in the controller's fork lineage
  reserves against one ledger entry for the total, so concurrent forks cannot
  overshoot it, and the check before each step counts the whole lineage's
  spend. Set the total before the forks run models: if a session in the lineage
  has a model attempt that did not reserve against it, the controller's forks
  fail with `ForkControllerDenied`. `SessionStore.read_cost_accounting` takes
  `fork_lineage_owner` for the same reading on every built-in store. From the
  environment, set `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_USD`. See
  [a total across the controller's forks](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/fork-overlays.md#a-total-across-the-controllers-forks).
- MCP tool adapters with an explicit `connection_id` now have a portable
  execution-profile identity, so MCP-backed sessions can resume in a new process
  without adoption. Sessions started before this release keep their
  process-local baseline.

#### Tasks, workers and sessions

- Add `send_turn` and `TurnRequest` for applications that create or continue a
  conversation and await one result. Creation races and session replacement keep
  native admission checks, and `ResumeRequest.expected_run_epoch` makes a resume
  conditional, raising `SessionRunFenced` when another process continued the
  session first. `RunOutcome` now reports invocation usage, model identity,
  public tool-call summaries and interruption information, and public tool
  lifecycle events carry a correlation handle that groups one call's start and
  terminal. See the
  [terminal-turn contract](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/runtime-contracts.md#terminal-turn-convenience).
- `max_steps=None` is an explicit unlimited allowance. `RunLimits(on_limit="finish")`
  reserves one structured-answer step near a time, cost, token, tool-call or step
  limit; ordinary tools are withdrawn for that step and existing deadlines and
  budgets stay in force. Limit interruptions report whether structured output is
  still pending. See
  [run limits and finishing](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/runtime-contracts.md#run-limits-and-finishing).
- Expired task runs keep exact receipt and manual user-input recovery for tools
  that already started. Recovery settles the recorded outcome without running
  sibling tools or another model step, and the task stays failed.
- `run_task_worker(..., concurrency=N)` handles several durable tasks at once,
  each slot with its own lease renewal and cancellation settlement.
- Add optional task concurrency keys. Workers skip jobs whose key already has a
  live lease, so unrelated work runs without occupying waiting slots; retry and
  continuation claims keep the same exclusion.
- Add opt-in restartable queue jobs (`TaskCreate.restartable`). On worker
  shutdown, cancellation cleanup finishes under the renewed lease before the task
  returns to pending; a restartable task running as the continuation of an
  interrupted session is cancelled instead. Operator cancellation and lost
  ownership never become automatic retries. Custom workers can use
  `requeue_restartable_task` after proving quiescence.
- `reconcile_abandoned_task_cancellation` settles an ordinary task whose worker
  died while its cancellation was draining. See
  [when a worker dies mid-task](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/triggering-runs.md#when-a-worker-dies-mid-task).
- `CayuApp.abandon_session(session_id)` ends a session that stopped on an unknown
  external tool outcome and that the application will never continue, and
  releases its environment. Unknown effects stay `outcome_unknown` and are never
  dispatched again; the session moves to `failed` with `error_type`
  `SessionAbandoned`, and it refuses while any of the session's tasks is not
  terminal. Abandonment freezes the session's task set, so later task creation
  and attachment are refused. `recover_abandoned_sessions(abandon_sessions_of_terminal_tasks=True)`
  does the same during the sweep. A custom task store must support session
  closure claims and opt into `supports_session_retention_epochs` to abandon.
  Abandonment also ends a round whose unknown outcome is held by a resolved
  approval or an answered `ask_user` pause, together with its gate, so the gate
  cannot be resolved afterwards, and the sweep reaches the previous session of a
  restarted task once that task is terminal. A session still waiting on a
  decision or an answer is never abandoned, and neither is a parent while its
  foreground child still awaits a human decision.
- Task-backed product services take `execution_timeout_s`, and services
  generated by `cayu new` set ten minutes. Expiry fails the task and product
  operation after cancellation cleanup and keeps recovery evidence on the
  session; the dashboard labels the outcome timed out. The framework default
  stays unlimited.
- Restart recovery logs one info-level side-effect summary per session and
  sweep, with acknowledged, pending, skipped and timed-out claim counts.
- A recovery observer that loses a race with another recovery owner now skips
  the session instead of failing on the interaction the other owner closed.
  Only one allocation cleanup runs.

#### Budgets

- `BudgetLimit.usd(5)` is a one-line session spend cap priced by the bundled
  price book, and `PriceBook.with_prices(...)` overrides individual prices. See
  `cayu guide references#cost-control`.
- `open_application_stores` also builds a durable budget ledger in the same
  database (`ApplicationStores.budget_ledger`), and a `CayuApp` on those stores
  uses it unless it supplies its own, so `create_server`, `mount_cayu`,
  `cayu serve` and environment-enrolled fork controllers get durable
  reservations with no app code. `budget_ledger=False` builds none.

#### Environments, sandboxes and egress

- Add `SandboxCodingEnvironmentFactory` (`cayu.egress`), a provider-neutral
  coding environment that gives each session its own cloud sandbox, copies a
  `LocalWorkspace` in before the first tool call and copies changes back with
  revision checks. AWS Lambda MicroVM is the first adapter; another cloud plugs
  in through its own `SandboxEgressAdapter`. See
  [coding in a cloud sandbox](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/environment-factories.md#coding-in-a-cloud-sandbox).
- Add `OpenInternetEgressPolicy`, an explicit credentialless mode for isolated
  sandboxes that admits any public HTTPS host on port 443 through the egress
  proxy, so package installs and git fetches work without a host list. Private,
  loopback, link-local and metadata addresses, IP literals, other ports and plain
  HTTP are refused, and every request is audited. See
  [open internet egress](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/virtual-egress.md#credentialless-open-internet-for-isolated-sandboxes).
- Stream server-sent events and newline-delimited JSON through the egress proxy
  as they arrive instead of buffering the whole body, so long streamed model
  calls through virtual egress no longer hit the client's idle deadline. Policy
  checks, credential substitution, secret scrubbing and size limits still apply
  per chunk. See
  [streamed responses](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/virtual-egress.md#streamed-responses).
- Add `LocalWorkspaceEnvironmentFactory` for prepared per-request directories,
  with allowed-root checks and runner admission forwarding. See
  [per-request local workspaces](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/environment-factories.md#per-request-local-workspaces).
- Execution-admission errors name each tool and requirement, list alternatives
  and tell missing evidence from malformed evidence.
- Runner, E2B and Microsandbox workspaces default to the 4 MiB tool read limit
  instead of 256 KiB.

#### External agents

- Add optional external-agent adapters that record Claude Agent SDK and Codex
  runs as Cayu sessions and tasks, with usage, after-step budgets, deadlines,
  native approval and MCP bridges, and joined process cleanup. Install
  `cayu[claude-agent-sdk]` or `cayu[codex]` only when running a vendor harness,
  with a private model gateway and a whole-process sandbox. See
  [external agents](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/external-agents.md).

#### Storage and snapshots

- Add `PostgresAgentSnapshotStore`, so hosts that require PostgreSQL can
  capture, pin, read and collect agent snapshots (storage revision 120).
  `open_agent_snapshot_store` picks the SQLite or PostgreSQL store from
  `CAYU_DATABASE_URL`, and `open_application_stores(..., agent_snapshots=True)`
  adds one on the shared pool. Storage retention on PostgreSQL also keeps
  sessions, eval runs and artifacts that pinned PostgreSQL snapshots name.
- Agent snapshot materializations are no longer shared across authority scopes.
  Two scopes that registered the same snapshot content used to receive each
  other's materialization and overlays. The materialization scope now includes
  the requesting authority scope on every store, with no migration.
- Accept session ids up to 2,048 bytes everywhere they are admitted, and stop
  retention from ignoring references longer than 512 characters, which could
  delete data a long session id referenced.
- Bound tool-result content at the 64 KiB publication ceiling after every
  terminal-result policy, keeping redaction markers whole and the artifact
  readback instruction of externalized results.
- Recovery plans page every active task status instead of reading one page of
  1,000 tasks, so an active task behind newer finished ones is no longer offered
  for repair.

#### Projects, tooling and documentation

- `cayu new NAME --preset long-running` scaffolds approvals, external waits,
  reminder and deadline timers, a spend cap and restart tests, with a one-page
  `cayu guide long-running`.
- `cayu.testing.RestartHarness` runs a request until it pauses, restarts the app
  on the same durable stores and continues it, for restart tests. See
  `cayu guide restart-tests`.
- `ExecutionProfileMismatchError` explains what changed in each component class
  and what to run next, and `cayu execution-profile compare SESSION_ID` shows the
  stored and current identities side by side. See
  `cayu guide diagnostics#execution-profile-mismatch`.
- A project can declare its objectives and improvement evals in
  `[tool.cayu.improvement]` and a versioned objectives file, validated with
  `cayu objectives validate`.
- `VerifiedTaskWorker` takes `verifier_timeout_seconds` and
  `verifier_lease_seconds`.
- Adopt the [stability policy](https://github.com/cayu-dev/cayu/blob/v0.12.0/docs/stability.md),
  which sets what may change in patch and minor releases and requires the
  upgrade summary and breaking-changes heading in every release section.
- Fill in the PyPI summary, classifiers, keywords and documentation link, and
  open the README, `cayu guide` and generated `AGENTS.md` with what Cayu is.
- Cut per-step runtime CPU by avoiding repeated durable-JSON walks and
  fingerprint computation.

### Upgrade

- `cayu storage migrate` keeps a SQLite backup by default. On PostgreSQL, take
  an application-consistent backup first and pass `--backup-sha256` or
  `--backup-managed`. Cloud-hosted Agents pass the same four
  `--acknowledge-breaking` revisions to `cayu cloud deploy`.
- Materializations recorded before this release still begin trials and recover,
  but a new `materialize()` call for the same content starts a fresh scope
  instead of resuming the old one.
- Rebuild Lambda MicroVM sidecar images from this release's manifest.
- Task-backed jobs that relied on the 64-step default should set `max_steps`
  explicitly, and code that caught `ExecutionDeadlineExceeded` around an
  admitted run should read the terminal `session.interrupted` event instead.

## v0.11.4

Cayu repairs release qualification customization drift and keeps release publication checks deterministic.

- Accept an already-owned `RunLimits` scaffold import while preserving the qualification customizer's drift checks.
- Restore release-state verification for historical notes and prevent reuse of an already-published package version.

## v0.11.3

Cayu strengthens session lifecycle reporting, dashboard packaging, and guarded publication.

- Share typed pending-action headlines with lifecycle summaries and preserve interaction admission data across stores.
- Derive dashboard label limits from the Python owners and validate packaged dashboard artifacts with a pinned build toolchain.
- Harden guarded tree publication on container filesystems and improve session-store lifecycle conformance.

## v0.11.2

Cayu improves recovery across upgrades, bounds stalled task continuations, and
strengthens dashboard artifact validation.

- Back off repeated interrupted-task continuations that make no progress and
  fail stalled tasks at the configured limit. Pending approvals, user input,
  delegated actions, and manual tool recovery remain protected.
- Share evaluation authoring text limits between the server and dashboard, and
  reject missing or undeclared generated dashboard files during packaging.
- Reuse canonical collaboration contract bytes during preparation and improve
  in-memory session storage organization without changing public interfaces.
- Keep in-memory session creation state out of exception diagnostics.
- Existing sessions continue after a Cayu upgrade. When the only change to a
  session's execution profile is the `runtime` component, `resume` adopts it
  without an `ExecutionProfilePolicy` and records a system-attributed
  `session.execution_profile.decided` event (`cayu:runtime-upgrade-adoption:v1`).
  Before, every in-progress conversation was rejected with
  `ExecutionProfileMismatchError` until the application adopted the new
  profile. Applications with a configured policy keep deciding these changes; a
  policy that rejects them keeps sessions pinned. Other profile changes still
  need adoption. Execution-profile admission prediction gains an `adopted`
  outcome.
- A conversation whose process died mid-turn continues when a different Cayu
  build handles its next message. The takeover settles a lost model call from
  its durable record (terminalization), including after a completed tool round
  with a matching durable publication receipt. It closes a lost `NONE` or `IDEMPOTENT`
  tool call with the unknown-outcome result without replaying it, and the next
  turn adopts the new runtime. `EXTERNAL` calls keep their explicit
  reconciliation, which needs the build that started them.
- `CayuApp.recover_abandoned_sessions(inactive_for_seconds=3600)` recovers
  sessions left `running` by a dead process that no continuation has resumed,
  such as conversations an application finished from its own records after a
  crash. It uses paginated recovery for running and interrupting sessions,
  skips live owners, and returns per-session results. Ordinary model calls
  lost after dispatch are settled as unknown, including their reserved budgets,
  without calling the provider again.
  Applications that use `CayuApp` directly can call it at startup or on a
  schedule; `cayu serve` keeps its `startup_recovery_statuses` sweep.

## v0.11.1

Cayu refreshes bundled model metadata and pricing against official provider
sources so release artifacts pass the model-catalog freshness check.

- Correct Azure GPT-5.6 Sol prices and add published Vertex Batch cache-read
  prices for Claude Fable 5, Opus 4.8, Opus 5, and Sonnet 4.6. Earlier price
  schedules remain available for historical cost reconstruction.
- Remove deprecated Gemini 3.5 Flash from the bundled catalog and price book,
  matching Google's model documentation.
- Reorganize session execution and storage internals while preserving the public
  session-store interfaces.

## v0.11.0

Cayu adds managed process snapshots, opt-in storage retention, and execution-profile
inspection to help applications preserve and resume long-running work.

- Three fixes keep provider prompt-cache prefixes stable across calls.
  Automatic recall no longer removes an earlier interaction's memory block from
  the user message it was sent with, as long as that memory was dispatched and its
  knowledge is still current and visible in the request's access scope; it is
  rechecked at every new interaction, and dropped on forced compaction. The wrapped
  context policy measures that memory through the new
  `ContextRequest.place_runtime_context` hook, which places it on each candidate as
  the final request will; its estimates, provider counts and cache-prefix requests
  include it. The placements are kept under a new `automatic_recall_history`
  checkpoint root, and `AutomaticRecallContextPolicy(retain_earlier_recall=False)`
  restores the old behavior. Each `ContextExposure` lists the earlier receipts whose
  memory the attempt sent again in a new `carried_receipt_ids` field, also projected
  as `MemoryContextExposureAttribution.carried_receipt_aliases`.
  `register_agent(..., tool_exposure_mode="stable_catalogue")` sends the session's
  whole tool catalogue on every step and passes the exposed subset as the
  `callable_tool_names` request option, which OpenAI Responses sends as an
  `allowed_tools` tool choice; other providers see the full catalogue and the
  runtime still blocks calls outside the exposure. The OpenAI Responses and Chat
  Completions adapters send `number` schema bounds as floats, so `100.0` no longer
  reaches OpenAI as `100`. The late-system-message caching example gains a
  `recall_exposure` variant.
- Capture and restore explicitly managed processes and their owned workspaces on
  Docker and AWS Lambda MicroVM with `DmtcpExecutionSnapshotAdapter`. Durable
  snapshot records, compatibility checks, recovery, and resume validation protect
  the capture and restore lifecycle. This opt-in adapter requires a prepared image
  and does not capture arbitrary running commands or a complete VM. See
  [execution snapshots](https://github.com/cayu-dev/cayu/blob/v0.11.0/docs/execution-snapshots.md).
- Add opt-in retention for sessions, eval runs, artifacts, and workspaces through
  `StorageRetentionPolicy`, `CayuApp.apply_storage_retention`, and
  `cayu storage prune`. Dry runs report the proposed changes; applies preserve
  referenced or active work and record a durable audit. Retention is disabled by
  default. See [storage retention](https://github.com/cayu-dev/cayu/blob/v0.11.0/docs/storage-retention.md).
- Inspect stored and candidate execution profiles through the Python API,
  `include=execution_profile` on session and pending-action listings, and
  `cayu execution-profile candidates|predict`. Predictions account for the
  session's continuation boundary, environment, model target, and causal budget;
  application-defined admission policies remain explicitly undetermined.
  Candidate inspection does not load or create sessions.
- Add session-aware deployment controls: `--session-policy`,
  `--session-wait-seconds`, and `--acknowledge-session`. Deployment commands report
  publication holds, superseded releases, and choices that were not applied;
  retry guidance preserves existing acknowledgements.
- Add `cayu.human_attention_handoff`, an HTTP event sink and reconciler for
  committed attention observations. It waits for durable receiver acceptance and
  repairs delivery from a receiver-persisted cursor. It remains inactive until
  configured. See
  [human-attention handoff](https://github.com/cayu-dev/cayu/blob/v0.11.0/src/cayu/guides/human-attention.md).
- Let `SubagentSpec.environment_name` select a registered environment for each
  child. Recovery preserves the selected environment identity and reconnects the
  same allocation.
- Preserve bounded, redacted exception causes and exception-group details in
  `RunOutcome.error_detail`, and export collaboration contract reference types
  through their public namespaces.
- Remove the default 64 KiB text cap from interactive browser observations.
  Explicit `max_snapshot_bytes` limits still apply, and observations beyond the
  durable-record limit produce a persisted refusal without replaying the action.

- Update the dashboard lockfile to seroval 1.6.9 and source-map-js 1.2.2 to
  address dependency security advisories.

### Upgrade

- Storage revision 118 adds retention audit tables. Existing binaries remain
  compatible; retention applies require the migration, while dry runs work on
  older databases.
- Rebuild browser images with `cayu-browser-fetch:19-playwright-1.62.0`. Set
  `max_snapshot_bytes` explicitly if an application requires bounded observation
  text.
- Server contract 49 and the bundled dashboard include execution-snapshot support
  and the new profile inspection fields. Rebuild customized dashboards from the
  matching source bundle.

## v0.10.1

Cayu preserves prompt-cache prefixes, improves interrupted tool-call recovery,
and keeps no-progress compaction out of model-facing context.

- Providers keep later system messages in conversation order instead of moving
  them into the leading prompt. OpenAI Responses uses developer messages; Chat
  Completions retains system messages; Anthropic, Vertex and Bedrock use
  delimited user-side notes after pending tool results. OpenAI requests also
  retain a stable cache-affinity key across session forks; caller overrides win.
- Anthropic and Vertex enable prompt caching by default. Bedrock enables it for
  supported Claude models. The default marks system, tools and conversation
  history. Opt out with `CachePolicy(breakpoints=())`. Cache writes carry a
  premium, so short one-off requests can cost more. Existing sessions observe
  the updated execution-profile material on upgrade.
- After process loss, continuation can replay an interrupted `NONE` or
  `IDEMPOTENT` tool call once with its original arguments and idempotency key,
  subject to current policy and hooks. External tools, secret-bearing or
  contracted rounds, and tools with dedicated recovery paths retain their
  existing behavior. Disable replay with
  `SessionExecutionConfig(replay_interrupted_tool_calls=False)`.
- Compaction that represents no source preserves its exhaustion state without
  adding a placeholder summary to subsequent requests. The compaction example
  now checks source coverage and request-derived input sizes.
- Update pydantic to 2.14 and refresh the dashboard schema and packaged assets.
  Raise dependency security floors to pypdf 6.19.0 and PyJWT 2.15.0, and update
  the locked urllib3 to 2.8.0.
- Improve deployment recovery when an unchanged release has no running service,
  and refresh rejected login tokens once before retrying a CLI request.
- Clarify framework terminology and cost-accounting boundaries in the guides.
- Add Claude Haiku 5.5 to the Anthropic and Vertex model catalogs with
  context-tiered Standard pricing, and correct Claude Sonnet 5.5 cache-read
  pricing. Haiku 5.5 Batch and one-hour cache-write prices are omitted because
  the price book cannot represent their context-dependent rates.

## v0.10.0

Cayu adds provider-backed completion verification and independent completion
evaluations, improves crash recovery, and supports explicit Cloud storage
migration acknowledgements.

- After recovery closes a tool call that started but never finished, the model now
  sees that call's redacted arguments when the round resolved no invocation secrets
  (no vault or credential proxy) and the tool permits argument publication. The
  recovered result for an `IDEMPOTENT` tool explains that a safe retry must preserve
  the same downstream idempotency identity; repeating arguments with a new runtime
  idempotency key may duplicate the effect. Before, recovery
  always showed the call with empty, unavailable arguments, so models reworded the
  retry and applications that guard a write by its exact request body refused it.
  Rounds that could resolve secrets and tools with private arguments keep their
  arguments hidden.
- Continuation now recovers a session whose process died during a model call.
  When `run`, `resume` or another continuation takes over an abandoned execution
  and finds an ordinary dispatched assistant model call with no durable response,
  it records the call's outcome as unknown, charges its budget reservations in
  full, interrupts that interaction and continues the conversation. Before, this
  raised `ModelCompletionManualRecoveryRequired` until the application called
  `recover_model_completion_stage(...)`. Resumable provider operations, context
  compaction, auxiliary inference and contracted tasks keep their existing
  recovery paths.
- `cayu cloud deploy --acknowledge-breaking REVISION` (repeatable) acknowledges a
  breaking Cayu storage revision for Cayu Cloud's database migration, and
  `cayu cloud deployment retry RELEASE --application AGENT --acknowledge-breaking
  REVISION` adds the acknowledgement to an existing release. Values must be whole
  numbers from 1 to 1,000,000 (at most 32) and fail locally with `invalid_input`
  otherwise. Without the flag, deploy requests and their idempotency keys are
  unchanged. Rerunning `deploy` with the flag for unchanged source adds the
  acknowledgement to the release Cloud refused. See
  [breaking storage revisions](https://github.com/cayu-dev/cayu/blob/v0.10.0/docs/cayu-cloud.md#breaking-storage-revisions).
- `cayu cloud deploy` and `deployment wait` report Cloud's breaking-migration
  publication failures (`storage_breaking_acknowledgement_required`,
  `storage_newer_than_release`, `storage_writers_not_stopped` and
  `storage_migration_state_unknown`) as `error.code` with Cloud's message, detail
  and hint, plus ready-to-run commands; the acknowledgement refusal includes the
  exact `--acknowledge-breaking` retry. `deployment wait` no longer reports a
  release whose publication failed as ready. `cayu cloud rollback --wait` waits for
  the service and reports a refused rollback across a storage boundary.
- `cayu cloud deploy`, `deployment wait` and `deployment logs` keep a Cloud failure
  whose phase or diagnostic stage this CLI doesn't know, with its code, message and
  hint, instead of falling back to the generic `deployment_failed` result. The phase
  and stage are shown as Cloud sent them, or `unknown` when missing, not a lowercase
  identifier, or unsafe to print. `smoke_test` is a known stage for release smoke-test
  failures. See [the Cayu Cloud CLI guide](https://github.com/cayu-dev/cayu/blob/v0.10.0/docs/cayu-cloud.md).
- Provider-backed (model-judge) completion verifiers. Register a
  `ProviderCompletionVerifier` with `CayuApp.register_completion_verifier(...)`
  for a work contract whose verifier reference has kind `provider`. The runtime
  calls the model through the registered provider with no tools, records every
  provider attempt in a new verifier dispatch ledger before entering the
  provider, settles its outcome, usage and latency afterwards, enforces a
  per-proposal attempt and token budget across retries and recoveries, and
  strictly decodes the response into a contract-complete decision. Provider,
  transport, timeout and decoding failures raise typed verifier-execution errors
  and never become a rejected candidate. A decoded provider outcome that already
  committed is reused after a crash instead of judging again.
  `CayuApp.list_completion_verifier_dispatches(...)` and
  `summarize_completion_verifier_dispatches(...)` report verifier usage and cost
  separately from the worker session. See
  [provider-backed completion verifiers](https://github.com/cayu-dev/cayu/blob/v0.10.0/docs/runtime-contracts.md#provider-backed-completion-verifiers).

- Independent completion evaluations. A work contract can declare an
  `evaluation` policy naming an evaluator registered with
  `CayuApp.register_completion_evaluator(...)`, such as a benchmark run or test
  suite that must not be triggered by the agent being judged. Cayu runs it once
  per durable effect identity under the verification claim, persists the run
  intent before the effect, reconciles an earlier owner's unfinished run through
  `CompletionEvaluator.reconcile(...)`, bounds runs per proposal, and gives the
  verifier an immutable `CompletionEvaluationReceipt` as trusted evidence.
  Evaluator failures and timeouts are typed execution failures, never rejected
  candidates. `CayuApp.list_completion_evaluation_runs(...)` reports runs and
  evaluator-reported usage separately. See
  [independent completion evaluations](https://github.com/cayu-dev/cayu/blob/v0.10.0/docs/runtime-contracts.md#independent-completion-evaluations).

- Fix session deletion ordering for completion evaluations and verifier dispatches.
- Report retained verified-worker ownership when asynchronous shutdown is cancelled.

The server contract remains **48**. Upgrade the dashboard with the server.
Storage revision is **117** (previously **115**). Revisions 116 and 117 are
additive: they add the `cayu_completion_verifier_dispatches` and
`cayu_completion_evaluation_runs` tables. Task stores now require revision 117,
so migrate storage before starting this version; older binaries keep working
against a migrated database.

### Cloud-hosted Agents upgrading from v0.8.x

The v0.9.0 storage migration from revision 114 to 115 is breaking. For an Agent on
Cayu Cloud with an existing database, Cloud runs that migration when it publishes
the first release at 0.9.0 or later, and refuses publication until it is
acknowledged. Deploy with `cayu cloud deploy --acknowledge-breaking 115`. Cloud stops the previous release
during the migration, and 0.8.x releases can't be rolled back to afterwards. A new
Agent with an empty database needs no acknowledgement.

## v0.9.1

Cayu improves release validation and separates internal storage and event-schema
ownership while preserving the public contracts introduced in v0.9.0.

- Register all maintenance qualification cases and check registry coverage in
  ordinary pull-request CI. Consolidate the five fixture journeys into one
  qualification scenario and update concurrent gateway test assertions to avoid
  depending on execution order.
- Fix FFmpeg installation in Cayu’s own CI through the shared apt action, using
  the HTTPS archive for Ubuntu Azure and GCE mirror sources.
- Separate SQLite transaction ownership from schema support and shared event
  schemas from runtime projection, preserving supported imports and serialized
  model identities.

The storage revision remains 115 and the server contract remains 48. When
upgrading from a version older than v0.9.0, follow the full
[v0.9.0 upgrade guidance](https://github.com/cayu-dev/cayu/blob/v0.9.1/docs/release-notes.md#upgrade-from-v081):
migrate storage to revision 115, regenerate clients for server contract 48
(previously 47), upgrade the dashboard with the server, refresh application
lockfiles, and follow the `cayu cloud init` refresh instructions. For installs
older than v0.8.1, also review the
[v0.8.0 and earlier upgrade guidance](https://github.com/cayu-dev/cayu/blob/v0.9.1/docs/release-notes.md#v080).

## v0.9.0

Cayu adds durable external-event waits, deferred execution environments, and
production authentication and deployment checks for generated applications.

- Add durable external-event registration, delivery, timeout, cancellation, and
  restartable session continuation. Applications own caller authentication and
  external-job submission; native receipts retain event election and continuation
  ownership. Session waits park only after a complete model turn and tool round.
  See [external-event waits](https://github.com/cayu-dev/cayu/blob/v0.9.0/docs/external-event-waits.md).
- Add deferred environment materialization and optional warm Docker spares.
  Sessions create runners when needed, subject to execution-admission requirements;
  recovery retains exact allocation identity and unpublished output. Idle spares
  remain bounded and participate in application shutdown.
- Make generated applications ready for authenticated serving: include server
  dependencies and configure the `agent` and `coding` presets to use
  `cayu.server.environment_auth:OPERATOR_BASIC_AUTH`. It reads
  `CAYU_OPERATOR_USERNAME` and `CAYU_OPERATOR_PASSWORD`; `cayu serve` refuses
  to start when either variable is unset or empty. `cayu serve --dev` is
  unchanged. `BasicAuth.from_environment(...)` supports custom variable names,
  and `AuthConfigurationError` reports missing or invalid configuration.
  `cayu cloud init` safely adds missing setup, preserves custom authentication,
  and creates a compatible project auth module when an older runtime is pinned.
- `cayu cloud deploy` now accepts a `[storage]` table in `cayu-cloud.toml`, so a
  project can acknowledge a rebuildable cache or index under `/data` with
  `local_files = [{ path = "...", reason = "..." }]` as Cayu Cloud's source
  admission asks. It was previously rejected as an unsupported field. The CLI
  validates the table with Cloud's rules (only `local_files`, at most 50 entries,
  each with a 1-256 character `path` and a 1-500 character `reason`) and fails with
  `manifest_invalid` before uploading. The table reaches Cloud unchanged in the
  uploaded source. Nonempty acknowledgements require the deployment root's
  `cayu-cloud.toml`; custom manifest paths fail locally before upload because Cloud
  would not read their acknowledgements. See
  [Cayu Cloud CLI](cayu-cloud.md#local-file-acknowledgements).
- Add `cayu cloud service credentials` to retrieve an application's operator
  login without writing it to local evidence. Deployment checks reject unsafe
  public-service access, missing server dependencies, invalid authentication
  targets, and unsupported serve arguments before upload. Deployment waiting
  follows release promotion through concurrent-publication conflicts.
- Add `OidcBearerAuth` and `OidcSigningKeys` through `cayu[oidc]` for operator
  and product authentication. Verify issuer, audience, signature, expiry, claims,
  and scopes using bounded discovery and signing-key retrieval; refreshed key
  sets honor key withdrawal. `OidcBearerAuth.from_environment()` reads
  `CAYU_OIDC_ISSUER` and `CAYU_OIDC_AUDIENCE` and raises
  `AuthConfigurationError` when either is missing or unusable. Browser sign-in
  flows remain application-owned.
- Expand configurable runtime limits and bounded resource accounting, including
  shared virtual-egress buffer reservations. Improve scaffold generation and
  source checks, provider compatibility, and redacted runner, isolated-tool, and
  Docker diagnostics. Preserve MCP registrations made during discovery.
- Accept OpenRouter finish chunks that repeat terminal metadata to attach usage,
  without treating an empty assistant delta as new output after completion.
- Keep store writes owned after their caller times out or is cancelled, and wait
  for them during `CayuApp.aclose()` before closing the stores they still use.
  Stop unnecessary provider-cancellation claim heartbeats after tracked work ends.

- `CayuApp.aclose()` also waits for work that could still use a resource it
  was about to release: secret resolutions abandoned when their tool timed out,
  tool-effect reconciliation lookups and workspace artifact reads whose caller
  was cancelled or timed out, artifact writes its operations started whose
  caller stopped waiting, cleanups of isolated tool processes its own tool
  calls started (a failed one is retried once per shutdown attempt and keeps
  shutdown incomplete until it succeeds), a served run's acceptance
  bookkeeping that finishes after the run ended, a task dispatcher's
  terminal-receipt sweep or a task worker's lease renewal left running when
  the worker was cancelled, a terminal-finalization claim heartbeat no task
  accepted, workspace observation reads abandoned by recovery, and local
  execution attempt tasks that outlived their caller. Before, shutdown could
  report settled and close an owned vault, credential proxy or store while such
  work was still running.

### Upgrade from v0.8.1

Storage revision is **115** (previously **114**), with a minimum supported
revision of **115**. This is a breaking writer boundary. Stop existing writers,
retain a restorable backup, inspect the store with `cayu storage status`, and
run the explicit storage migration with `--acknowledge-breaking 115` before
starting upgraded writers. Do not run 0.8.x writers against the upgraded
store; rolling back the application alone is insufficient. Migration upgrades
continuation indexes from their exact durable receiving records and rolls back
if required evidence is missing or conflicting. Follow the
[storage migration guidance](https://github.com/cayu-dev/cayu/blob/v0.9.0/docs/session-store-targets.md).
Server contract is **48** (previously **47**). Regenerate clients and upgrade
the dashboard with the server: the contract adds deferred-environment events
and raises message, instruction, SSE error-text, and retry-policy limits.
Clients for contract 47 must not treat a 0.9.0 server as schema-compatible.
Manifest/generator schema **17** is unchanged.

Refresh application lockfiles. For OIDC, install `cayu[oidc]` and configure an
issuer, audience, and the application's access policies. Existing custom serve
authentication is preserved. Existing generated projects can run
`cayu cloud init` (or `--force` to refresh an existing deployment descriptor)
and follow its reported edits and `uv lock` instructions before deploying.
Review the [server setup guidance](https://github.com/cayu-dev/cayu/blob/v0.9.0/docs/project-server.md).

## v0.8.1

Improve collaboration-host fairness validation by allowing page discovery and
validation to complete before dispatch, while retaining the overall progress
deadline and delivery assertions.

This release includes the v0.8.0 feature set and upgrade requirements. Before
upgrading from v0.7.0, review the
[features and upgrade guidance](https://github.com/cayu-dev/cayu/blob/v0.8.1/docs/release-notes.md#v080).
Runtime APIs, storage revisions, and server contract are unchanged from v0.8.0.

## v0.8.0

Cayu adds durable collaboration execution, safer session continuation, shared
application storage, recoverable coding workflows, and unified application shutdown.

- Require AnyIO **4.14.2 or later**, including upstream TLS hostname-validation
  and process-handling fixes. Refresh application lockfiles and remove any
  constraints that force an older AnyIO version.
- Add `CayuApp.aclose()` and `async with CayuApp(...)` to stop admission and drain
  owned work under one deadline, with per-step shutdown outcomes and retryable
  incomplete cleanup. Shutdown tracks retained provider operations, session writes,
  event watchers, browser control, verified completions, and execution-presence
  release; it also releases application ownership of MCP toolsets. The server,
  workers, recovery CLI, and generated `run.py` use the same lifecycle.
- Recover Docker commands and named checks after worker loss from authenticated
  command receipts, without redispatching proven completed work. Recover mixed
  tool rounds from settled sibling evidence while keeping unknown effects fenced.
  Retain workspace bindings, terminal outcomes, and cleanup ownership across
  restart, expose exact released coding-invocation inspection, and add an executable
  application settlement and source-release guide.
- Retain provider rejection diagnostics during automatic compaction, publish
  `model.error` for each failed attempt, and report `reason=provider_failed`
  with the final provider status and retry disposition. Usage-unavailable
  accounting records remain consistent with the failed attempt.
- Run durable collaboration through an explicit runtime host, with recipient
  planning and admission, authenticated peer content, bounded clarification,
  retained producer output, and restartable final-result delivery. Common-root
  budget admission reserves shared spend atomically before dispatch.
- Enforce opt-in, application-owned resource access across sessions, tasks,
  artifacts, knowledge, and durable execution. Application policy owns identity
  and permissions; runtime preserves the admitted bounds and checks revocation.
- Recover abandoned sessions before continuation through fenced ownership
  takeover, while refusing live or unknown owners and preserving uncertain tool
  outcomes. Ordinary resume inherits verified omitted loop controls, and startup
  recovery isolates incompatible sessions instead of blocking unrelated work.
  Wait for execution-presence release during cleanup so immediate recovery retries
  and store shutdown observe the retired owner. Preserve policy shutdown failures
  when the caller is cancelled. Takeover continues the conversation; it does not
  provide general automatic replay of interrupted `NONE` or `IDEMPOTENT` tool
  calls. Completing those operations still needs supported tool-specific recovery
  or application reconciliation.
- Add `RequireFinalTool` and successful application-tool completion. Validate tool
  arguments before approval and dispatch, preserve durable tool-round recovery,
  and exclude human approval and user-input waits from elapsed run limits.
- Add `open_application_stores`, environment-selected PostgreSQL/SQLite storage,
  and runtime-owned product operation stores. Storage migration commands support
  deployment configuration, direct database connections, and managed backup receipts.
- Add Lambda sandbox allocation recovery, credential renewal, ownership fencing,
  browser control and recording, and coding-tool admission. Docker and Lambda
  workspaces support branches and checkpoint restoration into replacements;
  S3 artifact stores support durable pins. Experimental runner/egress extension
  interfaces support externally packaged adapters.
- Add session event streaming, event long polling, conditional state/usage reads,
  incremental session usage, a browser client, and an application UI guide. Reduce
  idle dashboard polling and SQLite validation/reader contention. Runtime phase
  timing and request-cost diagnostics make execution overhead visible. Preserve
  terminal interruption events when a detached stream stops before observation
  begins, without redelivering an already handled cancellation during cleanup.
- Score completed workflow output with bounded child evidence when every assertion
  explicitly reads only final output. Retain anchored output in unscored trials,
  preserve partial-workflow lifecycle checks, and bound post-close workspace
  settlement and profile revalidation by the target's remaining close deadline.
- Decode bounded `gzip`, `deflate`, `br`, and `zstd` upstream responses in virtual
  egress; preserve readable browser pages through telemetry denials and large
  snapshots. Improve OpenAI stream reconciliation and provider diagnostics.
- Expand bundled model and pricing coverage, including GPT-6.1 Sol, Claude
  Sonnet 5.5 on Anthropic and Vertex, Claude Fable 5.1, Claude Opus 5.5, and current
  Gemini models. Native catalog verification prefers official document endpoints
  to avoid documentation-site background requests. OpenAI hosted web-search admission
  now uses the model catalog, including application-supplied `model_catalog=`.
  `return_token_budget="unlimited"` accepts GPT-5 and later families.
- Add opt-in, durable model-policy adoption for new sessions, plus Gateway
  provider support, reported usage and costs, and optional catalog price books.
- Support durable Docker sandboxes in generated agent applications and add a
  verified-work reference workflow and guide.
- Ship a restartable support-agent example with external approval receipts, and
  repair generated project configuration, dashboard embedding, and optional-import
  behavior.

### Upgrade from v0.7.0

The latest storage revision is **114** (previously **96**), with a minimum
supported revision of **111**. Server contract is **47** (previously **46**);
manifest/generator schema **17** is unchanged. This crosses breaking writer
boundaries: stop old writers, retain a restorable backup, inspect the store with
`cayu storage status`, and follow the
[storage migration guidance](https://github.com/cayu-dev/cayu/blob/main/docs/session-store-targets.md)
before starting upgraded writers. Do not run 0.7.0 writers against the upgraded
database; an application-only rollback is insufficient. Refresh generated clients
and validate the complete application before adoption. Review and supply each
required `--acknowledge-breaking REVISION` reported by migration preflight.

- **Application shutdown:** use `await app.aclose(timeout_s=...)` or the async
  context manager, and inspect `ApplicationShutdownOutcome.settled` (or
  `app.shutdown_outcome`). An incomplete outcome retains cleanup ownership;
  keep dependencies available and retry `aclose()`. Closing refuses new runs,
  recoveries, dispatches, and another server lifespan. Caller-supplied stores and
  providers remain caller-owned unless passed through `owned_resources=(...)`,
  which closes them only after work settles. Server shutdown now shares one
  deadline across its interruption and knowledge-publication grace periods.
  `drain_knowledge_publications()` no longer seals shared tools, and
  `drain_collaboration_requests()` no longer closes the shared store. Prefer the
  complete application shutdown over relying on either individual drain.
- **Coding recovery:** command-receipt recovery applies only to admitted runner
  configurations with retained launch authority and authenticated completion
  evidence. Private command journals advance from schema 1 to schema 2; schema 1
  journals are not accepted by the new recovery path. Settle in-flight structured
  commands on the prior build before upgrading, or retain that build and its
  admitted dependencies for explicit reconciliation. Missing, conflicting, or
  incomplete evidence keeps the effect unresolved; do not redispatch it or treat
  an environment reconnect as proof of
  completion. Preserve the admitted workspace, toolchain, check, policy, and
  execution-profile identities when reconstructing an active coding application.
  See the [named-check recovery requirements](https://github.com/cayu-dev/cayu/blob/main/docs/named-checks.md#worker-loss-recovery).
- **Storage deployment:** `status`, `migrate`, and `export` resolve
  `CAYU_DATABASE_URL`, then `[tool.cayu.session_store]`, when no explicit target is
  supplied. `status` and `migrate` prefer `CAYU_DATABASE_DIRECT_URL` for an unpooled
  connection. `cayu storage status` exits `0` when current, `3` when forward
  migration is available, and `4` when this build cannot migrate the store;
  deployment scripts must handle those codes. A first migration into a database
  without a Cayu schema needs no backup authority; existing stores retain the
  backup requirement, including managed `rds-snapshot:`/`rds-pitr:` receipts.
- **Generated applications:** use `open_application_stores` and depend on
  `cayu[postgres]`; `CAYU_DATABASE_URL` selects PostgreSQL and local runs use
  SQLite. `cayu new --database` is deprecated and ignored. Existing projects may
  report `SCAFFOLD_PLAN_DRIFT` until their storage module adopts the helper.
  Service projects now use runtime product stores: copy any required rows from
  `data/product.db` before removing the old `product_store.py`.
  `CAYU_REQUIRE_POSTGRES=1` now refuses every Cayu SQLite store; the test-tier flag
  is `CAYU_REQUIRE_POSTGRES_TESTS`.
- **Paused sessions and policies:**
  `ParameterConstrainedToolPolicy(REQUIRE_APPROVAL)` without an explicit
  application identity has a changed execution-profile fingerprint. Resolve
  affected pauses on the prior build or explicitly reconcile their profile;
  do not silently rebind them. DENY fingerprints remain stable. Runtime validates
  locally resolvable Draft 2020-12 schemas; `cayu check` warns on unsupported
  schemas, whose validation remains tool-owned.
- **Run limits:** new approval/user-input pauses exclude human wait time from
  `RunLimits.max_elapsed_seconds`, including after restart. Pauses already in
  flight on 0.7.0 retain the previous accounting because they have no recorded
  start. Token, tool-call, and cost limits are unchanged. Approval-limit skips
  recorded without a tool-start event can now be resumed.
- **Evaluation readers:** a non-empty `final_output` no longer implies a scored
  trial; inspect `status` and `score`. Scored output-only trials can carry
  `evidence_complete=false`, unknown usage, and a capture diagnostic. Custom
  assertions must declare `reads_final_output_only=True` to run without complete
  child evidence; undeclared assertions and model judges remain unavailable.
  Exhausted post-close settlement budgets report `workflow_quiescence_failed`;
  changed execution profiles report `workflow_target_failed`.
- **Model catalogs:** the new `ModelInfo.hosted_web_search` capability defaults to
  `False` for existing custom catalogs. Establish support explicitly when using
  those catalogs for OpenAI hosted-search admission; an application-supplied
  catalog replaces the bundled catalog for that decision.
- **Telemetry:** OpenTelemetry `execute_tool` spans now end at attested effect
  completion, so re-baseline duration dashboards and alerts. Terminal staging and
  publication timing are available in `cayu.tool.phases`. Applications using
  runtime timing outside the Cayu server should use `app.aclose()`, which includes
  `close_runtime_timing()`; `LoggingEventSink` requires `log_runtime_timing=True`
  to log timings.
- **Egress:** Brotli decoding requires optional `brotli>=1.2`; Zstandard requires
  Python 3.14. Unknown/stacked encodings remain rejected, malformed encoded bodies
  report `fetch_failed`, and decoded bytes and decoder history remain bounded.

## v0.7.0

- Add durable task dependency graphs and task groups with explicit completion
  policies and retained execution obligations.
- Add collaboration participant identities, namespaces, lifecycle controls, and
  durable request acceptance, admission, and observation foundations.
- Add authorized durable session exports with exact content-release controls.
- Support governed credentialless browser research, revision-bound rendered-text
  readback, and source-bound image region inspection.
- Add experimental TypeSafe provider support and include the Codex client version
  in subscription URLs. Preserve safe, actionable provider and command diagnostics.
- Keep native eval workers busy with durable case claims, isolate process-case
  cancellation, and retain safe workflow failure diagnostics and versioned history
  anchors. Reduce repeated checkpoint validation and support explicit best-effort
  retained compaction targets.
- Remove routine CI diagnostic uploads, retain required release archives for
  three days, and share task-group maintenance scans across workers on each store.

### Upgrade from v0.6.1

This release requires storage revision **96** (previously **90**) and server
contract **46** (previously **44**). Manifest/generator schema **17** is unchanged.
Inspect existing stores with `cayu storage status` and follow the storage migration
guidance before upgrading. Upgrade all writers together, refresh generated clients,
and validate the complete application before adoption.

## v0.6.1

- OpenAI Responses HTTP streams drain trailing data for at most a 50 ms grace
  after the parser validates a terminal response, instead of requiring HTTP EOF.
  Readily available protocol conflicts across chunk boundaries and response-close
  failures remain errors; completion never authorizes a retry. Existing stream
  deadlines still bound noncooperative transport reads and cleanup.
- Remove the fixed tool-round publication count ceiling.
- Install ripgrep explicitly in qualification jobs so repository-maintenance
  checks can run on public GitHub-hosted runners.
- Preserve unavailable tool arguments in transcript projections, while restoring
  authorized private arguments for model continuation, including native OpenAI
  function-call history. Recovery preserves sealed argument projections across
  a rejected tool-round publication and retry.
- Refresh package, dashboard source, and sidecar release metadata for 0.6.1.

Upgrade requirements remain as described in v0.6.0 below:
storage revision **90**, server contract **44**, and manifest/generator schema
**17**. Applications upgrading from 0.5.2 must follow the public import migration
and storage guidance in that section.

## v0.6.0

Cayu adds durable lifecycle controls and portable evaluations, with public APIs
organized by the concepts applications use.

- Public APIs move to concept-owned packages, with typed exports and a complete
  import migration map. `cayu new` is the canonical application starting point.
- Durable session closure exposes cleanup evidence and scoped drain, including
  owned stores and descendants. Recovery retains interrupted tool, child,
  cancellation, and deadline evidence.
- Add one-shot task scheduling, durable human-attention notification integrations,
  and operational health for persisted event side effects.
- Add portable benchmark packages and native benchmark campaigns with retained
  admissions, trial policies, results, and restart-aware inspection.
- Add durable, opt-in provider failover for ordinary model steps.
- OpenAI Responses supports explicit non-streaming mode. Provider diagnostics,
  stream deadlines, and HTTP cleanup retain more actionable failure evidence.
- Modern MCP stdio and HTTP sources support correlated tool-list subscriptions
  through atomic refresh. Stdio supports explicitly pinned `2026-07-28`; legacy
  MCP remains the default. Response caching and resource/prompt filters remain
  deferred.
- Register custom automatic-recall sources, account for tool-owned inference,
  continue bounded compaction until context fits, and remove the arbitrary
  256-step allowance ceiling.

### Upgrade from v0.5.2

Update the application and its dependencies together. Replace removed module
imports, including `cayu.core`, using the
[public API migration guide](https://github.com/cayu-dev/cayu/blob/main/docs/public-concepts.md).
Historical pickle references to the old modules are unsupported; cross-version
recovery is not guaranteed.

This release requires storage revision **90** (previously **84**). Older populated
stores may require recreation; inspect them with `cayu storage status` before
upgrading. Server contract **44** and manifest/generator schema **17** remain
unchanged. Refresh generated clients and test the complete application before
adoption.

## v0.5.2

- Generated projects disable automatic knowledge maintenance by default.
- Stabilize CI deadline, cancellation, and process cleanup checks under
  scheduling delays.

This release requires storage revision **84**; older populated stores may
require recreation. Server contract **44** and manifest/generator schema **17**
are unchanged.

## v0.5.1

A reliability update for retry settlement and release verification.

- Retry settlement waits for an in-flight heartbeat acknowledgement before
  treating a changed lease generation as lost, while keeping heartbeat renewal
  active during settlement.
- CI installs its search dependency explicitly and synchronizes deadline,
  cancellation, and process-exit checks under scheduling delays.

Compatibility requirements remain storage revision **82**, server contract
**44**, and manifest/generator schema **17**. Features and upgrade requirements
are unchanged from v0.5.0.

## v0.5.0

Cayu adds durable composition, tool discovery, and memory controls for agents
built and maintained by coding agents.

- Independently dispatchable session forks, child-completion discovery, shared
  artifacts, and portable agent bundles.
- Bounded memory deltas, checkpoint-aware recall, reviewed knowledge maintenance,
  and semantic watches.
- Large tool catalogues, targeted grants, live MCP refresh, and hard Linux
  deadlines for isolated host tools.
- Workflow and multi-stage evals, structured judges, and repeated-trial results.
- More reliable recovery, workspace publication, and Docker browser reconnect.
- Refreshed model capabilities, pricing, and patched dependencies.

Compatibility is still evolving. This release uses storage revision **82**,
server contract **44**, and manifest/generator schema **17**. Update the whole
application together. Older populated stores may require recreation; use
`cayu storage status` to check. `ForkGroup` is removed: compose ordinary child
sessions instead.

## v0.1.0rc5

This is the final code candidate for `v0.1.0`. If its release evidence passes,
the final release should differ only in version and release metadata.

### Upgrade from v0.1.0rc4

Pin the complete application to `cayu==0.1.0rc5`, refresh its lockfile, and run
its own tests. Upgrade independently deployed Cayu servers, dashboards, and
generated clients together: the server contract advances from version 4 to
version 6, and the public application manifest and generator plan advance to
schema version 7.

The storage schema advances from revision 23 to revision 29. Revision 26 is a
deliberate prerelease boundary: migration rejects a populated pre-26 Cayu
session database instead of attempting to rewrite its durable interaction
history. Stop all older workers, take an application-consistent backup, and
recreate populated prerelease Cayu session databases before starting rc5.
Empty stores migrate normally. Run `cayu storage status` and
`cayu storage migrate` against every explicitly configured SQLite or PostgreSQL
session store and budget ledger, then confirm revision 29 with no pending
migrations. Do not run mixed rc4/rc5 workers.

After deployment, verify `cayu version`, run `cayu check --json`, execute the
application's test suite, and exercise a durable session through process
restart, approval or deferred input, and recovery. Persistent multi-worker
deployments must use one consistent public-authority alias keyring.

### What this candidate validates

- Durable interaction admission, replay, approval, model-budget settlement,
  and terminal recovery now retain bounded, attributable evidence across
  crashes and retries.
- `cayu serve` and `cayu worker` provide stable entrypoints for configured
  projects, while bounded topology, workflow, usage, and event projections
  support control-plane inspection without exposing private authority.
- Oversized tool results can be externalized after redaction, workspace
  mutations support revision-checked reads and writes, and remote allocation
  fails closed where exact recovery is unavailable.
- The bundled model catalog and pricing snapshot have been refreshed against
  current provider information.

The complete intended `v0.1.0` contract remains documented in the unreleased
section below. This rc5 section is the curated public GitHub release note and
the focused upgrade guide for the candidate.

## v0.1.0rc4

This release candidate is an upgrade-testing checkpoint for applications and
coding agents consuming Cayu as a normal Python package. It is not the final
`v0.1.0` support declaration.

### Upgrade from v0.1.0rc3

Pin the complete application to `cayu==0.1.0rc4` (including whichever extras it
uses), refresh its lockfile, and run its own tests. Do not upgrade only a
globally installed `cayu` executable while leaving the application environment
on rc3. Run every installation and migration command with Python 3.11 or newer;
an unqualified system `python3` may be older than Cayu supports.

The storage schema advances from revision 21 to revision 23, with breaking
boundaries at revisions 22 and 23. For every SQLite or PostgreSQL database used
by a session store or separately configured budget ledger:

1. stop all rc3 and older Cayu workers;
2. take an application-consistent backup;
3. use the rc4 executable to run `cayu storage status`, followed by
   `cayu storage migrate` against the explicit `--sqlite PATH` or
   `--postgres DSN` target;
4. confirm `cayu storage status` reports revision 23 with no pending
   migrations; and
5. deploy only rc4 workers.

Do not use a mixed rc3/rc4 rolling deployment. After revision 23 is committed,
an application-only rollback to rc3 is unsupported; restore the application
and its pre-upgrade database backup together.

The server contract advances from version 2 to version 4. Upgrade independently
deployed Cayu servers, generated clients, and dashboards together. The rc4
dashboard intentionally rejects an older server contract instead of guessing.

After deployment, verify `cayu version`, run `cayu check --json`, execute the
application's test suite, and exercise at least one durable session through
process restart. Coding agents should treat failed storage status, migration,
contract, or project tests as a blocked upgrade rather than editing around the
guard.

## v0.4.0

`v0.4.0` turns Cayu's evaluation, memory, durable task, provider, and workspace
foundations into portable, independently recoverable runtime contracts. It also
adds first-class OpenRouter support and expands the Control Plane path from
captured production evidence to bounded fresh evaluation.

### Upgrade from v0.3.0

Pin the complete application to `cayu==0.4.0`, refresh its lockfile, and run
its own tests. Stop all `v0.3.0` workers and take an application-consistent
backup before changing any durable store. Do not run mixed `v0.3.0` and
`v0.4.0` workers.

The storage schema advances from revision 45 to revision 55. Follow the
revision-specific boundaries below: revisions 46 through 55 include multiple
breaking contracts, and populated prerelease session or task stores may require
the documented recreation procedure rather than an in-place migration. Run
`cayu storage status` and `cayu storage migrate` against every explicitly
configured SQLite or PostgreSQL store, then confirm revision 55 with no pending
migrations before starting `v0.4.0` workers.

The server contract advances from version 16 to version 24, while the public
application manifest and generator plan advance from schema version 9 to
version 11. Regenerate committed manifests, plans, API clients, and dashboard
assets, and upgrade independently deployed servers, workers, generated clients,
and dashboards together. After deployment, verify `cayu version`, run
`cayu check --json`, execute the application's test suite, and exercise its
durable recovery and evaluation paths through a process restart.

### Portable AgentSnapshot manifests bind stateful evaluation lineage

Applications can now capture a strict, versioned, content-addressed
`AgentSnapshot` over exact logical component identities, then verify and
materialize isolated candidate trials through component-owned adapters. The
typed `MemoryStateRef` keeps knowledge, transcript/artifact evidence, work
context, recall/admission/projection policies, receipt/exposure frontiers, index
readiness, and learning disposition distinct. Strong capture requests fail
closed instead of presenting partial or inconsistent state as complete.

Restorable memory and workspace components require candidate-private overlays;
trial reset versus candidate-local accumulation is explicit. Trial and result
bindings connect the starting snapshot and overlays to ordinary Cayu sessions,
hidden-case/evaluator aliases, terminal evidence, eval revisions, usage, and
cost without embedding credentials, private content, hidden truth, provider
continuations, or activation authority. The SQLite snapshot journal supports
fresh-process recovery without repeating materialization effects. This is a
logical reproducibility envelope, not a database, VM, process, or production
activation snapshot, and it adds no runtime storage migration.

Snapshot schema v2 now includes component provider identity and transactional
consistency group in the content address. Materialization also writes a durable
scope plan and stable per-component operation identity before provider effects,
then compare-and-set checkpoints each result. A provider-owned recovery seam
reconciles an acknowledgement-lost or process-interrupted operation by that
exact identity without blindly redispatching it. Same-scope coordinators
converge in both stores, completed components are never replayed after a later
failure, and invalid same-key documents or forged same-revision progress fail
closed while relocation-only references remain portable. Content-addressed
loads and SQLite scope indexes are cross-validated before use, provider effects
require the exact returned durable claim, recovery rebinds every component to
the verified snapshot plan, and trials reject reset-scope, evaluator, or overlay
kind drift. Conflict refreshes also reject revision rollback, removed completed
evidence, or a final pointer to a foreign same-scope progress identity.

### Production sessions can be captured as scenario-v2 stimuli

Authenticated captured-evaluation previews now independently reconstruct an
authority-free scenario when retained production evidence is sufficient.
Runtime-owned transcript attestations preserve exact initial, resumed, and
delivered queued inputs across the in-memory, SQLite, and PostgreSQL session
stores. Approval history becomes a fresh-decision checkpoint. Retained file
inputs become digest-bound artifact requirements after current scope, metadata,
access, and content checks; neither file bytes, queue ids, approval ids, actors,
nor historical authorization enter the scenario.

Conversion is side-effect-free and fail-closed. Redacted or older unattested
input, missing/inaccessible artifacts, contradictory evidence, limit failures,
and a source that changes during capture produce stable factual diagnostics.
They do not disable captured scoring, saving, export, or baseline comparison.
The Control Plane reports the scenario result beside runnable corpus-v1
conversion; scenario editing and controlled multi-stage execution remain later
workflow layers.

Server contract version 21 adds the required `scenario_conversion` result to
captured-evaluation preview responses and marks scenario conversion ready when
captured session evidence is ready. Upgrade independently deployed servers,
generated clients, and dashboards together.

Storage revision 54 is a breaking reader-safety boundary for the private
resume, queued-input, and source-time file attestations used by capture. It adds
an independent file-attestation proof column and fabricates no historical proof.
Stop revision-53 session workers, run
`cayu storage migrate`, confirm revision 54, and then start this build. Older
sessions remain evaluable as captured results; file-bearing sessions without the
new source-time proof return an exact scenario-conversion diagnostic. Do not run
mixed revision-53/revision-54 session fleets.

### Portable multi-stage eval scenarios

Cayu now defines an immutable scenario-v2 document for ordered initial,
queued, and resumed user input plus fresh-approval checkpoints. Text, portable
JSON, and bounded file requirements can be authored without embedding artifact
contents, secret values, actor identity, approval decisions, providers, tools,
environments, or any other executable authority. Runnable corpus-v1 cases can
be converted explicitly; captured-only cases still require authored stimuli.

Built-in eval stores persist scenario documents behind the same fail-closed
credential-redaction boundary and bounded newest-first catalogs as corpora.
Storage revision 53 is an additive migration that creates the independent
scenario catalog. Run `cayu storage migrate` and confirm revision 53 before
using scenario persistence. Revision-52 workers may coexist because they do not
write this table, but scenario-aware `SQLiteEvalStore` and `PostgresEvalStore`
instances require revision 53. This release establishes portable authoring and
durable storage; target binding and execution remain separate launch-time work.

### Targeted grants can execute through the portable `call_tool` gateway

`RunRequest` and `ResumeRequest` can now carry strict `TargetedToolGrant`
requests for one canonical tool already registered inside the session's durable
capability ceiling. Cayu issues an opaque interaction-scoped reference backed by
durable expiry, revocation, and positive call-budget state. Exact retries rejoin
one digest-only consumption binding; altered replay, copied references, scope or
catalogue drift, task-boundary changes, and exhausted grants fail closed. Forks
copy no targeted grant or consumption authority and record an explicit reset
event.

While an interaction has a callable targeted grant, Cayu now projects one
strict provider-independent `call_tool(tool_ref, arguments)` definition plus a
bounded runtime-authored descriptor context. Resolving that outer call validates
the current descriptor and inner arguments, then atomically consumes or rejoins
the grant before the ordinary policy plan. The canonical target continues
through the existing approval, hook, effect, secret, environment, concurrency,
idempotency, execution, receipt, and recovery paths; no wrapper executor or
parallel authority path was added.

Provider transcripts retain the outer `call_tool` name and call id but use a
fixed non-authoritative placeholder instead of the opaque reference. Private
recovery state retains the exact runtime-issued reference with its selected
grant identity and revalidates the pair against the durable store before binding
or rejoining. Exact retry and approval continuation therefore rejoin one
consumption even when the reference text collides with workload-secret
redaction. Model-authored lookalikes remain untrusted. Invalid references, stale
scope, exhausted grants, invalid inner arguments, and schemas requiring external
reference retrieval fail before policy or target-side work. General events and
request footprints never expose the opaque reference. Requests without active
grants retain their existing tools, messages, direct-tool prefix, and execution
behavior.

Server contract version 20 adds the targeted-grant admission count and batch
fingerprint to interaction summary evidence. Independently deployed servers,
generated clients, and dashboards must be upgraded together.

Storage revision 52 adds first-class grant and digest-only use tables plus the
public-alias lookup needed for opaque references. Current session stores require
revision 52. Revision 52 is a clean prerelease break: stop revision-51 workers,
back up and recreate populated SQLite or PostgreSQL session stores, then run
`cayu storage migrate` for empty stores and confirm revision 52 before starting
this build. Migration rejects populated pre-52 session stores without mutation;
there is no fork-evidence backfill or legacy replay path. Do not run mixed
revision-51/revision-52 fleets.

### Owner-lost retry cancellations can be reconciled from positive evidence

Applications can now call `reconcile_task_retry_cancellation(...)` when a
retry-series worker dies after durable cancellation has won. The typed request
binds the exact task, series, attempt, causal budget, original worker and lease,
cancellation marker, reconciliation identity, actor, and bounded validator
receipt. Lease or deadline expiry alone remains insufficient; inconclusive or
stale evidence leaves the attempt fenced.

Validated quiescence, completed-effect, or failed-effect evidence atomically
writes the ordinary cancellation settlement receipt, clears ownership, keeps
the series disposition `cancelled`, and creates no successor. Identical calls
replay that receipt, while changed evidence and late-worker races produce typed,
bounded conflict evidence. In-memory, SQLite, and PostgreSQL share the contract,
and a subprocess SIGKILL test proves fresh-process SQLite reconciliation without
handler replay. Retry-task and claim-worker identities are now capped at 1,024
UTF-8 bytes before work ownership, and reconciliation actors must carry an
explicit provenance source.

Rejected reconciliation evidence now atomically binds the task-scoped
reconciliation idempotency key in a separate durable registry without changing
the fenced task. Exact rejected calls replay the same bounded rejection event;
changed evidence under the key fails with a typed conflict. Breaking storage
revision 55 creates the empty registry. Stop revision-54 task workers, back up
each SQLite or PostgreSQL store, run `cayu storage migrate`, and confirm revision
55 before starting current task workers. No legacy reader or synthesized
rejection backfill is provided.

### Captured and fresh Evals share one release gate

The Control Plane now compares immutable captured-session and fresh-execution
results through one origin-aware server contract. An approved suite baseline is
used by default; operators may override it with another immutable result
revision. Compatibility remains contract-based, allows application release and
manifest changes, and reports typed incompatibilities instead of manufacturing
regressions. Both result origins can be downloaded as deterministic JSON or
standalone HTML.

`cayu eval report` now accepts captured result documents, and `cayu eval compare`
accepts captured-to-fresh, fresh-to-captured, and same-origin published results
with the existing stable `0`/`1`/`2` CI exits. The public SDK exports the shared
result serializers and report renderers. Server contract version 19 adds the
immutable result comparison and catalog report endpoints; independently
deployed servers, generated clients, and dashboards must be upgraded together.

Freshly generated projects document the complete simple-session path: configure
the normal provider, start `cayu serve --dev`, evaluate a session, approve its
captured baseline, and launch one bounded fresh trial without Evals-specific
Python. The credential-gated release check now creates that scaffold and proves
the Control Plane plus JSON, HTML, CLI, and CI round trip with one source run and
one fresh trial. The fresh-launch slice itself adds no storage revision. Current
scenario-aware eval stores require the additive revision-53 migration, while
session stores that capture new resume and queued-input proof require the
breaking revision-54 boundary documented above. The shared restart suites cover
scenarios as well as corpora, results, baselines, and run publication.

### Captured sessions can launch bounded fresh trials from the Control Plane

Simple captured sessions with safely reconstructable input can now move directly
from evidence review to a fresh one-trial run. The review sheet keeps preview
side-effect free, exposes the published target ceilings and optional runtime and
cost contractions, saves the reviewed captured result, and queues fresh work
through the existing durable eval worker. Generated project targets default to
one trial and concurrency one and reuse normal provider, tool, environment,
approval, and operator policy; broader scale or changed authority still requires
an explicit application-owned target. Runtime and estimated-cost ceilings apply
to each trial independently, while trial count and concurrency bound aggregate
run scale.

Authenticated HTTP provenance and all execution contractions are now part of the
immutable run admission record. Restarted workers reconstruct the same bounded
runtime invocation instead of falling back to unattributed SDK authority. Cost
ceilings use only a server-owned `PriceBook` that currently prices the resolved
target model; the catalog publishes its compatible currencies and admission
rejects missing model pricing or a currency mismatch before writing. The browser
cannot supply pricing or executable configuration. Ambiguous dashboard retries
retain the original idempotency key, and the fresh launch uses the same
run/result and reporting contracts as every other eval.

Storage revision 50 is a breaking boundary that adds the durable eval-run
invocation projection. Stop revision-49 workers, back up each SQLite or
PostgreSQL store, run `cayu storage migrate`, and confirm revision 50 before
starting current workers. Mixed revision-49 and revision-50 eval workers are
unsupported.

### Recall and provider exposure become separately auditable

Session stores now persist immutable, bounded `RecallReceipt` records for exact
retrieval/admission decisions and revision-fenced `ContextExposure` lifecycles
for exact model/provider attempts. The automatic-recall runtime now constructs
each receipt from the exact fused result already used for admission, then
creates an attempt-scoped exposure from the final provider request. Per-item
links must match receipt identity,
revision, representation, content hash, and locator exactly. Reused identities,
cross-interaction links, duplicate items, stale transitions, and post-terminal
updates fail closed. A frozen receipt may support multiple model steps within
its owning interaction. In-memory, SQLite, and PostgreSQL implementations share
the same idempotency, concurrency, pagination, and session-deletion behavior.

The lifecycle deliberately distinguishes planned composition, prepared request,
durable dispatch intent, provider acknowledgement, completion, conclusive
failure/cancellation, and ambiguous transport. Planning or dispatch intent is
never reported as positive evidence that the model saw memory. Evidence stores
retain bounded identifiers and hashes, not raw user queries, recalled text,
prompts, or provider payloads. Private structured material uses keyed,
domain-separated HMAC fingerprints so stored digests do not become offline
guessing oracles. Built-in source locators use a closed typed union; custom
locators retain only a domain-separated keyed fingerprint, so arbitrary source
metadata or credentials cannot enter durable evidence. Receipt/exposure page
reads use bounded keyset lookahead and do not count or scan the remaining
history.

Storage revision 51 is additive and creates only empty evidence tables and
indexes. It does not backfill historical sessions or add a legacy compatibility
path. Automatic-recall checkpoints use a purpose-separated HMAC to bind the
receipt ID and exact durable document to the rendered manifest; missing or
mismatched bindings are rejected.
Required evidence persistence fails closed before provider network I/O; retries,
overflow rebuilding, typed provider outcomes, cancellation, and durable
background recovery advance the original attempt lifecycles conservatively.

`runtime_evidence(...)` schema 4 and standalone trajectory schema 4 now expose
the same bounded `cayu.memory_attribution.v1` read model. It correlates receipts,
exposures, item links, and lifecycle truth through session-scoped HMAC aliases
without publishing raw memory identity or content. Global count and byte bounds,
lower-bound omission counts, and distinct unavailable, redacted, truncated,
contradictory, and exposure-level indeterminate states keep incomplete evidence
honest across complete session trees. Historical trajectory promotion remains
read-only. A checked hermetic baseline and dedicated no-coverage current-code regression
lane record preparation, persistence, zero-record and populated public projection
latency, SQLite storage, and serialized-size ceilings without provider calls.

Storage revision 55 is a breaking task-store boundary that creates the empty
retry-cancellation reconciliation rejection registry. It does not mutate tasks
or fabricate historical rejection records. Revision-54 task workers must be
quiesced before migration and cannot share the migrated database.

### OpenAI subscription retries are bounded with migration-explicit authority

OpenAI subscription HTTP and SSE errors now preserve bounded typed retry
classification. Known terminal failures remain terminal, known transient
failures follow the caller's ordinary retry policy, and genuinely unclassified
provider failures use the stricter `RetryPolicy.max_unknown_attempts` ceiling,
which defaults to at most two total attempts. Durable `model.error`,
`model.retry`, and `model.attempt_discarded` evidence keeps the caller's general
`max_attempts` separate from the classification-specific
`effective_max_attempts` and records `reason="unknown_provider"` for unknown
failures through terminal exhaustion. Conflicting explicit SSE status fields
remain terminal and now omit `status_code` instead of publishing a synthesized
status as observed evidence.

This semantic addition deliberately advances model-finalization profile
material from v1 to v2 and the built-in `ModelCompactor` and
`PromptCacheCompactor` materials from version 1 to version 2. Existing
schema-v3 sessions can therefore report `finalization` and, where applicable,
`context_compaction` drift. Start a new session or explicitly adopt the new
profile through an application policy and an authority-authorized adoption
intent; the default policy rejects the drift before work. Pre-change serialized
adoption requests have a different fingerprint and must be resubmitted under
the new contract. Queued-dispatch envelope authority advances from schema v1 to
v2, while fork-group operation records and lifecycle event payloads advance
from schema v2 to v3. Readers accept only the current versions; discard
pre-change records and recreate disposable prerelease state. No compatibility
migration is provided.

### Terminal sessions settle exact model-completion attempts

Failed and interrupted interactions now commit their terminal lifecycle event,
session status, exact model-attempt disposition, and active-stage release in one
session-store transaction. Definite authentication rejection before any valid
provider output is recorded as `failed_before_provider_effect`; late or mixed
authentication failures and other failures after dispatch may have begun are
recorded conservatively as `provider_effect_outcome_unknown`. Live retries
atomically mark the prior attempt `superseded`, and a stale worker cannot later
complete that attempt. Completed attempts retain the existing immutable
completion and publication receipts. Exact acknowledgement replay, settlement
inspection, and typed manual recovery use the same identities in memory,
SQLite, and PostgreSQL. A separate exact dispatch receipt now marks the last
local boundary before provider-controlled code and occupies a reserved runtime
operation namespace that public operation APIs reject. Exact active-stage
validation and receipt insertion share one backend lock or transaction, so a
live retry cannot supersede the attempt between them. Incomplete recovery
automatically releases the exact linked budget batch and abandons a receipt-less
preparation without a provider call, including when the budget dispatch fence
committed before its acknowledgement was lost,
while a receipt-bearing synchronous attempt remains conservatively
outcome-unknown unless provider recovery evidence can reconcile it.
Terminal stage settlement now also requires a durable terminal settlement and
audit outbox row for every linked reservation. An accounting failure therefore
retains the active stage and original provider or cancellation failure for exact
recovery instead of orphaning shared budget capacity behind a terminal session.
`CayuApp.recover_model_completion_stage(...)` is the operator boundary for that
ambiguous synchronous case: it validates frozen reservation authority,
conservatively charges and publishes every linked settlement, verifies the
complete reservation set, and only then atomically terminalizes the interaction
and clears the stage. Exact retries replay the durable result. Direct
`SessionStore.publish_interaction_transition(...)` settlement is a backend seam,
not an operator recovery shortcut.

Custom `SessionStore` implementations must accept the optional
`model_completion_stage_settlement` argument to
`publish_interaction_transition(...)` and atomically persist its settlement,
interaction event, transition receipt, session status, and active-marker
deletion. The request's `settled_reservation_ids` must exactly equal the active
stage's ordered reservation set. They must also implement the protected exact
dispatch and settlement lookups plus the atomic dispatch hook using the reserved
runtime namespace.
These hooks deliberately have no lossy compatibility fallback; custom stores
must provide equivalent transaction and fail-closed validation semantics before
running this release.

Custom `BudgetLedger` implementations must also implement the atomic
`release_pre_provider_dispatch(...)` transition. It releases a complete batch
only when every reservation is unfenced or bound to the supplied exact dispatch
identity, retains idempotent release settlement outbox rows, and rejects a
conflicting dispatch or terminal outcome without partially freeing capacity.

### Captured sessions become durable evaluations from the Control Plane

Completed and failed retained sessions now expose an **Evaluate** workflow that
previews public-safe evidence, creates assertions from observed facts, scores
without rerunning the application, and atomically saves an immutable captured
result with its expectation corpus. The Evals Results catalog exposes captured
and fresh results together, with actor-attributed compare-and-swap baseline
approval. Captured-only corpora contain no invented replay input and fresh-run
admission explains that runnable input or a scenario must be authored first.

Storage revision 48 is a breaking boundary that permits the case catalog to
represent captured-only cases with zero runnable messages. Stop revision-47
workers, back up each SQLite or PostgreSQL store, run `cayu storage migrate`,
and confirm revision 48 before starting current workers. Mixed revision-47 and
revision-48 workers are unsupported.

### Canonical tool catalogues provide shared dynamic-tool identity

Every admitted agent now owns one immutable `ToolCatalogSnapshot` derived from
its registered tools. Frozen `ToolDescriptor` records bind canonical native or
MCP identity, the exact callable schema and behavior declarations, and
sanitized provenance into deterministic descriptor versions. Snapshot
revisions are independent of registration order and JSON object-key order,
while provider requests and exposure policies keep their existing registration
order. MCP descriptors reuse authoritative manifest/contract evidence and
retain only a fixed-size fingerprint of the original source tool name.

The catalogue revision is bound into direct-tool execution profiles,
schema-v2 exposure evidence, and compact model-completion recovery authority.
Reconstruction accepts an equivalent catalogue and rejects changed or corrupt
catalogue authority before recovered tool execution. Tool implementation
identity remains independently governed by the existing
`tool_implementations` execution-profile component. Memory, SQLite,
PostgreSQL, and session export/import share the same durable evidence shape.
The outer execution-profile schema remains v3 because its record and component
set are unchanged; pre-catalogue v3 profiles conflict on the versioned
`direct_tools` component and are not translated.
Public builders require explicit grant material for nonempty compact catalogues
because canonical MCP ids cannot recover model-visible registered names.

`call_tool`, `search_tools`, and the structured-output submission name are now
one reserved framework namespace and collide at registration instead of being
shadowed. This slice adds no gateway, discovery, grant, routing, or
provider-native dynamic-tool behavior, and it does not change default provider
payloads. Persisted prerelease exposure authority without a catalogue revision
is rejected rather than supported through a compatibility path.

### Portable workspace branches reach retained E2B allocations

Workspace adapters now expose typed branch capabilities for isolation, net
changes, cooperative atomic publication, recovery, retention, and lifecycle
inspection. Unsupported remains the exact default. An explicitly enabled
`RunnerWorkspace` on `E2BRunner` retains its bounded branch journal and private
overlay inside the allocation, supports fresh-process recovery by branch ID,
and shares the local isolation, conflict, publication, rollback, and resource
conformance contract when paired with an explicitly durable, cross-process
binding-claim provider. Public evidence contains content identities only; raw
files, provider handles, credentials, environment data, and command output stay
inside the provider boundary.

`LocalWorkspace` now applies both durability boundaries: durable creation,
recovery, retention, and recoverable-by-ID inspection require a branch journal
whose typed durability is `durable` and a provider whose typed claim scope is
`durable`. `SessionWorkspaceBranchStore` preserves the wrapped session store's
exact durability declaration, so development-only stores such as
`InMemorySessionStore` cannot advertise or admit cross-process durability. The
built-in process-local authority registry continues to support attached local
branches but cannot activate durable recovery by itself.

The public application manifest and generator plan advance from schema version
9 to version 11, and the server contract advances from version 22 to version
24, so `cayu inspect`, server environment inventory, generated clients, and
packaged control-plane consumers can inspect both the bounded branch declaration
and the actual content-free lifecycle states of attached branches.
Regenerate committed manifests, plans, and API clients, and upgrade separately
deployed servers and dashboards together. No storage migration is required.

### OpenRouter is a first-class provider choice

Generated applications can now select `openrouter` through `cayu new --provider
openrouter` or `CAYU_PROVIDER=openrouter`. Live use requires
`OPENROUTER_API_KEY` and an explicit `CAYU_MODEL` slug; Cayu does not select a
mutable, free, or paid default. Optional attribution and bounded router metadata
remain application-controlled, and routing preferences continue through
`provider_options["openrouter"]`.

The Chat Completions seam now preserves streamed OpenRouter
`reasoning_details` as opaque private state and replays the complete unchanged
sequence across tool continuations, retries, recovery, and durable stores.
Selected-route evidence and effective model identity are bounded, OpenRouter
errors retain typed retry/context identity, and cache-read, cache-write, and
reasoning usage normalize without treating provider-reported cost as a Cayu
PriceBook estimate.

### OpenAI Responses background work survives worker loss

`OpenAIProvider(background=True)` now starts stored, streamed Responses API
background operations and durably binds their response ID and accepted sequence
cursor to Cayu's provider-operation recovery contract. Recovery retrieves
offline completions or resumes after the last accepted OpenAI event without
duplicating transcript output, terminal events, usage, or cost settlement.
Cancellation targets the same response and preserves completion when it wins a
race. The default OpenAI path and every unsupported provider remain synchronous.

OpenAI does not document exact key-only recovery for a lost create
acknowledgement, so Cayu reports generic `ambiguous_submission` evidence instead
of retrying or heuristically searching for a response. Background storage,
retention, ZDR, latency, account, model, region, and project-policy tradeoffs are
documented in `cayu guide providers` and must be accepted explicitly by enabling
the provider option.

### Fork groups can execute through durable task dispatch

Fork groups can now opt into `execution_mode="task-dispatch"`. Branch,
replacement, and tool-free evaluator invocations are linked to deterministic
`TaskStoreDispatcher` tasks before they become claimable, and ordinary workers
provide leases, heartbeats, reclaim, cancellation, and terminal settlement.
Fresh coordinators reconstruct the durable graph across in-memory, SQLite, and
PostgreSQL stores. Workers reject missing links, changed envelopes, stale group
authority, and execution-profile drift before provider or tool work.
Task-backed attempts use the reserved `<task_type>.fork-group.v1` queue
namespace. Workers from before this release do not claim that namespace, so a
rolling deployment installs the new workers first and enables task-backed fork
groups only after their worker pool is ready.
Read-only SDK inspection, a protected bounded server route, `cayu session
fork-group`, and the packaged task-detail view expose group recovery, attempt,
task, lease, run-epoch, profile, and terminal state without prompt or output
bodies.

Fork-group operation records advance to schema version 3. This prerelease
format intentionally rejects schema-v2 records rather than guessing missing
task-dispatch authority. Drain or inspect existing fork groups before upgrade,
or recreate the prerelease store. Mixed coordinator access to schema-v2 and
schema-v3 records remains unsupported; the versioned worker namespace prevents
that prerelease record boundary from granting old workers new execution
authority.

### Bounded cross-source recall preserves exact evidence and authority

`RecallEngine` now coordinates independently bounded knowledge and transcript
sources, validates exact canonical records, and applies deterministic,
caller-versioned weighted reciprocal-rank fusion. `RecallSituation` requires an
explicit knowledge access scope and explicit transcript session IDs;
`RecallResult` reports exact revision/locator evidence, source coverage,
truncation, and fusion diagnostics. Recall is intentionally retrieval-only and
does not automatically expose candidates to a model context.

Session stores add bounded narrative transcript search with identical
in-memory, SQLite, and PostgreSQL behavior. Only user/assistant `TextPart`
content is indexed; thinking, tools, provider state, system messages, and
non-text parts are excluded. A portable case-folded document uses collision-free
hex identities for ordinary terms and fixed-size SHA-256 identities for long
terms, giving Python, SQLite FTS5, and PostgreSQL GIN identical long-token,
Unicode, and token-boundary semantics. Phrase and distinct-term coverage
outrank bounded repetition. Results are relevance-ranked
before page truncation, and an exceeded scan ceiling fails closed without
exposing an arbitrary partial ranking. Opaque session terms constrain candidate
work inside each backend index.
Explicit session scoping, score-bound keyset cursors, scan ceilings, and byte
ceilings prevent global or unbounded transcript search.

Recall continuations now advance only through the contiguous per-channel prefix
present in the returned fused result, so fusion-head and result-byte clipping do
not skip omitted transcript hits. Optional semantic knowledge lookup has its own
deadline and no longer discards successful lexical evidence when it fails.
Custom fusion implementations must publish their own configuration-matched
strategy identity instead of claiming WRRF provenance.

Storage revision 46 is a deliberate breaking boundary because session-store
binaries now promise the indexed search capability. It does not backfill or
reinterpret any pre-revision-46 transcript row. Migration fails before changing
the schema when the transcript table is populated; recreate that Cayu database
before starting this build. Empty stores may advance to revision 46 and fresh
stores are created directly with the final projection and indexes. Cayu carries
no transcript compatibility or projection-repair path.

The transcript index version records Python's Unicode tokenizer database, and
durable stores persist the same identity. A mismatch fails startup and requires
a clean database; it is never repaired or migrated in place. Cancelled SQLite
transcript reads return to the caller promptly while the physical worker
remains connection-fenced until it settles.

The public hermetic cross-source corpus freezes backend-parity identities and
measures recall, false results, stale revisions, authorization leaks, locator
correctness, honest partial coverage, candidate/byte overhead, multilingual
queries, duplicate provenance, and short follow-ups without provider calls.

### Generated Evals targets and immutable baseline indices

Generated project serving now publishes a bounded, stable evaluation target for
every registered agent while retaining executable authority only in process.
Revision 47 adds the origin-aware immutable Evals result index,
actor-attributed baseline pointers, and idempotent baseline mutation audit. It
indexes existing fresh results without copying or fabricating execution
documents. Every fresh-result writer must maintain that index atomically, so
revision-46 workers must be stopped before migration and cannot share the
migrated database.

### Tool exposure remains continuous across durable interactions

Ordinary same-session resumes and queued dispatches now seed the next policy
request from the latest runtime-attested durable exposure profile. This keeps
phase selection and `profile_changed` evidence continuous across process
reconstruction; malformed or caller-authored lookalike evidence fails closed.

Tool exposure now emits the typed, content-minimized `tool.exposure.recorded`
evidence reserved by the public contract: profile and resolved fingerprint,
registered/ceiling/exposed counts, provider/model/step identity, and profile
transition state, with no separate tool-name list, tool definitions, arguments,
or policy reasoning. Application-selected profile ids are public and must be
stable non-secret labels. Conversational request footprints advance to schema
version 3 and bind the same exposure summary to their keyed tool-manifest and
cache-prefix identities. `LLMJudge` now runs under a durable zero-tool
capability ceiling even when its registered agent has tools; adversarial
candidate content cannot expose or execute them. The paired tool-exposure
economics fixture reports requests, retries, cache categories, provider usage,
quality, and cost without claiming a universal winning strategy.

### Local workspace branches survive process replacement

An exact `LocalWorkspace` can create an isolated branch from a complete
observed workspace revision. Branches expose the ordinary workspace API,
deterministic content-free net changes, explicit rollback, and conflict-checked
publication. Source snapshots, overlays, evidence, lifetime, and active branch
count are bounded; unsafe paths, symlinks, special files, stale baselines, and
publication conflicts fail closed. Other workspace backends remain explicitly
unsupported.

Local branches can opt into durable recovery by supplying a
`WorkspaceBranchStore`, such as the runtime's `SessionWorkspaceBranchStore`
adapter for `SessionStore`, together with stable branch, idempotency, run-epoch,
and binding authority. Creation, publication intent and progress, commit,
rollback intent, rollback, conflict, expiry, failure, and ambiguity survive
process replacement across bundled file-backed SQLite and PostgreSQL stores.
Recovery mutates only source paths that still match an exact recorded before
state, recognizes already-applied paths, and reports durable ambiguity instead
of guessing when external content appears. Stale run owners remain fenced
through mutation and terminal settlement, and publication keys stay bound to
their first bounded change-set attempt.

### Deterministic completion verifiers publish independently owned decisions

Applications can register a side-effect-free deterministic completion verifier
under the exact durable verifier identity carried by a work contract, then ask
`CayuApp.verify_completion_proposal(...)` to evaluate a persisted proposal. The
runtime resolves and invokes the adapter with bounded immutable context, binds
its outcome to the live durable claim and frozen contract, and publishes the
decision without applying it to task or session state. Exact completed retries
reconcile from the store without requiring the process-local adapter, while
missing registrations, provider verifier kinds, malformed outcomes, conflicting
identity, and capacity exhaustion before claim mutation fail closed.

The complete contract, task binding, attempt, proposal, verifier claim,
decision, and decision-application receipt lifecycle persists with matching
semantics in `InMemoryTaskStore`, `SQLiteTaskStore`, and `PostgresTaskStore`.
Session execution authority is also durable: an ordinary admission and a
contracted task attachment race to one database-owned decision, and neither
process restart nor task terminalization weakens the winner.

Breaking storage revision 49 adds those task-store records and the task's
immutable contract reference. Stop all revision-48 and older task workers, take
an application-consistent backup, run `cayu storage migrate`, and confirm
revision 49 before starting current workers. Existing ordinary tasks migrate
with no contract binding. Mixed-version task workers and application-only
rollback are unsupported because older workers can complete contracted tasks
through an ordinary terminal entrance.

`CayuApp.apply_completion_decision(...)` owns the public transition from a
durable verifier decision to task state. It validates the immutable authority
chain, applies the bounded exact request through the cancellation-quiescent
store boundary, and requires the atomic application receipt before returning
the applied task. Exact retries replay the receipt snapshot, including after
later task progress, while accepted results remain application-owned and must
be reconstructed from a durable result reference whose digest matches the
accepted proposal.

## v0.3.0

`v0.3.0` hardens Cayu's durable runtime contracts while extending the
reproducible evidence, knowledge, workspace, task, browser, and evaluation
foundations introduced since `v0.2.1`.

### Upgrade from v0.2.1

Stop all `v0.2.1` and older workers, take application-consistent backups, and
upgrade independently deployed servers, dashboards, generated clients, and
workers together. The server contract advances from version 10 to version 16,
and the public application manifest and generator plan advance from schema 7
to schema 9.

The storage schema advances from revision 36 to revision 45. Follow the
revision-specific migration boundaries below: revisions 39 through 45 contain
breaking durable contracts, and populated legacy knowledge or task stores may
require the explicitly documented rebuild or drain procedure. Run `cayu storage
status` followed by `cayu storage migrate` against every configured SQLite or
PostgreSQL store, and confirm revision 45 with no pending migrations before
starting `v0.3.0` workers. Mixed-version deployment and application-only
rollback across these boundaries are unsupported.

### Project serving assembles the durable Evals foundation

`cayu serve` now derives normalized project identity from `[project].name`,
release identity from `CAYU_RELEASE_ID` or the public application-manifest
fingerprint, and a durable Evals store from the project's existing SQLite or
PostgreSQL session-store declaration. Explicit loopback `--dev` may create the
project-local `data/cayu.db` default; production never invents storage. All
public identity crosses the application's workload-secret redaction boundary,
and Cayu owns and closes the assembled store.

Generated maintained-service factories carry an opaque
`ProjectControlPlaneContext` into the server assembler. Existing factories
remain source-compatible and receive an actionable `cayu check` warning plus a
conservative, idempotent `cayu generate service-context` migration. Explicit
`EvalsConfig` remains authoritative and is never field-merged with automatic
state. Execution-target assembly is a later slice, so automatically assembled
projects currently report `eval_target_not_configured` and do not mount Evals
mutation routes or workers.

### Control Plane Evals now publishes operation-level readiness

The Evals navigation and direct route now remain discoverable even when a
deployment has not assembled the Evals catalog. The page renders the server's
independent readiness for captured evaluation, catalog reads and writes,
captured-result persistence, scenario conversion, fresh launches,
cancellation, comparison, and reports. Unready pages do not probe absent Evals
endpoints, and planned framework work is distinguished from a genuine
deployment or runtime limitation.

The control-plane contract advances from version 13 to version 14 with the new
required `capabilities.evals_readiness` projection. Its closed state and reason
codes are discovery metadata rather than authorization: authentication,
mutation policy, and operation preconditions remain authoritative at the
underlying routes. Independently deployed servers, generated clients, and
dashboards must be upgraded together. This first delivery slice does not yet
assemble Evals storage or execution targets automatically and adds no durable
writes or workers.

### Tool exposure now governs frozen model-step request profiles

Cayu now provides immutable `RegisteredToolCapability` summaries, bounded
`ToolExposurePolicyRequest` and `ToolExposureDecision` records, deterministic
expose-all and static named-profile policies, and `resolve_tool_exposure(...)`.
Resolution uses detached policy input, accepts names only, rejects policy
mutation and unknown or out-of-ceiling selections, restores canonical
registration order, and binds the resolved profile to exact schema and
definition fingerprints without exposing live tool or environment objects.
Capability summaries are derived once at agent registration and reused by
execution-profile resolution.

`CayuApp.register_agent(..., tool_exposure_policy=...)` now applies that
contract end to end. Cayu resolves one registration-ordered exposure snapshot
before context pressure and official token counting, sends exactly that subset
through OpenAI, Anthropic, Chat Completions, Bedrock, and Vertex requests, and
reuses the same snapshot for generic retries and context-overflow recovery.
The default remains expose-all, and the runtime-owned structured-output tool is
preserved independently of application exposure.

A provider call for a registered tool absent from the frozen request is blocked
before `ToolPolicy`, approval, hooks, secret resolution, environment access, or
tool execution. Cayu emits typed `not_exposed_in_request` evidence without
arguments and appends a provider-valid error result. Compact snapshot authority
survives ordinary tool-round recovery and approval or user-input interruption,
while exposed calls continue through every existing authorization and execution
control.

### Bounded fork groups are durable public runtime operations

`CayuApp.run_fork_group(...)` now freezes one terminal source checkpoint and
execution profile, runs 2-16 caller-named sibling sessions under bounded
parallelism and one causal budget, applies registered deterministic gates, and
admits only bounded allow-listed evidence to a tool-free evaluator. Lifecycle,
branch evidence, one validated selection, failures, and exact-request replay
are durable across in-memory, SQLite, and PostgreSQL session stores. Version 1
fails the group if any sibling or gate fails while preserving every branch for
inspection.
Atomic source digests prevent same-epoch source drift while siblings are being
created. Revision-fenced lifecycle publication prevents stale coordinators from
replacing a terminal result, reconciles lost commit acknowledgements, and sends
nonterminal child sessions through ordinary Cayu recovery after process loss.
One renewable store-backed execution claim prevents applications sharing a
store from concurrently resuming the same group. The tool-free evaluator's
exact execution profile is frozen before durable admission, and extension
failures are recorded only through bounded, secret-redacted diagnostics.

### Workspace mutation attribution is explicit and fail-closed

Workspace revision deltas no longer imply per-tool causality. Mutation receipts
now distinguish exclusive tool attribution, concurrent ambiguity, and
external/unknown changes; exact attribution requires stable resource identity
plus matching adapter-provided writer-isolation evidence at both ends of the
window. Overlapping in-process windows taint every participant, edits between
windows remain separate gap evidence, and direct workspace operations are
reconciled against independently observed endpoints with bounded content-free
projections. Private-argument and dynamic multi-call quarantine uses a fixed
projection with no direct-operation hashes, metadata, counts, or gap evidence,
cannot claim exact attribution, and clears the process-local gap baseline so a
later receipt cannot resurrect quarantined evidence. Built-in bindings default
to unknown isolation.

Terminal binding finalization records an unattributed delta from the last
durable after-window observation, and session forks explicitly report shared or
unproven workspace lineage without claiming an isolated derived revision. The
new evidence is additive JSON in existing events and round-trips through all
built-in session stores; no storage migration is required.

### Derived knowledge indexes publish exact identity and readiness

`KnowledgeEmbeddingIdentity` now binds every comparable derived embedding to
its exact entry revision, optional chunk, projection content, embedding space,
preprocessing, generator, and index representation. Independent
`KnowledgeIndexReadiness` events use compare-and-swap sequence fencing,
attempt fencing, idempotent operation replay, bounded authorized high-water
pages, and durable restart behavior across in-memory, SQLite, and PostgreSQL.
Lexical-only custom stores keep optional extension hooks instead of pretending
to support embeddings.

`InMemoryEmbeddingKnowledgeStore` and `PostgresEmbeddingKnowledgeStore` now keep
canonical publication provider-free and consume committed changes through
bounded `process_embedding_changes(...)` workers with independent change and
projection-record budgets plus deterministic continuation. The crash-safe order is
pending readiness, vector commit, ready readiness, then outbox acknowledgement.
Semantic/hybrid search is read-only, rejects non-ready or incompatible rows,
and returns machine-readable `KnowledgeIndexCoverage`; explicit bounded
backfill retries failed or missing projections.

Breaking storage revision 44 preserves canonical revision-43 knowledge and
adds the readiness event/current tables. PostgreSQL drops pre-identity
`cayu_knowledge_embeddings` rows during migration because vectors are derived
and cannot be safely assigned the missing identity. Stop older workers, migrate
once, and rebuild semantic projections; Cayu does not add a legacy read path or
fabricate readiness.

### Knowledge-store conformance is adversarial and explicit

The shared `KnowledgeStore` suite now registers each in-memory, SQLite, and
PostgreSQL backend with explicit lifecycle, durability, and optional-capability
claims. Reusable scenarios cover compare-and-swap revisions, owned immutable
results, authorization, atomic failure, exact change publication and page
metadata, portable ordering, lifecycle guards, projection readiness, and
embedding-space isolation. Ten deliberately broken adapters prove that each
scenario detects its intended defect instead of merely replaying happy paths.

Structured knowledge query terms and phrases that normalize to no searchable
tokens now fail at `KnowledgeQuery` construction consistently across backends.
PostgreSQL embedding startup also validates the revision-bound table's primary
key, checks, composite cascading foreign key, and required ready B-tree indexes;
a same-named but structurally incompatible index no longer survives `CREATE`,
`MIGRATE`, or `VALIDATE` startup. These checks harden the rebuildable revision-44
derived table and require no new storage revision.

### Knowledge revisions carry evidence and publish atomic changes

Knowledge create, append, and owned-publication operations now accept immutable
`KnowledgeEvidence` bound to an exact entry revision and optional exact chunk.
Lifecycle-only successors inherit and rebind evidence; content-changing
successors require callers to supply it explicitly. Evidence participates in
publication idempotency, bounded authorized reads, defensive copying, and
global collision protection across the in-memory, SQLite, and PostgreSQL
backends. Revision-42 publication receipts remain replayable after migration
when the retry carries no evidence; evidence-bearing requests never use the
older entry-and-chunks-only digest.

Every successful canonical knowledge mutation now emits one metadata-only,
before/after-audience-bound `KnowledgeChange` in the same transaction. A scope
that loses access still receives the removal/update signal needed to clear stale
derived state; expiration cannot make already-published work disappear. Bounded
change pages accept at most `MAX_KNOWLEDGE_CHANGE_LIMIT` records, expose an
honest store-owned accessible high-water mark, and reject
cursors beyond the current store sequence, while scope-bound leased consumers
can initialize from a full-scan baseline and provide fenced at-least-once
delivery with durable SQLite/PostgreSQL cursors. Failed writes, exact
publication replays, authorization denials, and rolled-back transactions emit
no change.

Change-consumer leases now use store-authoritative time (the database clock on
PostgreSQL), and durable acknowledgement receipts keep exact retries
idempotent even after the consumer advances again.

Evidence prefixes and multi-entry expiration changes now use portable scalar
identity ordering across the in-memory, SQLite, and PostgreSQL backends, so
bounded results and cleanup publication do not depend on database locale or
insertion order.

Owned PostgreSQL publication now acquires the global change-sequence lock only
after entry, chunk, and evidence payloads are written. Unrelated canonical
writes can proceed while a large payload is staged without weakening atomic
receipt and outbox publication.

Entry IDs and chunk IDs now have explicit portable UTF-8 byte limits shared by
canonical models, referenced evidence/receipts/changes, and every built-in
backend. Revision-43 migration rejects out-of-contract revision-42 identities
before applying DDL, avoiding backend-specific index failures. The revision-43
migration timestamp also preserves cleanup delivery for migrated entries that
expire after the outbox baseline without widening access to entries that were
already expired.

Breaking schema revision 43 adds evidence, ordered-change, and consumer-state
tables without rewriting revision-42 knowledge or fabricating historical
events. Stop pre-43 knowledge writers, run `cayu storage migrate`, and confirm
revision 43 before starting this build. Mixed revision-42/revision-43 knowledge
writers are unsupported.

### Model execution is attributable to complete immutable profiles

Execution-profile schema version 3 now binds provider-adapter behavior,
provider-visible request controls, context selection, knowledge injection,
compaction, live-state projection, application and invocation budgets,
structured output, and finalization semantics in addition to the existing
runtime, model, instruction, tool, policy, hook, environment, and effect
authority. Model dispatch, retries, recovery, explicit compaction, budget
evidence, structured-output repair, and model completion retain the frozen
governing profile instead of resolving mutable registrations again.

Governed request footprints advance to schema version 2 and reference that
profile without replacing their separate concrete-request evidence role.
Paired cost-quality comparison reports and bounded runtime-evidence reports
also advance to schema version 2 so attempt-level cost and runtime evidence can
identify the governing profile. These records remain content-free: they do not
retain raw prompts, knowledge, credentials, secrets, or unbounded schemas.

### OpenAI providers support native hosted web search

Applications can grant one registered agent immutable, typed
`OpenAIWebSearch` authority separately from Cayu-executed tools. Both the API-key
and experimental subscription providers send the native Responses API tool,
retain completed search actions, complete returned source lists, and URL
citations, and publish bounded provider-owned lifecycle evidence. Search calls
and unknown outcomes are accounted independently from tokens; current published
OpenAI call pricing is represented with source provenance, while unavailable
pricing remains explicitly unpriced. Strict budgets reject hosted search when a
hard per-response call ceiling cannot be established.

The public application manifest and generator plan advance from schema version
8 to version 9 because hosted-tool authority participates in registration and
execution identity. Regenerate committed manifests and generated plans; older
schema documents are not interpreted as granting hosted search. The server
contract advances from version 15 to version 16 because usage and cost
projections add hosted-search resource fields. Upgrade independently deployed
servers, packaged dashboards, and generated clients together. This change does
not require a storage migration. Paired cost-quality reports advance from schema
version 2 to version 3 so Compound and other comparison consumers retain hosted
search calls, unknown outcomes, and their separately priced resource cost.

### Fork and workspace branch authority fails closed

`CURRENT_CHILD` session forks now require an attributable application authority
decision even when their structural profile fingerprints are equal. Provider
changes always project and preflight portable history, including same-model
transitions. Local workspace branches now reject source/private per-directory
path-semantics mismatches and revalidate those semantics before publication.

### Knowledge updates are immutable, revision-addressed publications

Knowledge entries now retain immutable revisions and a transactional current
revision pointer. Every chunk belongs to an exact entry revision; compare-and-
swap publication permits only the successor of the caller's expected current
revision, and concurrent stale writers receive a typed conflict. Current and
historical reads are explicit, lifecycle changes append revisions, current-only
search and list operations cannot surface stale material, and hard deletion
removes the complete revision history. In-memory, SQLite, and PostgreSQL stores
share the same revision, access-control, publication-receipt, and defensive-copy
contract. Runtime context candidates and knowledge-facing APIs carry the exact
revision they expose.

Historical entry and chunk reads now require authorization for both the exact
snapshot and the logical entry's current revision, so an older active revision
cannot bypass a later tombstone or access restriction. Authorized principals can
still retire current material to `archived` or `deleted` without being granted
read access to the retired state; promotion and reactivation continue to require
destination access. Revision exhaustion is rejected before mutation with the
same error across all built-in backends.

The server contract advances from version 11 to version 12 because knowledge
entry and chunk representations now require their exact revision. Upgrade
independently deployed servers, packaged dashboards, and generated clients
together.

Breaking schema revision 42 replaces the mutable knowledge layout. Fresh stores
and stores whose legacy knowledge tables are all empty migrate normally. A
populated pre-42 knowledge store is refused before Cayu changes its schema,
data, or migration ledger: stop older writers, take an application-consistent
backup, and explicitly replace/reset that database rather than fabricating
revision history. Run `cayu storage status` followed by `cayu storage migrate`,
then confirm revision 42 before starting current workers. Mixed pre-42 and
revision-42 knowledge writers are unsupported. Revision-42 startup also verifies
the complete knowledge table, constraint, current-view, search-structure, and
required-index contract and refuses a damaged or conflicting schema before
serving reads.

### New runs use one atomic model target

`RunRequest.target` now accepts an optional exact
`ModelTarget(provider_name=..., model=...)`. It replaces the independent
`RunRequest.provider_name` and `RunRequest.model` fields, and the server run
body likewise replaces `model` with `target`. Update Python callers and
generated server clients together; the removed fields are rejected rather than
silently combined. When `target` is absent, Cayu continues to use the agent's
model and its configured provider or normal model-pattern/default routing.
The server contract advances from version 10 to version 11 for this breaking
request-body change.

### Local workspaces support bounded speculative branches

An exact `LocalWorkspace` can now create an isolated, process-local branch from
a complete observed workspace revision. Branches expose the ordinary workspace
API, deterministic content-free net changes, explicit rollback, and
conflict-checked all-or-none publication. Source snapshots, overlays, evidence,
lifetime, and active branch count are bounded; unsafe paths, symlinks, special
files, stale baselines, and publication conflicts fail closed. Other workspace
backends remain explicitly unsupported, and durable reconstruction after
process loss is not part of this first slice.

### Queued dispatch is bound to durable execution profiles

Queued tasks now retain the target session instance, source and required
execution-profile fingerprints, and deterministic terminal handoff identity.
Workers validate that authority before provider, tool, verifier, environment,
or other governed work begins, and restart reconciliation settles the exact
session/task outcome without redispatching completed work.

Breaking schema revision 40 installs the queued-dispatch handoff indexes and
marks the new profiled dispatch envelope as the only supported queued payload.
Before migrating a shared session or task store, stop every revision-39-or-
older dispatch producer and worker, take an application-consistent backup, and
drain or explicitly settle every legacy task type configured on any
`TaskStoreDispatcher`. This includes the default `cayu.dispatch` type and every
application-defined custom task type. After all older processes are quiescent,
run `cayu storage status` followed by `cayu storage migrate`, then confirm
revision 40 before starting current workers. Mixed revision-39/revision-40
operation and application-only rollback across this boundary are unsupported.

### Knowledge access is explicit and retrieval foundations are reproducible

Every built-in knowledge store operation now requires a principal-derived
`KnowledgeAccessScope`, supplied per operation or bound to the store. The scope
is enforced inside memory, SQLite, and PostgreSQL reads, searches, mutations,
chunk access, embedding paths, and publication-receipt replay. Runtime context
injection, knowledge tools, indexing, and review carry the same scope; callers
cannot widen a store-bound scope. Trusted maintenance must opt into the explicit
privileged scope. Global chunk-identity occupancy is authorized before it is
reported: foreign-scope collisions fail with `KnowledgeAccessDenied`, authorized
collisions use `KnowledgeChunkConflict`, and PostgreSQL serializes entry, chunk,
and publication identities in one server-side ordered lock batch. The remember
tool preserves those deterministic outcomes as access denial or publication
conflict instead of misreporting them as an outcome-ambiguous write, but only
after an authoritative receipt lookup proves publication absent. An unavailable
receipt lookup preserves the ambiguous outcome of post-commit extension work.

Breaking schema revision 41 stores the immutable authorization projection beside
each knowledge publication receipt so exact replay remains safe after an entry is
hard-deleted. Stop pre-41 workers and take an application-consistent backup before
migrating. Existing receipt authorization is deliberately not inferred or
backfilled: databases with populated pre-41 knowledge publication receipts must be
recreated. Empty receipt tables migrate normally. Run `cayu storage status`
followed by `cayu storage migrate`, then confirm revision 41 before starting
current workers. Mixed pre-41 and current knowledge writers are unsupported.

The memory foundation also adds a deterministic weighted reciprocal-rank fusion
primitive with bounded channel diagnostics, an explicit revision-reset/refusal
contract, and a versioned hermetic retrieval corpus and baseline runner. These are
foundation primitives; automatic curation and context placement remain separate
future layers. WRRF configuration construction now rejects values outside its
canonical durable fingerprint domain rather than accepting a configuration that
can fail only after fusion work. Its weight maps are deeply immutable, and
`model_copy(update=...)` revalidates updated values before returning a new
configuration.

### Durable tasks retain immutable invocation provenance

Tasks now carry a Cayu-minted invocation identity and their immediate execution
source through claims, worker replacement, scheduling, session attachment, and
terminal settlement. Server-created work also retains its verified product
subject, so replacement workers can reconstruct the exact task provenance
without trusting caller-authored identifiers.

Breaking schema revision 39 applies this immutable origin contract to tasks and
durable dispatch. Stop pre-39 workers and take an application-consistent backup
before migrating. Populated prerelease task stores cannot be assigned truthful
origins and must be recreated; empty task stores migrate normally. Run
`cayu storage status` followed by `cayu storage migrate`; migration passes
through revision 39 before the breaking revision-40 queued-dispatch boundary
described above. Confirm revision 40 before starting current workers. Generated
product-operation stores also add a required originating-subject column;
recreate populated prerelease product databases rather than fabricating that
authority.

### Worker task terminalization survives lost acknowledgements

Worker-claimed task completion and failure now commit a deterministic terminal
receipt atomically with task state. Exact retries return the original terminal
task after lease clearance, while changed worker, kind, payload, or digest
intent fails closed. `CayuApp` and `run_task_worker(...)` use a bounded,
observable retry helper for acknowledgement-ambiguous store failures; claim
loss, deterministic operating-system failures, validation, conflicts, and
cancellation are not retried. Success and uncertainty expose elapsed time and
applied backoff, and worker/dispatcher loops preserve an independently won
terminal outcome without masking same-key changed intent. This is durable task
state idempotency, not an exactly-once guarantee for external effects.

Additive schema revision 38 installs the receipt table in SQLite and PostgreSQL.
Revision-37 binaries remain compatible with the new table, but new built-in
task stores require revision 38. Current workers also require the breaking
revision-39 task-provenance boundary and the breaking revision-40 queued-dispatch
boundary described above; migrate the shared database through revision 40 before
deploying them.

### SQLite knowledge updates no longer scan the global FTS corpus

SQLite knowledge chunks now share a stable integer identity with their FTS5 rows.
Updating, replacing, pruning, or deleting one entry addresses only that entry's
chunks, avoiding corpus-sized work while the shared SQLite writer lock is held.
Search behavior and BM25 ranking are unchanged.

The knowledge migration advances the storage schema from revision 36 to
breaking revision 37 before the additive revision-38 task receipt migration and
breaking revision-39 task-provenance boundary, followed by the breaking
revision-40 queued-dispatch boundary. Stop older workers, drain every configured
legacy dispatcher task type as described above, take an application-consistent
backup, run `cayu storage status` followed by `cayu storage migrate`, and confirm
revision 40 before restarting current workers. The SQLite migration rebuilds
legacy knowledge FTS rows in one transaction. After an ambiguous interruption,
run `cayu storage status`: retry when revision 36 remains, or continue through
the later migrations when the complete revision 37 commit is already visible.
PostgreSQL records revision 37 without changing its knowledge schema, then adds
the shared terminalization receipt table at revision 38 before continuing
through revisions 39 and 40.

## v0.2.1

`v0.2.1` gives durable Cayu sessions an explicit execution identity and hardens
the boundaries that carry model, tool, workspace, knowledge, and MCP work across
retries, restarts, and operator-directed changes.

### Highlights

- Sessions persist a versioned execution profile covering their model target,
  provider configuration, tools, approval policy, environment, context policy,
  and other execution-critical inputs. Ordinary resume fails closed on drift;
  applications can explicitly inspect and authorize a compatible profile
  adoption at a safe boundary.
- Model targets can change through an atomic durable transition rather than
  mutating live agent configuration. The selected provider and model remain
  attributable through pending work, recovery, forked sessions, and restart.
- Every new session records immutable root-invocation provenance. Derived
  sessions preserve the same root while recording their immediate execution
  source, and the protected server derives authenticated provenance instead of
  accepting client-authored identity claims.
- Stdio and Streamable HTTP MCP transports now enforce validated per-message,
  aggregate-response, idle-timeout, and absolute-deadline limits. Ambiguous
  timeout, cancellation, and peer-failure paths fence or terminate uncertain
  shared sessions before reuse.
- Model-authored knowledge publication is operation-owned and receipt-backed
  across the built-in stores. Acknowledgement loss reconciles against immutable
  evidence instead of compensating by deleting a shared deterministic entry.
- Active `SyncBinding` generations reserve both source and target workspace
  identities before provisioning, copy, and sync-back work. Bounded workspace
  reads, runner listings, attachment limits, S3 deletion, provider cleanup,
  reasoning-state replay, child-session identity, virtual-egress authority, and
  internal event namespaces also fail closed at their public boundaries.
- `cayu cloud` validates application slugs, distinguishes local and production
  contexts, reports bounded deployment diagnostics, and waits for Agent service
  health before declaring a deployment ready.

### Upgrade from v0.2.0

Python 3.11 or newer is required. Stop all `v0.2.0` workers and take an
application-consistent backup of every configured SQLite or PostgreSQL store
before upgrading. Do not run mixed `v0.2.0` and `v0.2.1` processes against the
same stores.

The storage schema advances from revision 34 to revision 36. Revision 35 adds
operation-owned knowledge-publication receipts and is a mixed-writer boundary.
Revision 36 requires immutable invocation provenance on every session. Because
existing populated `v0.2.0` session stores never recorded that provenance, Cayu
cannot truthfully infer it: archive any evidence that must be retained, then
recreate each database containing session rows. Do not edit the database or
fabricate invocation identities to bypass this guard. Empty databases and
databases without session rows migrate normally. Run `cayu storage status` and
`cayu storage migrate` against every explicitly configured session store,
budget ledger, eval store, task store, and knowledge store, then confirm
revision 36 with no pending migrations before starting `v0.2.1` workers.

The server contract advances from version 9 to version 10. Upgrade independently
deployed servers, packaged dashboards, and generated clients together. Portable
trajectory documents advance from schema version 2 to version 3; regenerate
version-2 exports from their authoritative source rather than assigning invented
invocation provenance during loading.

### Verification

Install `cayu==0.2.1` in a clean environment and verify `cayu version`,
`cayu cloud --help`, and `cayu check --json`. Use fresh stores for a
current-contract smoke test, then exercise a durable session through restart,
an explicit model or execution-profile transition, durable knowledge
publication, one bounded MCP call, and the packaged `/cayu/` dashboard.

## v0.2.0

`v0.2.0` makes Cayu's durable runtime directly operable as a production agent
system: completed sessions can become portable eval corpora, delayed tasks stay
store-gated until their durable availability time, the packaged dashboard owns
the authenticated eval workflow, and the reserved `cayu cloud` command now
supports deploying and operating Cayu Cloud applications.

### Highlights

- Runtime-native evals can capture bounded terminal session evidence, promote
  it into reviewable portable corpora, execute those corpora through the same
  trusted local core, publish durable results, and compare compatible runs.
- The packaged `/cayu/` dashboard adds corpus management, durable eval-run
  control, result inspection, comparisons, CI export, and delayed-task
  visibility against the versioned server contract.
- Tasks accept an optional UTC availability time. The store remains
  authoritative for eligibility, future work cannot be claimed early, and
  concurrent workers retain the existing lease and acknowledgement-loss
  guarantees.
- `cayu cloud` provides authenticated login, deployment, environment and secret
  management, service inspection, rollback, and bounded operational evidence
  without changing Cayu's root Python exports or durable runtime schemas.
- Public boundary objects, provider traffic, tool results, vault values,
  operational evidence, and eval records now take owned portable snapshots and
  reject malformed, non-finite, or otherwise unsafe input before it can become
  durable or externally dispatched.

### Hardening since v0.2.0rc1

- Interaction transitions, terminal recovery, gated-loop replay, and public
  operation settlement now require positive, lifecycle-scoped durable evidence
  and recover safely after acknowledgement loss or worker replacement.
- Runner preflight validates commands and environment removals before secret
  resolution, while the worked Modal runner applies the same ownership and
  hostile-input boundary before SDK dispatch.
- Tool output suppression, duplicate interaction model names, malformed webhook
  signatures, and out-of-domain eval comparison scores now fail explicitly and
  safely.
- Provider, approval, budget, usage, vault, and eval evidence is detached from
  caller-owned mutable inputs, and HTTP/retry metadata is validated before use.

### Upgrade from v0.1.0

Python 3.11 or newer is required. Stop all `v0.1.0` workers, take an
application-consistent backup, and upgrade independently deployed Cayu servers,
dashboards, generated clients, and workers together. Do not run mixed `v0.1.0`
and `v0.2.0` processes against the same stores.

The storage schema advances from revision 29 to revision 34. Run
`cayu storage status` followed by `cayu storage migrate` against every
explicitly configured SQLite or PostgreSQL session store, budget ledger, eval
store, and task store, then confirm revision 34 with no pending migrations
before starting `v0.2.0` workers. Revision 34 includes the durable eval catalog,
run lifecycle, and delayed task availability contracts.

### Verification

Install `cayu==0.2.0` in a clean environment and verify `cayu version`,
`cayu cloud --help`, and `cayu check --json`. Use fresh stores for a clean
current-contract smoke test, then exercise a representative durable session,
eval run, delayed task, and `/cayu/` dashboard journey before production
rollout. This release does not claim mixed-version operation or compatibility
with durable stores created by earlier prereleases.

## v0.2.0rc1

This is the first release candidate for `v0.2.0`. It freezes the current
runtime, evaluation, and delayed-task contracts for clean-install and
fresh-store validation. Bug fixes discovered during candidate testing may ship
in `v0.2.0rc2`; otherwise the final release should change only version and
release metadata.

### What this candidate validates

- Completed production sessions can become bounded, reviewable eval
  trajectories and portable corpora, then run through the same trusted local
  execution core used by runtime-native evals.
- The packaged dashboard supports the complete authenticated eval workflow:
  corpus management, durable run control, result inspection, compatible
  comparisons, and dashboard-to-CI export.
- Provider cursor recovery, interruption handling, lossless trial outcomes,
  evidence provenance, and cost-aware comparisons remain explicit across
  retries, restarts, and unavailable evidence.
- Durable tasks can be scheduled with an optional UTC availability time. The
  store remains authoritative for eligibility, concurrent claimers cannot take
  future work early, and the dashboard reports durable configuration without
  trusting the browser clock.

### Candidate verification

Install `cayu==0.2.0rc1` into a clean Python 3.11-or-newer environment and use
fresh SQLite and PostgreSQL stores. Fresh stores initialize at schema revision
34, which includes durable eval state and delayed task availability. Verify
`cayu version`, run `cayu check --json`, execute the current-contract test suite,
and exercise a representative durable session, eval run, and delayed task. This
candidate does not claim mixed-version operation or compatibility with durable
stores created by earlier prereleases.

## v0.2.0.dev0

### Upgrade from v0.1.0

The storage schema advances from revision 29 to revision 33. Revision 30 is an
additive PostgreSQL index rebuild that keeps direct-child session traversal in
the same bytewise identifier order as SQLite, memory, and Python validation.
Revision 31 records runtime ownership of fresh-input markers and raises the
compatibility floor so older workers cannot expose that private marker as
ordinary event payload. Revisions 32 and 33 add the durable eval catalog, run
lifecycle tables, and their target-leading query indexes.
Stop all `v0.1.0` workers, take an application-consistent backup, and run
`cayu storage status` followed by `cayu storage migrate` against every
explicitly configured SQLite or PostgreSQL session store, budget ledger, and
eval store. Confirm revision 33 with no pending migrations before starting
post-release workers, and do not run mixed `v0.1.0` and development-version
workers.

### Completed production sessions can become eval trajectories

`trajectory_from_session(...)` now reconstructs a completed or failed durable
session tree as the same serializable `Trajectory` used by fresh runtime-native
evals. It is a read-only historical-evaluation boundary: it invokes no provider,
tool, environment, hook, recovery, or store mutation. Descendants are admitted
from their durable start or fork sequence relative to each parent's terminal
sequence, so pre-terminal background work is retained and later forks are not.
Every admitted node must independently satisfy the exact terminal-evidence
contract, one retained-evidence budget applies to the complete admitted tree,
and closure changes, contradictory lineage, or a configured tree-depth overflow
fail with stable typed errors. Node construction validates each captured record
once and validates the completed tree once, so deep accepted trees do not incur
quadratic subtree copying.
Retained start and fork origins must carry the runtime-owned direct parent, and
fork source identity must agree with that parent, including when a child session
is promoted directly as the selected root. Matching caller-authored lineage
text is discarded at built-in store ingestion and cannot satisfy promotion.
Admission reads a dedicated minimal lineage projection containing only
pre-hydration-bounded structural identity and payload-free origin identities.
Session display fields and event JSON are never selected, so a large field or
event on a later excluded child cannot amplify capture memory or introduce
backend-specific JSON transport eligibility. The caller's session limit applies
only to retained evidence; excluded candidates use a separate hard-bounded
minimal lineage walk. PostgreSQL schema revision 30 rebuilds the existing
direct-child traversal index with bytewise identifier collation, keeping Unicode
keyset order identical across PostgreSQL, SQLite, and memory without sacrificing
the bounded index scan.

Workspace and artifact probes now retain capture provenance. Missing historical,
uncaptured, operationally unavailable, or truncated evidence that cannot decide
an assertion produces `unavailable` with no score; only a successfully observed
missing file or empty artifact scope is negative evidence. A partial artifact
listing may still prove a positive match from the records it did retain.

The new `ToolsCalledInOrder` assertion checks the exact model-requested tool
sequence from the durable transcript, independent of parallel scheduler event
order. The trajectory capture operation deliberately does not read current
workspace or artifact state, re-execute the application, or publish a
control-plane route. The reviewable corpus-promotion layer described below
builds on this immutable evidence boundary without changing its meaning.

### Terminal session evidence has one bounded snapshot boundary

The in-memory, SQLite, and PostgreSQL session stores can now load a completed or
failed session's exact event prefix through its matching terminal event together
with the attributed transcript, pending publication marker, run/lifecycle
boundaries, and exact complete-result byte accounting. The optional operation
rejects active, interrupted, incomplete, contradictory, or oversized evidence
with stable typed errors and never presents truncation as a complete capture.
SQL stores preflight bounded counts and conservative stored lengths before
hydrating payloads; PostgreSQL bounds the full raw JSONB representation,
including whitespace-heavy JSON string content, under a distinct transport
policy that can reject JSONB-expanded scientific-notation values without
changing the canonical limits applied to accepted evidence;
custom stores must explicitly opt in only when they provide the same guarantees.
`trajectory_from_session(...)` now consumes this storage boundary for
production-session trajectory capture. Revision 31 stores an explicit SQL proof
bit for runtime-attested fresh-input markers and raises the compatibility floor to
31. Pre-31 readers do not know that the marker is private and would expose it as
ordinary event payload, so mixed-version operation and app-only rollback are
rejected. Rows written before migration receive a false proof bit and cannot gain
runtime authority from payload text alone. The authenticated, stateless dashboard
workflow described below consumes this boundary without adding draft persistence
or eval execution.

### Production sessions produce reviewable portable eval candidates

`build_promotion_candidate(...)` projects an eligible terminal trajectory into
one bounded, redacted, identity-free candidate containing caller input, public
assertion evidence, a default editable regression case, and the source app,
release, evidence-policy, and optional pricing fingerprints. The runtime marker
binds the exact caller-input transcript range and its canonical message digest;
missing, altered, or caller-authored attribution fails closed before promotion.
Approval continuations, resumes, later input, structured output, non-user roles,
and non-text input remain explicit unsupported cases rather than being silently
rewritten into a different replay contract.

Candidates can be rescored against the captured evidence, converted to the
existing portable corpus model, and exported as deterministic UTF-8 JSON.
Authenticated servers can opt into two stateless control-plane routes and the
packaged dashboard workflow: an operator can edit the suite, case, captured
input, and every portable assertion; preview the exact draft against freshly
reconstructed evidence; and download the same candidate as canonical corpus
JSON. Editing invalidates the preview, and a changed source snapshot or server
policy requires a fresh candidate. The workflow does not persist drafts,
publish corpora, execute evals, or invoke providers, tools, environments, or
hooks.

### Portable eval corpora run through one trusted local execution core

Downloaded corpus JSON can now run immediately through the Python SDK or
`cayu eval run --corpus PATH`. A corpus-mode `EvalPlan` binds one validated
`CorpusTarget`: the local `CayuApp`, message-free request base, bounded trusted
bootstrap, application release, evidence policy, optional PriceBook, and hard
execution ceilings. Corpus data supplies only bounded user text, allowlisted
assertions, and trial settings. Target, policy, applicable pricing, and limits
are checked before provider dispatch, and fresh trials reuse the existing eval
runner and assertion bridge rather than a parallel evaluator.
Public target-key and application-release identity must survive the target app's
workload-secret redaction boundary unchanged. Selected-suite cost assertions
share one compile-time pricing binding instead of repeatedly validating and
fingerprinting the trusted PriceBook.

Successful execution returns a versioned `CorpusExecutionResult` containing the
sanitized `PublishedEvalRun` and the fresh release plus bounded public
AppManifest. Deterministic bounded JSON and standalone HTML retain only the
assertion projection's app-redacted output preview (at most 16 KiB per trial and
2 MiB per run), its evidence/truncation state and digest, and stable Cayu-owned
trial reason codes. They expose no raw output, omitted preview suffix, trajectory,
session ID, provider payload, exception text, credential, or executable target
state. AppManifest changes during execution reject publication. Typed
compatibility checks require an equal evaluation contract while intentionally
allowing different target releases and manifests.

`compare_corpus_execution_results(...)` now returns the complete immutable
comparison graph: typed compatibility reasons, bounded baseline/current
summaries, per-case deltas, and canonical status/score regressions. Deterministic
JSON and standalone HTML render that same graph. Incomparable results never
manufacture regression rows. `cayu eval report` and `cayu eval compare`
auto-detect direct and corpus result documents, and corpus-mode CI distinguishes
evaluated failure (`1`) from an unavailable decision (`2`). Release CI executes
the complete hermetic dashboard-to-local journey from the built wheel, while
`examples/evals_release_acceptance_live.py` provides the credential-gated
OpenAI/Anthropic application proof.

The CLI also provides `cayu eval validate`, `cayu eval inspect`, and atomic
`cayu eval merge`. Equal definitions deduplicate; a same-ID content conflict
rejects unless replacement is explicit. The merged document is fully validated
before replacing its destination. Corpus and `CorpusExecutionResult` schemas
start at version 1. Their nested `PublishedEvalRun` advances to version 2 because
trial output evidence and expanded diagnostic codes are required; version 1
published runs are unsupported and are not guessed or migrated.

### Eval results preserve every trial and explicit evidence gaps

Repeated eval cases now retain an ordered `EvalTrialResult` for every concrete
session instead of overwriting case evidence with the last trial. Each trial
keeps its own output, assertion outcomes, snapshot-derived usage and cost,
duration, diagnostics, completeness, and optional trajectory; case and run
aggregates are validated projections of those retained results. Fresh evals
drain runtime hooks and then read the same bounded terminal snapshot described
above for completed and failed sessions. Direct Python evals that end
interrupted remain supported through a narrower runner-owned path: every root
event's emitted durable sequence and type must match inside the store's same
bounded snapshot; interrupted descendants additionally prove their direct
parent in that fresh run tree. This does not make historical interrupted
sessions eligible for promotion. Incomplete, unsupported, contradictory, or
oversized evidence is `unavailable`, while execution/evaluation failures are
`error`. Neither outcome has a numeric score, and aggregate scoring never drops
it or coerces it to zero. Evidence completeness is independent from assertion
input availability, so an exact retained trajectory remains complete when, for
example, a cost assertion lacks pricing.

Third-party session stores that do not opt into
`supports_terminal_session_evidence` will report fresh eval trials as
`unavailable` after this upgrade rather than using non-atomic session, event,
and transcript reads. Store implementations must provide the exact bounded
operation before those evals can pass. Interrupted evals additionally require
the narrower `supports_runner_owned_interrupted_evidence` operation; the runner
does not fall back to generic unbounded event or transcript queries.

Persisted `EvalRun` baselines advance from schema version 3 to version 7: version
4 introduced the lossless result graph and explicit assertion outcomes, while
version 5 records conclusive workspace and artifact capture provenance in every
retained trajectory, and version 6 binds portable assertion results to the exact
definition revision evaluated. Version 7 can carry the portable corpus execution
contract a trusted executor fixes before provider dispatch, so a completed run
cannot be published under different case input, evidence, pricing, or suite settings.
Contracted saved runs now enforce the exact requested trial count, and complete
lossless and published trials require their exact aggregate usage so conclusive
usage observations cannot be detached from their source summary. Portable
evidence and published results preserve aggregate token totals above the
IEEE-754 safe-integer assertion ceiling as canonical decimal strings while
marking those token assertions unavailable. Rootless trajectories cannot acquire
conclusive model-step or usage evidence from detached fields, and publication
rejects cost metadata that contradicts its retained exact cost summary. Raw
published-result admission also fails closed on malformed branches before any
later oversized graph can be constructed.
Standalone trajectory documents advance from version 1 to version 2 for the same provenance
contract. Older prerelease documents must be regenerated; Cayu does not migrate
or guess at their meaning.

## v0.1.0

### Remote environment allocation fails closed without exact recovery

Custom remote `EnvironmentFactory` implementations can now declare a stable
provider and adapter-generation scope and use Cayu's durable allocation context
to persist intent before provider dispatch, reconstruct lost acknowledgements,
and atomically publish exact reconnect identity. A durable `REAPING` fence now
makes cleanup mutually exclusive with publication, so a losing concurrent
worker preserves an allocation another worker already published and cleanup
crashes resume idempotently. Pending allocation state is portable, bounded,
secret-free, fork-isolated, and conformance-tested across the in-memory,
SQLite, and PostgreSQL session stores.

The bundled Microsandbox, E2B, and Lambda MicroVM virtual-egress adapters do
not yet expose all primitives required for exact create-or-lookup recovery and
race-safe cleanup. New `CREATE` operations through those adapters now fail
before adapter setup or provider mutation instead of retaining a crash window.
Existing same-resource reconnect remains available where supported, and Docker
creation is unchanged because its allocation is process-local.
Custom `SandboxEgressAdapter` implementations must now explicitly classify
`process_external_allocation`; an undeclared classification fails new creation
before adapter preparation rather than assuming process-local behavior.

### Root checkpoints now have an explicit compatibility boundary

Runtime-owned checkpoint objects now carry `checkpoint_schema_version=1`.
Versionless prerelease checkpoints remain readable and are stamped on their
next normal write or JSONL export. Unsupported future or malformed roots fail
before governed work with the bounded public
`CheckpointCompatibilityError`; checkpoint contents are not rendered in the
error. In-memory, SQLite, and Postgres restart tests cover pause/resume and
future-version rejection. Future root-schema rollouts must deploy compatible
readers everywhere before enabling newer writers.

Custom session stores must forward the optional `checkpoint_root_guard` on
bounded pending-action and interruption-marker reads and invoke it before
interpreting nested checkpoint state.

### Configured projects can start server processes

`cayu serve` now discovers the nearest configured project, constructs its
process-scoped application once, wraps it with the supported `create_server`
contract, and starts uvicorn with explicit host and port values. Open access
requires `--dev`; protected deployments resolve a configured auth target.
Incomplete-session startup recovery remains off unless bounded statuses and an
inactivity threshold are both configured. Autoreload and multi-process server
workers remain out of scope.

### Configured projects can start worker processes

Projects can declare multiple `[tool.cayu.workers]` targets and run one
with `cayu worker <name>`. Entrypoints receive the fresh app and a cooperative
stop event, while the CLI owns SIGINT/SIGTERM handling and a bounded shutdown
grace period. The entrypoint still chooses `TaskStoreDispatcher.run_worker`,
`run_task_worker`, or another supported loop; the CLI does not infer task or
recovery policy.

### Oversized terminal tool results can be externalized before model context

`CayuApp(tool_result_projection_policy=...)` now provides an opt-in,
default-off projection boundary after tool-result redaction and hooks but before
terminal event and transcript publication. The built-in
`ArtifactExternalizingToolResultPolicy` keeps results at or below configured
byte/token-estimate thresholds unchanged. Above a threshold it stores the
redacted UTF-8 text through the active environment's `ArtifactStore` and gives
the model a bounded preview plus a typed reference whose generated
`ReadFileTool` instruction includes a policy-safe byte limit. Application
manifests fingerprint the built-in
policy's configured thresholds, preview bound, and token-estimation method.

Direct and MCP tools share the same boundary. Structured data, existing
artifact/file references, error disposition, and effect evidence are
preserved. Artifact identities are deterministic for a
session/tool-call/content combination, and local/S3 stores reuse exact
caller-supplied identities. Recovery republishes the original projected
terminal result without rerunning the tool. Store failure emits a bounded
explicit result rather than falling back to the oversized content. Events,
logs, and OpenTelemetry spans report only content-free sizes, identities,
hashes, estimation method, and outcome. Projection persistence has a bounded
deadline so a non-settling store cannot hold interruption open indefinitely;
completed projection evidence is published before concurrent cancellation is
redelivered. `LocalArtifactStore` stages complete deterministic artifacts before
atomic publication and repairs only matching legacy partial writes. The S3
store settles an in-flight threaded content upload and metadata commit before
redelivering cancellation, so timeout cannot leave an undiscoverable
content-only object; if metadata fails, it first removes content created by the
cancelled invocation.

The public application manifest and generator plan advance from schema version
6 to version 7. The runtime manifest now identifies the configured projection
policy, so enabling it changes the application fingerprint. This feature does
not change the storage schema or server contract.

### Interaction durability advances the server and storage contracts

First-interaction admission, queued delivery, and lifecycle closure now retain
stable interaction identity across acknowledgement loss and recovery. Session,
event, transcript, and checkpoint transitions that decide an interaction
outcome use store-atomic, idempotent publication. Setup failures retain a
durable incomplete-authority marker: source input remains inspectable, but the
session cannot be resumed, forked, or compacted without an authoritative system
prefix. Interaction-transition receipts content-bind their historical result
snapshots so acknowledgement-loss replay cannot be changed by later session state.

Storage revision 26 adds interaction attribution and a database-maintained,
gap-free per-session transcript ordinal. This prerelease contract is a clean
break: migration rejects a populated pre-26 Cayu session database instead of
rewriting its events or transcript. Recreate the Cayu database before starting
the new workers. Empty schemas migrate normally.

The server contract advances from version 4 to version 5. Mutation SSE
envelopes, API event records, and transcript records now require
`interaction_id`, and interaction-scoped endpoints are part of the published
OpenAPI surface. Regenerate clients and deploy independently hosted dashboards
with the matching server version.

### Runtime events now expose schema-aware public identities

The server contract advances from version 5 to version 6. REST event records and
SSE frames now expose stable `cayu_event_<sequence>` aliases instead of raw
durable event IDs; `Last-Event-ID` uses
`session_id:cayu_event_<sequence>`. The server accepts previously issued raw
markers and raw exact-event filters as read-only transition compatibility, but
never returns those private IDs. All new runtime event IDs reserve the `cayu_event_`
namespace, and ambiguous imported raw/public aliases fail with `409` rather
than selecting the wrong durable record. Regenerate clients and deploy the
matching dashboard with the server.

Actionable approval, user-input, and tool linkage uses field-scoped aliases
such as `cayu_event_<sequence>:input_id`. Resolution routes bind those aliases
back to private authority only within the exact request session; previously
issued raw linkage remains transitionally accepted but is no longer returned.

Secret-colliding session and interaction identities use versioned HMAC aliases
backed by a durable store index. Persistent deployments must provision the same
explicit alias keyring on every worker; key rotation retains old keys until their
issued aliases can be retired. Persistent stores durably select the active key,
backfill before cutover, and fence stale workers; retired active key IDs cannot be
reactivated. The reserved `cayu_authority_` namespace cannot be used for newly
caller-selected session IDs, including fork destinations.

Built-in event payload keys and fixed controls are now trusted only under their
exact owning `EventType`. New secret-bearing linkage authority fails before
persistence, while legacy and custom events remain observable through a
fail-closed public projection. Durable accounting, claims, watcher cursors,
retry, replay lineage, and genuine duplicate suppression continue to use the
original private event identity.

Mutation correlation IDs that contain configured workload secrets now fail
before dispatch. Custom event sinks receive only the canonical public event;
private deduplication and trace correlation remain restricted to exact built-in
sink adapters.

### Tool-approval resolution identities are mandatory

The same version-5 protected control-plane contract requires approval and
manual-recovery requests to carry the exact durable
`tool_round_id` and gating `tool_call_id` (and approval requests retain their
`approval_id`). These fields fence stale operators and retries from resolving a
newly paused round that happens to reuse a session or call identifier.
The atomic approval claim also stores a canonical digest of the requested
decision, reason, metadata, and resolver actor. A retry must match that digest
before environment setup or tool execution. The digest stays in private
coordination state rather than approval events, whose bounded audit metadata is
never replay authority. The final approval-close receipt retains the same
identity even when a run limit closes the round. Durable
resolution activity written before request digests existed is not reconstructed
from bounded or redacted audit events; those partial legacy resolutions remain
interrupted for explicit reconciliation.

Resume input retained behind an unresolved recovered tool round remains private
until the round's single grouped tool-result message is durably published.
Receipt replay and restart recovery then materialize that input idempotently
after the result, so publication validation, transcript ordering, and retry
identity remain consistent across a process stop.

Manual tool recovery remains a separate authority boundary. It may record an
externally verified terminal outcome, but it can close the approval
automatically only when every call in the round is already terminal and a
modern approval intent supplies the original digest. If a sibling remains,
recovery leaves the approval interrupted and the exact original approval
request must be retried before that sibling can execute.

Regenerate clients and upgrade independently deployed Cayu servers and
dashboards together. The dashboard intentionally rejects version 4 instead of
submitting an approval without the complete durable identity.

### Session topology reads are bounded and indexed

The protected server now exposes a session-focused topology read for control
planes. It returns a bounded ancestor path and batched, independently pageable
direct-child branches without loading transcripts, event histories, arbitrary
metadata, or output payloads. In-memory, SQLite, and PostgreSQL stores share the
same stable ordering, cursor, cycle, and node-limit contract; custom stores opt
in explicitly through `supports_session_topology`.

Schema revision 24 adds the composite parent/creation/id traversal index. The
revision is additive and keeps revision 23's compatibility floor, but current
session stores require `cayu storage migrate` before topology is advertised.
Built-in topology reads use bounded per-parent index seeks instead of ranking or
scanning complete child sets. Requests have independent identifier, cursor, and
256 KiB body ceilings; validation errors never echo rejected values, all
expected responses are private/no-store, every loaded graph cycle is rejected,
and structural identity fails closed if redaction would make it ambiguous.

The existing all-in-one causal-budget summary also fails clearly when its fixed
session, event-count, 4 MiB pre-hydration event-input, or response-size safety
ceilings are exceeded. Custom stores must implement the optional byte-bounded
event query primitive for that legacy summary; the server does not substitute
an unsafe full-payload read.

### Task topology linkage is bounded and optional

The protected session-topology read can now project tasks attached to explicitly
selected visible sessions and independently expand direct child-task branches.
Typed edges distinguish session ancestry, task ancestry, and durable
task-to-session links. Task data is deliberately limited to bounded identity,
display, lifecycle, assignment, and timestamp fields; inputs, results, errors,
metadata, status payloads, workers, and leases never cross this boundary.

Task linkage is an optional `TaskStore` capability. The response distinguishes
`not_configured`, `unsupported`, and `available`, so a custom or absent task
store does not disable the session graph. Session and task reads are separate
store snapshots and the response reports `cross_store_atomic=false` rather than
implying an atomic relationship that the storage contract does not provide.

Schema revision 27 adds `(session_id, created_at, id)` and
`(parent_task_id, created_at, id)` task indexes. It is additive and preserves
revision 26's rolling-compatibility floor, but current built-in task stores
require `cayu storage migrate` before topology reads are available. Each request
can select at most 50 visible session-to-task branches and 50 task-parent
branches; every branch has its own stable cursor, while one shared 500-task-node
and 4 MiB response ceiling prevents high-fan-out workflows from becoming an
unbounded control-plane read. The shared cap is allocated before stores hydrate
candidate rows, parent chains are validated under explicit depth/node bounds so
pagination cannot hide cycles, and PostgreSQL uses locale-independent task-ID
tie-breaking equivalent to SQLite and the in-memory store.

### Usage rollups can attribute bounded work to sessions

`POST /api/usage/rollup` now accepts an optional `session_group_limit`. This
adds at most 100 deterministically ordered per-session usage groups, current
lifecycle state, and an exact aggregate remainder for matching sessions omitted
from detail. With a price book, the response also includes per-session cost
summaries and an exact cost remainder. Shared workflow totals remain
authoritative, and either pricing projection fails conservatively to an
unevaluated state instead of publishing a partial cost as exact.
The complete serialized rollup has an authoritative 4 MiB ceiling, so repeated
session or pricing identities cannot amplify a bounded request into an
unbounded response; oversized results fail clearly with `413`. Usage request
bodies are separately limited to 3 MiB and invalid price books are never
reflected in validation responses. The sanitized response retains the existing
`HTTPValidationError` shape. Per-session identities are limited to 1,024 UTF-8
bytes and are rejected before SQL stores return them across the database
driver. Secret-bearing session authority fails closed instead of being redacted
into an ambiguous drill-down identity. Usage-request currency identities are
limited to 64 UTF-8 bytes before store work, preventing them from being
multiplied into an oversized in-memory per-session cost projection. Custom
session-store projections are bounded and canonically reconstructed before the
server publishes or prices them, so trusted Pydantic copies cannot bypass
nested field validation or projection invariants. The reconstructed result is
checked against the requested window, opt-in fields, group/input limits, and
exact shared/per-session pricing consistency. Exact session-pricing projections
also carry an internal commitment to each retained session's complete
price-relevant input identity. Post-construction mutation therefore cannot swap
cost between equal-usage sessions whose model, billing identity, or effective
pricing date differs.

The extension is opt-in. Existing usage-rollup requests keep the previous store
work and response semantics; SQLite and PostgreSQL execute the session and
session-aware pricing projections only when callers request them, inside the
same store-local read snapshot as the shared rollup.

### The dashboard can inspect bounded execution workflows

Session detail now links to an accessible, shareable Workflow view when the
configured session store advertises topology reads. The view combines the
bounded ancestor path, independently pageable child-session and task branches,
typed ownership links, lifecycle status, and one causal-budget usage/cost
rollup. It does not load event or transcript histories and does not fan out one
detail request per node. Native disclosure buttons, ordinary links, and a
nested list keep the complete interaction keyboard-readable without a canvas or
graph dependency.

Expansion and loaded-scope filters round-trip through bounded URL state, while
opaque continuation cursors remain transient. Manual refresh is always
available; automatic topology and usage refreshes are independently
single-flight, pause in hidden documents, and stop once every loaded node is
terminal. Missing task topology, dashboard pricing, or the complete Workflow
capability is reported explicitly instead of becoming an empty graph or a zero
cost. The packaged Chromium contract covers navigation, keyboard expansion,
all branch continuations, URL restoration, superseded-request cancellation,
visibility and terminal refresh behavior, capability denial, and absence of
history/per-node request fan-out.

### Usage and dashboard pricing advertise separate capabilities

The control-plane contract now reports usage aggregation independently from the
dashboard's configured pricing catalog. Deployments without a default price book
can still expose activity and token totals, while cost estimation remains
explicitly unavailable instead of hiding the complete Usage surface.

This advances the server contract from version 3 to version 4 because
`surfaces.usage` is a new required capability. Generated clients must be
regenerated from the current OpenAPI document. Independently deployed dashboards
and servers must be upgraded together; the dashboard rejects a version 3
response before resolving navigation or starting route-specific API requests.

### Coding workspace mutations are conditional and reviewable

Complete workspace reads now expose opaque file revisions, pageable byte
offsets, continuation metadata, and diagnostic SHA-256 digests. Every built-in
workspace implements atomic create-if-missing, conditional replacement, and
conditional deletion through the same cooperative resource/path lock.

The first-party coding surface adds exact multi-edit, conditional delete,
explicit create-versus-overwrite, and bounded Git status/summary/diff
inspection. Applications can require model-visible tests and repository-change
review without granting an unrestricted shell or relying on a racy
read/check/write sequence.

### Chat Completions usage dialects are explicit and subclass-safe

`ChatCompletionsProvider` now accepts an explicit `usage_dialect`, preserves
subclass class-attribute declarations, and continues to recognize Google's AI
Studio endpoint automatically. Explicit configuration wins over subclass and
endpoint-derived values, so Vertex AI and gateways can declare their accounting
semantics without unsafe hostname inference.

`UsageDialect.GEMINI` preserves hidden thinking included in provider totals and
bills it once as output. Ordinary OpenAI-compatible endpoints remain on
`UsageDialect.OPENAI`, where unexplained token-total mismatches fail closed.

### SyncBinding retains live target ownership until exact-owner cleanup

`SyncBinding` reservations no longer expire solely because a bind is old. Each
bind now owns every resolved target—fixed or factory-created—through an opaque
process-local generation keyed by the workspace's stable resource identity
until that exact generation finalizes successfully or is explicitly abandoned.
The registry is shared across `SyncBinding` instances in the process, so two
bindings that resolve to the same filesystem cannot both clear or copy it.
For direct binding callers, failed or cancelled finalization remains retryable,
and stale cleanup cannot release a newer owner. Cancellation received after a
workspace mutation is dispatched is propagated only after that mutation becomes
quiescent, preventing an old worker from changing files owned by a retry.

The prerelease `state_ttl_s` constructor option has been removed because elapsed
time cannot prove that a process-local binding stopped using its workspace.
Direct `SyncBinding` callers whose lifecycle will not invoke `finalize()` must
call `abandon()` with the matching `BoundWorkspace`; runtime-managed sessions
perform binding finalization through the environment lifecycle. If terminal
runtime finalization fails, Cayu first persists the failure evidence and then
abandons the exact process-local generation because no public retry handle
survives the terminal run. If that evidence cannot be confirmed durable, the
lifecycle retains the generation and its stable pending failure event; a later
ordinary environment setup drives a bounded cleanup settlement and must settle
that event before the target can be reused. A managed-egress wrapper explicitly
refuses abandonment until its adapter positively proves workspace mutations are
quiescent. Detachment alone is not proof: the wrapper escalates to a terminal
stop, suspension, or removal boundary when necessary before releasing
ownership. Managed-egress finalization fences new command dispatch, drains
already-admitted commands—including provider cleanup explicitly reported as
deferred—and then syncs while the runner-backed workspace remains readable.
Uncertain settlement remains fenced until explicit operator verification, and a
managed runner rejects overlapping stateful bindings before target mutation.
Synchronization commands remain settlement-accounted, while a target already
terminated by command cleanup is retired only after provider quiescence and
continues reporting its sync failure. An ordinary partial copy or deletion
failure retains that exact readable generation for retry instead of closing it
and falsely reporting a later success.
Independently detached guest processes remain outside managed dispatch
accounting. Interrupted Microsandbox
allocations stop without deleting their reconnect identity and restart that
same incarnation on continuation. Retained cleanup uses one owned task per
exact owner, caps concurrent settlements at 16, and bounds cleanup polling
during unrelated environment admission. Total active, in-flight, and retained
environment owners are capped per process by
`CayuApp(max_environment_lifecycle_owners=...)` (default 256); the explicit
cleanup drain and server shutdown path retain rather than cancel work that
outlives their bounded wait.

The public application manifest advances from schema version 5 to version 6 and
includes `runtime.max_environment_lifecycle_owners`, so deployment fingerprints
reflect this admission policy. Generator plans use the same version marker and
therefore also advance to version 6.

### Terminal recovery restores missing event evidence

Incomplete-session recovery now accepts every session status and repairs a
`completed`, `failed`, or `interrupted` session whose status commit survived
without its matching terminal event. Repair fences stale publishers, reuses a
stable event identity, reconciles lost append acknowledgements, preserves
pending interruption identity, and clears that marker only after matching
evidence is durable. Existing matching evidence is reused, while duplicate or
operation-bound status-conflicting terminal events fail closed.
Normal terminal publication also reconciles its preassigned event identity
before treating an ambiguous acknowledgement or side-effect delivery failure as
a run failure, so durable completion evidence cannot produce a second,
contradictory failure event.

The bounded inspection reads at most two lifecycle/terminal records and scopes
them to the latest start or resume. A terminal fork's `session.forked` event is
treated as a complete branch baseline rather than a run that needs a fabricated
terminal event. Resumed and continuation runs also claim a durable operation
identity atomically with their running status; their terminal events carry
`session_run_operation_id`, allowing repair to distinguish an old run's
terminal event even if the new lifecycle event never committed. The temporary
checkpoint marker is removed only after terminal evidence is durable, and
session deletion is rejected while that publication remains incomplete. A
later resume or continuation checks the bounded evidence even when an initial
run has no operation marker, repairs any missing prior boundary, and only then
atomically claims a new run. Recovery reconstructs missing approval, user-input,
and interrupted tool-round terminal payloads from their durable checkpoints
before reporting or repairing the pending action. When recovery fences an
abandoned resumed or continuation run, it atomically transfers that operation
marker to the recovery epoch so terminal publication retains the same logical
identity without accepting writes from the crashed owner.
Operator-supplied ordinary tool-round recovery uses the same operation
boundary: it creates an identity for a terminal continuation or transfers the
identity of a stale running continuation. Recovery rejects a marker that claims
an epoch newer than the durable session instead of normalizing impossible
state.

Healthy terminal rows do not consume the batch recovery result limit. Candidate
discovery is explicitly paginated: each call inspects no more than
`inspection_limit` sessions through no more than ten keyset store pages of at
most 1,000 rows each and returns
`IncompleteSessionsRecoveryPage.next_cursor` when more candidates remain.
Reusing that opaque cursor with the same recovery semantics reaches older
incomplete evidence without retaining or loading the complete history. The
cursor is bound to statuses, inactivity boundary, reason, and metadata; result
and inspection page sizes may change between calls. Repair does not run
providers, tools, or terminal hooks, and a recovered failure explicitly reports
when its original error details were not durably available.

Durable session identifiers are now limited to 2,048 UTF-8 bytes, ordinary
session-list cursors to 4,096 bytes, and batch-recovery cursors to 8,192 bytes.
The versioned built-in list cursor encodes its identifier component, and the
recovery cursor separately encodes the complete custom-store cursor, so every
value accepted at one layer is guaranteed to fit the next layer even when it
contains JSON metacharacters. Custom `SessionStore` implementations must keep
their opaque `SessionListResult.next_cursor` values within the 4,096-byte
contract. Session-list cursors issued before this release candidate are
ephemeral and must be restarted rather than reused after upgrade.

### Aggregate usage remains exact across every public summary

Session, causal-budget, multi-session, and usage-breakdown summaries now use the
same lossless aggregate counter model as usage rollups. Aggregate counters are
nonnegative decimal strings on the JSON wire, so cumulative values can exceed
signed 64-bit and JavaScript safe-integer ranges without becoming invalid or
losing precision.

This advances the server contract from version 2 to version 3. Generated clients
and independently deployed dashboards built for contract version 1 or 2 must be
regenerated from the current OpenAPI document and deployed with the matching
server. The dashboard continues to fail closed when its exact contract version
does not match the server.

The read-only session CLI schema advances from version 1 to version 2 for the
same reason. Aggregate counters in `session show` and `session usage` JSON/JSONL
output are now canonical decimal strings; per-model-call counters remain
signed-64-bit JSON integers. Every `session usage --jsonl` record declares
`schema_version="2"`, including model-call, unmatched-ledger, and aggregate
records.

Persisted `EvalRun` baselines advance from schema version 2 to version 3.
Version 3 stores identity-free aggregate usage, represents counters above signed
int64 as canonical decimal strings, and enforces Cayu's durable-JSON contract on
both export and import. Versions 1 and 2 were prerelease formats and must be
regenerated rather than being interpreted under the new shape.

### OpenAI subscription token rotation is power-loss durable

Successful local subscription login, refresh, and logout now synchronize both
the private replacement file and its containing directory before returning.
Credential writes are serialized across processes, reject unsafe filesystem
objects, create missing auth-path components privately, re-establish directory
entry durability after interrupted setup, preserve complete post-replacement
state when a later durability check fails, and fail explicitly on platforms
that cannot provide the required local durability primitives. Refresh rotation
also retains native worst-case capacity allocation until the complete new
credential record has been written.

### MCP manifest drift keeps one durable accepted baseline

MCP manifest authorization now keys history by a stable connection identity
instead of by the changing tool-name set. Every later fingerprint is evaluated
against the last accepted baseline, including after application reconstruction
or session retention, and a blocked candidate cannot become model-visible or
replace that baseline. Baseline comparison, decision-event publication, and
accepted replacement are atomic across built-in stores, so concurrent
reconnects cannot silently install competing versions.

Authorization now binds that source manifest to the exact registered adapter
exposure sent to the model. Subsets, aliases, and provider-facing contract
changes participate in drift evaluation, while adapter execution remains bound
to the original advertised MCP tool and session. Durable baselines retain
separate bounded evidence for the advertised and exposed sets.

`McpServerSpec.connection_id` provides the required stable
application/tenant/endpoint namespace whenever MCP tools are exposed to a run.
It remains optional for direct discovery/client use, but runtime admission fails
closed when it is absent because a display name cannot safely identify a
connection across applications or tenants. Manifest baselines and events persist
only validated hashed identities, fingerprints, fixed-size opaque tool IDs,
bounded change summaries, and policy outcomes. MCP-enabled custom stores without
the new atomic history capability fail closed. After upgrading from revision 21,
review each MCP connection and set an explicit `connection_id` to authorize its
new first-seen namespace.

SQLite and PostgreSQL deployments must run `cayu storage migrate` before
deploying this change. Schema revision 22 is breaking because older workers do
not maintain the accepted-baseline table and therefore cannot safely share a
database with revision-22 workers.

### Read-only session inspection

`cayu session` now provides bounded, backend-neutral `list`, `show`, `usage`,
`tools`, `events`, and `transcript` views through public `SessionStore`
contracts. Project-aware target resolution uses explicit flags first, followed
by `CAYU_DATABASE_URL`, typed `[tool.cayu.session_store]` configuration, and the
single conventional local target `data/cayu.db`. Inspection validates existing
SQLite/PostgreSQL schema and never creates or migrates it.

### One local SQLite convention

New scaffolds and examples place Cayu's SQLite-backed runtime state in
`data/cayu.db`. The product-level name reflects that the database can hold
sessions, tasks, knowledge, budgets, and other Cayu runtime state. This is a
prerelease convention change: Cayu does not discover
or migrate alternate filenames. Applications that intentionally use another
path must configure or pass that path explicitly.

### Server configuration is explicit and source-agnostic

`create_server(...)` now accepts one immutable `ServerConfig` covering access,
API and dashboard exposure, generated docs, CORS, and lifecycle policy.
`deployment_name` is descriptive metadata only: changing it never relaxes or
tightens server policy. Applications must select `AuthenticatedAccess` or
deliberate `OpenAccess`, and can resolve credentials through any external
provider before constructing the config.

The optional `cayu[server-settings]` extra adds typed environment and `.env`
loading with explicit constructor values taking precedence over process
environment and dotenv values. `create_server(...)` requires the resolved
configuration, and `mount_cayu(...)` requires an explicit access policy; there
is no parallel flag-based policy path. See [server
configuration](server-configuration.md) for profiles, external authentication,
and settings variables.

### Virtual egress supports GitHub-style CLI tokens

`VirtualCredentialSpec(credential_kind="opaque_token")` now brokers opaque
credentials carried as `Authorization: token …`. This enables unmodified
GitHub CLI REST calls inside an enforced Linux runner while keeping the real
token in the trusted vault/broker path. The new
[GitHub CLI recipe](recipes/github-cli-virtual-egress.md) includes a runnable
no-key proof, a strict REST-read profile, and the separate authorization
requirements for GraphQL and mutations.

Authorization parsing now preserves the presented scheme. A mismatched,
unsupported, or omitted scheme is denied before vault resolution; a value in
Cayu's virtual namespace therefore cannot fall through to credentialless
egress merely because it used an unrecognized scheme.

Virtual-egress leaf certificates now use a validity window of at most 398 days
for compatibility with platform trust paths that reject longer-lived leaves,
including the macOS certificate verification exercised by Go-based CLI
clients. Session CA lifetime remains unchanged.

### Recovery takeover fences checkpoint ownership atomically

`SessionStore` now requires
`fence_run_and_transform_checkpoint(...)` for checkpoint-authorized ownership
takeover. The operation must persist its checkpoint transform and increment the
session run epoch in one transaction, and must roll back both changes if the
transform returns `None` or raises. Built-in in-memory, SQLite, and PostgreSQL
stores implement the contract.

Cayu uses this boundary when replacing an expired incomplete-session recovery
claim. A stale recovery owner can no longer refresh session activity between
claim replacement and epoch fencing, reopen an unfenced retry window, and race
a session fork or explicit compaction. If the database commits a replacement
claim but its acknowledgement is lost, Cayu reconciles the preassigned claim,
releases it, and preserves the original error instead of leaving a new live
lease that blocks an immediate retry.

Initial incomplete-session recovery now uses the same atomic boundary: status
and inactivity checks, claim persistence, and run-epoch advancement occur in
one transaction. The claimant renews the exact claim after the storage result
is observed, so a delayed caller whose lease was already replaced cannot fence
or clean up the replacement worker. Ambiguous initial acknowledgements are
reconciled by claim identity and expected run epoch before cleanup.

Manual ordinary-tool recovery now installs and heartbeats the same durable
claim while atomically transitioning to `RUNNING`. Multiple API workers can no
longer fence one another while reconciling the same call. A takeover that finds
the prior owner's terminal result closes an orphaned live session to resumable
`INTERRUPTED` state instead of restoring an ownerless `RUNNING` status. Lost
claim heartbeats actively stop an in-flight continuation, finalize live session
state, and abort environment setup before the run fence and claim are released.
The recovery supervisor remains an interruptible process-local owner while
event delivery is paused. A bounded durable-status watcher uses the last
pre-claim terminal-interruption event as its baseline and stops only for an
`INTERRUPTING` state or a newer explicit operator terminal event. It therefore
observes an interruption requested through another API worker without mistaking
the recovery's own resumable `runtime_interrupted` transition for an external
stop. Completion does not depend on the stream consumer asking for another
event, and both paths preserve the durable operator-interruption reason instead
of replacing it with a generic stream-abandonment outcome.
An interruption that becomes durable before the recovery claim is acquired now
wins that atomic race; recovery finalizes the existing stop request instead of
reopening the session as `RUNNING`, including when another worker has already
finished the transition to `INTERRUPTED`. A pending operator-interruption marker
also remains authoritative when recovery first loads the session: if the
operator path crashed before writing its terminal event, recovery completes
that event and leaves the tool outcome unapplied for an explicit later retry.
Manual recovery is rejected atomically while a descendant interruption cascade
is incomplete, matching the existing resume and fork guard. The interruption
takeover carries a preassigned durable claim identity and expected run epoch,
so a lost database acknowledgement can be reconciled before cleanup rather
than stranding the terminal event or adopting a replacement worker's claim.
Cancellation during an ambiguous claim acknowledgement remains authoritative
while the preassigned claim identity is reconciled and cleaned up.
Explicit recovery-stream closure also reports a finalization or fence-release
failure to its caller instead of silently consuming that cleanup failure.

### Runtime publications have durable atomic receipts

Session stores now expose `publish_runtime_publication(...)` for crash-sensitive
model-step and tool-round commits. One call atomically publishes the detached
transcript batch, replacement checkpoint, new events and their side-effect
handoffs, session timestamps, and an insert-only, store-owned receipt. The
receipt binds the logical publication identity, interaction identity, intent,
source fences, transcript cursors, and ordered referenced events. References are typed ID-and-canonical-
content-digest pairs derived from an exact `Event`; missing or changed referenced
content fails before mutation and on every receipt load or replay.

An exact replay loads and verifies the receipt before lifecycle, run-epoch, or
transcript-cursor fences and performs no writes. Reusing a publication id with a
different request, or finding a malformed receipt, fails closed with
`SessionRuntimePublicationConflict`. Existing `publish_session_operation(...)`
callers and custom-store overrides keep their current API; the new protected
runtime-publication hook is non-abstract and raises `NotImplementedError` until a
custom store implements the atomic boundary.

Custom stores must also implement the model-completion prepare, complete,
promote, active-load, and exact-abandon hooks with equivalent atomic semantics.
These hooks remain non-abstract so an out-of-tree store can still be imported
and migrated, but `CayuApp` has no lossy compatibility fallback: the first
model/tool publication raises `NotImplementedError` until the store is updated
and passes the shared publication conformance suite.

Model completions also have a pre-dispatch staging boundary. A stable logical
step id now groups per-dispatch stage ids and monotonic dispatch ordinals. Stores
atomically publish a discoverable active-stage marker with preparation, retain
immutable terminal provider material, and claim one per-logical-step winner in
the same transaction as the final runtime publication. Zero-message attempts,
live retries, recovery under a newer run epoch, concurrent promotion, and lost
acknowledgements therefore converge without a second provider request or a
second authoritative completion. `dispatch_authorized` is true only for the
transaction that inserted a new preparation, so exact, superseded, stale-epoch,
and already-published preparation calls cannot authorize another provider call.
Superseded terminal evidence remains durable but cannot publish or refresh
current-run liveness; historical receipt replay preserves unrelated later work.
When the runtime can prove provider dispatch never began, it can atomically
abandon that exact active preparation. The content-bound abandonment tombstone
is acknowledgement-loss replayable and cannot remove a re-prepared generation;
terminal evidence, a logical-step winner, or a publication receipt makes
abandonment fail closed. Once provider dispatch may have begun, the stage remains
in flight for conservative recovery instead of being discarded.

Every authoritative assistant message, including an ordinary text response, is
projected through workload-secret redaction before the atomic model publication.
For tool-strategy structured output, schema validation still uses the original
in-memory arguments. The same publication checkpoints a typed, redacted
validation snapshot, and live closure, store verification, and recovery bind to
that snapshot instead of recomputing validity from the altered durable value.

Tool lifecycle lookup is now scoped by stable round identity as well as provider
call id, bounded before materialization, and backed by the existing
pending-action index. Reused call ids from older well-formed rounds are ignored;
roundless or malformed evidence still fails closed. SQLite maintenance, session
fork, and session deletion also preserve active stage and pending-round
evidence. Because version-1 receipts bind positional transcript and event
material, SQLite pruning and transcript compaction conservatively retain every
session that already contains a receipt.

### Session metadata updates preserve runtime-owned state

`SessionStore.update_metadata(...)` and
`PATCH /api/sessions/{session_id}/metadata` now replace only user-authored
metadata. Top-level `cayu:` entries and `subagent` are runtime-owned: built-in
stores preserve them atomically and reject callers that include them in a
replacement. An empty object clears the user-authored portion without erasing
tool-policy or subagent-coordination state.

This is an intentional prerelease contract correction. Clients that previously
round-tripped the complete `ApiSession.metadata` object must omit runtime-owned
entries from the PATCH body. Custom `SessionStore` implementations must preserve
the same boundary; `copy_session_user_metadata` and
`replace_session_user_metadata` provide the shared validation and transactional
merge primitives.

### Experimental OpenAI subscription sign-in

Developers can now run local Cayu agents using their own ChatGPT subscription
through `OpenAISubscriptionProvider`. `cayu auth openai login` provides a PKCE
localhost flow, `--headless` provides device authorization, and
`status`/`logout` manage Cayu's private `~/.cayu/auth.json` credential store.
Access tokens refresh before expiry and requests use Cayu's existing Responses
stream/tool normalization.

This is an experimental Codex-backend integration rather than a documented
OpenAI Platform API. Requests identify themselves as Cayu and never adopt a
first-party Codex originator. The adapter stops at upstream rejection, exposes
no embeddings or remote token-counting capability, and treats flat-plan usage
as unpriced. See [OpenAI subscription authentication](openai-subscription.md)
before enabling it.

### Custom SessionStore implementations must support event side-effect handoffs

The `SessionStore` interface now requires durable persisted-event side-effect
claim, finish, exact lookup, and inspection methods. Implementations must
support retry deadlines through `retry_delay_seconds`, forward inspection
pagination through `after_sequence`, and raise
`PersistedEventSideEffectClaimLost` when a stale worker tries to finish a
replaced claim. Built-in in-memory, SQLite, and PostgreSQL stores implement the
new contract; custom stores must be updated before constructing `CayuApp` with
this release.

Server adapters bound their initial side-effect recovery wait to 30 seconds by
default through `event_side_effect_startup_timeout_seconds`; unfinished durable
handoffs continue through lifecycle recovery. A transient final delivery-ack
write no longer fails already-completed runtime work, and the built-in
OpenTelemetry sink suppresses recent in-process event replays.

### Microsandbox guest networking now defaults to deny-all

`MicrosandboxRunner.create(...)` now supplies `microsandbox.Network.none()`
when `network` is omitted. This is an intentional prerelease security change:
code running in a newly created Microsandbox no longer receives ambient guest
network access by default.

Applications that intentionally relied on implicit unrestricted networking
must opt in visibly:

```python
from cayu import MicrosandboxRunner
from microsandbox import Network

runner = await MicrosandboxRunner.create(
    "trusted-network-client",
    network=Network.allow_all(),
)
```

Do not use unrestricted networking for untrusted model-authored code without a
separate enforced egress boundary. Existing callers that pass `Network.none()`,
a Cayu virtual-egress policy, or another explicit provider policy retain their
chosen behavior. `MicrosandboxRunner.from_existing(...)` cannot retrofit a
policy; the creator of the existing sandbox owns its creation-time network
contract.

### New Run selects a registered agent explicitly

The control-plane New Run page now loads the registered agent inventory before
enabling submission. A single registered agent is selected automatically;
applications with multiple agents require an operator choice, and every
dashboard run sends that exact agent identity to `/api/run`. Empty inventories
and initial inventory failures keep execution disabled with a useful
explanation. The page also states that this direct runtime operation does not
invoke application-specific entrypoints or orchestration.
