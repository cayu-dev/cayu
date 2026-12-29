// Type declarations for the Cayu browser client served at `{path}/client.js`.
// See `cayu guide app-ui` for the request rules this module implements.

/** Version of this module's public API, advertised as `client.version` by `/api/contract`. */
export declare const CLIENT_VERSION: "1"
/** Exact server contract version this module was released with. */
export declare const CONTRACT_VERSION: string
/** Minimum spacing between watch refreshes (`watchSessions`, `watchTasks`, `watchInbox`, `watchJson`). It cannot be lowered. */
export declare const MIN_WATCH_INTERVAL_MS: 15000

export type SessionStatus =
  | "pending"
  | "running"
  | "interrupting"
  | "completed"
  | "failed"
  | "interrupted"
  | (string & {})

export type CayuClientErrorKind =
  | "auth"
  | "contract"
  | "not_found"
  | "unavailable"
  | "http"
  | "network"
  | "protocol"

export declare class CayuClientError extends Error {
  readonly name: "CayuClientError"
  readonly kind: CayuClientErrorKind
  /** HTTP status when the error came from a response. */
  readonly status: number | null
  /** Whether the client retries this error with backoff instead of stopping. */
  readonly retryable: boolean
  /** Delay requested by a `Retry-After` header, in milliseconds. */
  readonly retryAfterMs: number | null
  constructor(
    kind: CayuClientErrorKind,
    message: string,
    options?: {
      status?: number | null
      retryable?: boolean
      retryAfterMs?: number | null
      cause?: unknown
    },
  )
}

/** One durable session event, delivered once and in `sequence` order. */
export interface CayuEvent {
  sequence: number
  id: string
  type: string
  session_id: string
  interaction_id: string | null
  agent_name: string | null
  environment_name: string | null
  workflow_name: string | null
  tool_name: string | null
  payload: Record<string, unknown>
  timestamp: string
}

/** Session list item returned by `GET /api/sessions`. */
export interface CayuSession {
  id: string
  status: SessionStatus
  agent_name: string
  provider_name: string | null
  model: string | null
  parent_session_id: string | null
  causal_budget_id: string | null
  environment_name: string | null
  created_at: string
  updated_at: string
  labels: Record<string, string>
  [field: string]: unknown
}

/**
 * `GET /api/sessions/{id}/usage` response; see the OpenAPI `SessionUsageSummary`
 * schema. Token counters are decimal strings so large totals stay exact.
 */
export interface CayuSessionUsage {
  session_id: string
  model_steps: number
  tool_calls: number
  provider_names: string[]
  models: string[]
  usage: {
    input_tokens: string
    output_tokens: string
    total_tokens: string
    reasoning_output_tokens: string
    [field: string]: unknown
  }
  [field: string]: unknown
}

/** The `/api/contract` response. Only the fields this module reads are typed. */
export interface CayuContract {
  api_prefix: string
  contract_version: string
  client?: {
    module_url: string | null
    types_url: string | null
    version: string
    guide_topic: string
  }
  capabilities: Record<string, unknown>
  [field: string]: unknown
}

export interface ConnectOptions {
  /** Control-plane API base. Defaults to `./api` next to this module. */
  apiBaseUrl?: string | URL
  /** Extra request headers, for example an `Authorization` header. */
  headers?: Record<string, string>
  /** Fetch credentials mode. Defaults to `"same-origin"`. */
  credentials?: RequestCredentials
  /** Fetch implementation. Defaults to `globalThis.fetch`. */
  fetch?: typeof fetch
  /**
   * Load the page again when a sign-in proxy in front of the server answers 401
   * with `X-Cayu-Sign-In: required`, which signs the person in again; once until a signed-in
   * answer. The request still fails with `kind` `auth`. Defaults to `true`.
   */
  renewSignIn?: boolean
  signal?: AbortSignal
}

export interface FollowSessionOptions {
  /** Resume point. Only events with a greater sequence are delivered. */
  afterSequence?: number
  /** Event types not passed to `onEvent`. Lifecycle events are still read to detect the end. */
  excludeEventTypes?: readonly string[]
  /** Called once per event, deduplicated and in sequence order. */
  onEvent?: (event: CayuEvent) => void
  /** Called when the authoritative session status changes. */
  onStatus?: (status: SessionStatus) => void
  /** Called once with the non-retryable error that stopped the follow. */
  onError?: (error: CayuClientError) => void
  /** Base polling interval for the fallback transport. Defaults to 2000 ms. */
  pollIntervalMs?: number
  /** Aborting stops the follow; `done` then resolves with reason `"aborted"`. */
  signal?: AbortSignal
}

export interface FollowResult {
  /** `"terminal"` when the session ended, `"aborted"` when stopped by the caller. */
  reason: "terminal" | "aborted"
  status: SessionStatus | null
  lastSequence: number | null
}

export interface SessionFollow {
  /**
   * Resolves once the session is terminal and its events are delivered, or
   * when the follow is stopped. Rejects with a `CayuClientError` on a
   * non-retryable auth, contract, or not-found error. No requests are made
   * after it settles.
   */
  readonly done: Promise<FollowResult>
  stop(): void
  /** Highest sequence delivered or scanned so far; pass it as `afterSequence` to resume. */
  readonly lastSequence: number | null
  readonly status: SessionStatus | null
  readonly transport: "stream" | "poll" | null
  /** Most recent error, including retryable errors the client recovered from. */
  readonly lastError: CayuClientError | null
}

export interface WatchSessionsFilter {
  /** One status or several. Several statuses are read with one request each. */
  status?: SessionStatus | readonly SessionStatus[]
  agentName?: string
  environmentName?: string
  parentSessionId?: string
  /** `key=value` label filters. */
  labels?: readonly string[]
  /** Page size per request. Defaults to 100. */
  limit?: number
}

export type WatchStopReason = "idle" | "stopped" | "error"

export interface WatchSessionsOptions {
  /** Called with the merged session list whenever it changes. */
  onChange?: (sessions: CayuSession[]) => void
  /** Called once with the non-retryable error that stopped the watch. */
  onError?: (error: CayuClientError) => void
  /** Called once when the watch stops. `"idle"` means no listed session was active. */
  onStop?: (reason: WatchStopReason) => void
  /** Refresh interval. Values below 15000 ms are raised to 15000 ms. */
  intervalMs?: number
  /** Ceiling for the backoff applied while nothing changes. Defaults to 120000 ms. */
  maxIntervalMs?: number
  signal?: AbortSignal
}

export type TaskStatus =
  | "pending"
  | "waiting_dependencies"
  | "waiting_group"
  | "dependency_skipped"
  | "claimed"
  | "running"
  | "paused"
  | "blocked"
  | "needs_attention"
  | "completed"
  | "failed"
  | "cancelled"
  | (string & {})

/** Task list item returned by `GET /api/tasks`; see the OpenAPI `ApiTaskListItem` schema. */
export interface CayuTask {
  id: string
  type: string
  title: string | null
  status: TaskStatus
  status_reason: string | null
  error_code: string | null
  session_id: string | null
  parent_task_id: string | null
  assigned_agent_name: string | null
  created_at: string
  updated_at: string
  completed_at: string | null
  [field: string]: unknown
}

/** A top-level input or metadata value a task must have. */
export type TaskValue = string | number | boolean

export interface WatchTasksFilter {
  /** One task type or several. Several types are read with one request each. */
  type?: string | readonly string[]
  /** One status or several. */
  status?: TaskStatus | readonly TaskStatus[]
  /**
   * Top-level input values every listed task has, as its detail shows them, for
   * example `{ repository: "example/app" }`. Numbers match by value.
   */
  input?: Readonly<Record<string, TaskValue>>
  /** The run a task belongs to: its `metadata.run`. */
  run?: string
  /** Other top-level metadata values every listed task has. */
  metadata?: Readonly<Record<string, TaskValue>>
  /** Page size per request, newest update first. Defaults to 100. */
  limit?: number
}

export interface WatchTasksOptions {
  /** Called with the merged task list, newest update first, whenever it changes. */
  onChange?: (tasks: CayuTask[]) => void
  /** Called once with the non-retryable error that stopped the watch. */
  onError?: (error: CayuClientError) => void
  /** Called once when the watch stops. */
  onStop?: (reason: Exclude<WatchStopReason, "idle">) => void
  /** Refresh interval. Values below 15000 ms are raised to 15000 ms. */
  intervalMs?: number
  /** Ceiling for the backoff applied while nothing changes. Defaults to 120000 ms. */
  maxIntervalMs?: number
  signal?: AbortSignal
}

export type InboxItemKind = "approval" | "question" | "recovery" | "knowledge" | "notice"
export type InboxDecision =
  | "approve"
  | "deny"
  | "answer"
  | "recover"
  | "dismiss"
  | "keep"
  | "drop"
  | "acknowledge"
export type InboxSettledDecision =
  | "approve"
  | "deny"
  | "expire"
  | "answer"
  | "recover"
  | "dismiss"
  | "keep"
  | "drop"
  | "acknowledge"
  | "resolve"

/**
 * One thing waiting on a person; see the OpenAPI `InboxItem` schema. Text fields
 * are untrusted: render them as escaped text. `id` names one exact pause or
 * proposal revision.
 */
export interface InboxItem {
  id: string
  kind: InboxItemKind
  attention_id: string | null
  session_id: string | null
  /** The title of the session an approval, question or recovery item waits in, if it has one. */
  session_title?: string | null
  agent_name: string | null
  created_at: string
  title: string
  detail: string | null
  tool_name: string | null
  arguments: null
  /**
   * Why an approval or recovery item shows no arguments: "no_review_policy" when the
   * agent configured no human review policy (such as ToolArgumentReview), "quarantined"
   * when one decides what protected human review shows.
   */
  arguments_unavailable_reason: "quarantined" | "no_review_policy" | null
  /**
   * An approval's tool effect and why it was asked; null for other kinds. Names the
   * application chose: shown without a human review policy.
   */
  approval: {
    tool_effect: "none" | "idempotent" | "external"
    policy: "taint_aware" | "approval_floor" | "mandatory_control" | null
    matched_taint_labels: string[]
    /** The earliest call that added each matched label; event_id is null within the same round. */
    taint_sources: { tool_name: string; event_id: string | null; taint_labels: string[] }[]
    /**
     * Every call this decision settles, in the model's order. Approving runs the "eligible"
     * ones; `tool_name` is null for a withheld one. Absent when they aren't known: say so,
     * since approving may run others.
     */
    calls?: {
      tool_name: string | null
      on_grant: "eligible" | "denied" | "withheld" | "refused" | "unchecked"
      reason: string | null
      /** The runs its tool will make in other places if it runs. Absent when it planned none. */
      planned_runs?: {
        tool_name: string
        place: string
        /** Whether this run is one that needs a person; approving the call covers it. */
        needs_approval: boolean
        reason: string | null
      }[]
    }[]
  } | null
  /**
   * What an approval is about, from the signed-in person's own human review. Only a list
   * read with `review_purpose` has it; `text` is null when the policy chose no line.
   */
  review?: {
    status: "permitted" | "redacted" | "unavailable"
    label: string | null
    text: string | null
    /** How many calls approving covers; the line can be about one of several. */
    calls: number
  } | null
  question: string | null
  options: string[]
  /**
   * Every call of the step a session's question is part of, in the model's order. Answering
   * lets the "eligible" ones run, and the call that asks is one of them. `tool_name` is null
   * for a withheld one. Absent for other kinds, and when they aren't known: say so, since
   * answering may run others.
   */
  question_calls?: {
    tool_name: string | null
    on_grant: "eligible" | "denied" | "withheld" | "refused" | "unchecked"
    reason: string | null
    /** The runs its tool will make in other places if it runs. Absent when it planned none. */
    planned_runs?: {
      tool_name: string
      place: string
      /** Always false here: a call that needs a person is asked about before the question. */
      needs_approval: boolean
      reason: string | null
    }[]
  }[]
  knowledge: {
    entry_id: string
    revision: number
    kind: string
    /** The notes a proposed merge was made from. Null in the list and for other proposals. */
    merges?: {
      entry_id: string
      /** The revision that was merged. */
      revision: number
      /** What keeping the merge does to the note: archives it, or leaves it as it is. */
      kept: "archives" | "leaves"
      /** Changed or deleted after the merge was proposed, which then can't be kept. */
      changed: boolean
      /** The note is there, but you may not read it as it is now. The merge can be dropped. */
      withheld: boolean
      /** The revision shown here. This and what follows are null when it is gone or withheld. */
      current_revision: number | null
      status: string | null
      kind: string | null
      title: string | null
      text: string | null
    }[] | null
    /** Set when a reviewer dropped this entry and it was proposed again. */
    dropped_before?: {
      revision: number
      decided_by: string | null
      decided_at: string
      reason: string | null
    } | null
  } | null
  notice: InboxNotice | null
  /** What the item accepts; empty when it is settled elsewhere. */
  decisions: InboxDecision[]
  /**
   * What recovering a recovery item takes, always with a `reason`. "lookup": no evidence, or
   * `structured`; "structured": `structured`; "outcome": `outcome` and `message`. Null for
   * other kinds, and when the item can only be dismissed.
   */
  recovery?: {
    evidence: "lookup" | "structured" | "outcome"
    /** The JSON Schema `structured` must match; null for "outcome". */
    evidence_schema: Record<string, unknown> | null
    /** Send the question's `answer` too. */
    answer_required: boolean
  } | null
  /** A recovery item's runner commands, without their arguments. Only with `getInboxItem`. */
  command_summary?: {
    programs: string[]
    effect_class: "read_only" | "local_write" | "network" | "push" | "unknown"
    /** Some program names aren't shown. */
    programs_withheld: boolean
  } | null
  /** The paused session's deadline, for approvals and questions; null when it has none. */
  execution_deadline?: {
    expires_at: string
    source: string
    origin: "explicit" | "run_default" | "enclosing" | null
    /** False when settling gives the session back the time it had left when it paused. */
    waiting_counts: boolean
  } | null
}

/** An application notice. An older server leaves out `role` and what follows it. */
export interface InboxNotice {
  key: string
  occurrence: number
  severity: "info" | "warning" | "error"
  /** Who it is for. An address: it hides the item from no one. */
  role?: string | null
  /** The Agent it is about. */
  agent?: string | null
  /** An https address, or a path on the application's own site. Show where it leads. */
  link?: string | null
  /** `value` is exact text: a plain decimal, or YYYY-MM-DD for a date. */
  fields?: {
    name: string
    type: "text" | "number" | "amount" | "date"
    value: string
    currency: string | null
  }[]
  /** When the question it asks expires. An item that takes `answer` asks one. */
  answer_by?: string | null
}

export interface InboxSettlement {
  reason: string | null
  decision: InboxSettledDecision
  /** The recorded answer to a notice's question, a person's text; absent otherwise. */
  answer?: string
  /** `null` when the Runtime has no record of the person. */
  decided_by: { subject: string; tenant: string | null; source: string | null } | null
  decided_at: string | null
  /** The validated receipt a recovery settled on; `null` for every other settlement, absent from older servers. */
  evidence?: InboxSettlementEvidence | null
}

/** The validated receipt a recovery settled on, as its session events record it. */
export interface InboxSettlementEvidence {
  receipt_id: string
  receipt_schema: string
  outcome: "completed" | "failed"
  /** Who vouched for the effect: the tool's reconciler, or a person (operator). */
  source: "adapter" | "reconciler" | "operator"
  receipt_digest: string
}

/** One item's current state, wherever it was settled. */
export interface InboxItemState {
  id: string
  kind: InboxItemKind
  status: "pending" | "settled" | "superseded" | "unavailable"
  session_id: string | null
  agent_name: string | null
  /** Present while pending. */
  item: InboxItem | null
  /** Present once settled. */
  settlement: InboxSettlement | null
  /**
   * For a pending approval read on its own with `getInboxItem` (never in a list): the kept
   * knowledge the call rests on and how it stands now. Null for other items.
   */
  knowledge_relied_on?: InboxKnowledgeReliance | null
  /** For a notice read on its own that no longer waits: what it said and asked. */
  past_item?: InboxItem | null
  /** For a notice read on its own: the item of the occurrence before it. */
  previous_id?: string | null
}

export interface InboxKnowledgeRevision {
  entry_id: string
  revision: number
  /** The store it came from; null when its lookup named none. */
  store_id: string | null
  shown_as: ("text" | "preview" | "listed")[]
  state: "current" | "replaced" | "retired" | "not_found" | "store_unavailable"
  current_revision: number | null
  /** Reason codes of the open flags on this revision. */
  flags: string[]
  in_doubt: boolean
}

export interface InboxKnowledgeReliance {
  revisions: InboxKnowledgeRevision[]
  /** A listed revision is flagged, replaced, retired, gone, or couldn't be read. */
  in_doubt: boolean
  /** False when the list may be missing something: show "may be incomplete". */
  complete: boolean
  incomplete_because: string[]
  /** Some of it isn't shown to this caller; nothing else is said about that part. */
  withheld: boolean
  /** Names all of the above. Send it as `knowledge_seen` when approving. */
  digest: string
}

export interface InboxIssue {
  code: string
  detail: string
  session_id: string | null
  agent_name: string | null
}

export interface InboxPage {
  items: InboxItem[]
  next_cursor: string | null
  has_more: boolean
  issues: InboxIssue[]
}

/** The body of `POST /api/inbox/{id}/settle`. */
export interface InboxSettleRequest {
  decision: InboxDecision
  /**
   * Durable rationale. Required for `recover` and `dismiss`, and never blank. Optional for
   * the others; only the answer to a notice's question doesn't take one.
   */
  reason?: string
  /** For `approve`: the changed arguments the tool runs with. */
  arguments?: Record<string, unknown>
  /** For `approve`: an edit the application stored itself, named by digests. */
  approval_revision?: { proposed_digest: string; approved_digest: string }
  /** For `answer`, and for `recover` when the item's `recovery.answer_required`. */
  answer?: string
  /** For `recover`: the evidence that names the effect; with `outcome`, the call's result. */
  structured?: Record<string, unknown>
  /** For `recover` with the evidence "outcome": what happened. It and `message` go together. */
  outcome?: "completed" | "failed"
  message?: string
  /**
   * Required for an approval or a session's question when the application configures a
   * human-review policy. It can't go with `arguments`.
   */
  review_reference?: Record<string, unknown>
  /** Exact task continuation authority for a worker-owned approval or question. */
  task_worker_id?: string
  /** An elected interrupted handoff; requires task_worker_id. */
  task_handoff_id?: string
  task_continuation?: "claim"
  /**
   * For an approval refused with "profile_changed": adopt the application's current profile.
   * Use a new `idempotency_key` for each adoption. `requested_by` is only for a server
   * without authentication; otherwise it is refused.
   */
  profile_adoption?: { idempotency_key: string; reason: string; requested_by?: string }
  /** For `approve`: the `digest` of the `knowledge_relied_on` the person was shown. */
  knowledge_seen?: string
}

export type InboxSettleResult =
  | {
      settled: true
      /** True when this exact decision was already recorded. */
      replayed: boolean
      item: InboxItemState
    }
  | {
      settled: false
      code:
        | "already_settled"
        | "superseded"
        | "expired"
        | "unavailable"
        | "not_settleable"
        | "conflict"
        | "profile_changed"
        | "knowledge_changed"
        | "evidence_rejected"
        | "outcome_still_unknown"
      message: string
      item: InboxItemState | null
    }

/** Everything waiting, read page by page up to a bound. */
export interface InboxSnapshot {
  items: InboxItem[]
  issues: InboxIssue[]
  /**
   * False when more items were waiting than the watch reads: more pages than it
   * follows, or an `inbox_truncated` or `knowledge_truncated` issue.
   */
  complete: boolean
}

export interface InboxFilters {
  /** Search only public, redacted item text. */
  q?: string
  session_id?: string
  agent_name?: string
  kind?: InboxItemKind
  /**
   * Only the notices raised for this role. A server that doesn't advertise
   * `inbox_role_filter` would ignore it, so the inbox methods throw `unavailable` there.
   */
  role?: string
}

export interface InboxCounts {
  counts: Record<InboxItemKind, number> | null
  total_count: number | null
  complete: boolean
  unavailable_reason: "access_limited" | "source_incomplete" | null
}

export interface WatchInboxOptions extends InboxFilters {
  /**
   * Called with the whole inbox whenever an item appears, leaves, moves or shows
   * something else under the same id, such as an open notice raised again.
   */
  onChange?: (inbox: InboxSnapshot) => void
  /**
   * Called once with the non-retryable error that stopped the watch, including a
   * later page's cursor refused (409 or 422) again after the refresh started over.
   */
  onError?: (error: CayuClientError) => void
  /** Called once when the watch stops. */
  onStop?: (reason: Exclude<WatchStopReason, "idle">) => void
  /** Refresh interval. Values below 15000 ms are raised to 15000 ms. */
  intervalMs?: number
  /** Ceiling for the backoff applied while nothing changes. Defaults to 120000 ms. */
  maxIntervalMs?: number
  signal?: AbortSignal
}

/** `/api/app`: the Agent's name, the signed-in person's access, and protected review. */
export interface AppInfo {
  name: string
  runtime_version: string
  role: string | null
  full_access: boolean
  /** A human review policy is configured: settling an approval or question needs its reference. */
  human_review_required: boolean
  /** The purpose to request reviews with; null when there's no policy or it names none. */
  human_review_purpose: string | null
}

export interface HumanReviewContext {
  purpose: string
  recipient: string
  tenant?: string | null
}

/** Opaque proof of the review a person saw; send it back as `review_reference`. */
export interface HumanReviewReference {
  content_tag: string
  context: HumanReviewContext
  policy_version: string
}

export type HumanReviewStatus = "permitted" | "redacted" | "unavailable"

/** Protected review content. Text fields are HTML-escaped (`display_format`). */
export interface HumanReviewView {
  session_id: string
  status: HumanReviewStatus
  guidance: string
  kind?: "user_input" | "tool_approval" | null
  interaction_id?: string | null
  tool_round_id?: string | null
  tool_call_id?: string | null
  reference?: HumanReviewReference | null
  fields?: { label: string; text: string }[]
  /** Fields shown only in part; read one whole with `readHumanReviewLongField`. */
  long_fields?: { key: string; label: string; characters: number }[]
  calls?: {
    tool_call_id: string
    tool_name: string
    on_grant: "eligible" | "denied" | "withheld" | "refused" | "unchecked"
    /** The runs its tool planned in other places. Their arguments are in `fields`. */
    planned_runs?: { tool_name: string; place: string }[]
  }[]
  display_format?: "html_escaped_text"
}

export interface HumanReviewLongFieldView {
  session_id: string
  key: string
  status: HumanReviewStatus
  label?: string | null
  text?: string | null
  characters?: number | null
  display_format?: "html_escaped_text"
}

export interface CayuClient {
  readonly contract: CayuContract
  /** Whether the server advertises the session follow stream. */
  readonly streamAvailable: boolean
  followSession(sessionId: string, options?: FollowSessionOptions): SessionFollow
  /** Returns a function that stops the watch. */
  watchSessions(filter?: WatchSessionsFilter, options?: WatchSessionsOptions): () => void
  getSessionUsage(sessionId: string, options?: { signal?: AbortSignal }): Promise<CayuSessionUsage>
  /** Whether the server serves the agent's inbox. The inbox methods throw `unavailable` otherwise. */
  readonly inboxAvailable: boolean
  /** Whether the inbox can be filtered by a notice's `role`. */
  readonly inboxRoleFilterAvailable: boolean
  listInbox(
    options?: InboxFilters & {
      limit?: number
      cursor?: string
      /** Say what each approval is about, from the person's human review for this purpose. */
      review_purpose?: string
      signal?: AbortSignal
    },
  ): Promise<InboxPage>
  getInboxCounts(
    options?: Omit<InboxFilters, "kind"> & { signal?: AbortSignal },
  ): Promise<InboxCounts>
  getInboxItem(itemId: string, options?: { signal?: AbortSignal }): Promise<InboxItemState>
  /**
   * Settle one item as the signed-in person. Resolves with `settled: false` when
   * the item was already settled, replaced or expired. Repeating the same
   * decision is safe: it resolves with `replayed: true`.
   */
  settleInboxItem(
    itemId: string,
    decision: InboxSettleRequest,
    options?: { signal?: AbortSignal },
  ): Promise<InboxSettleResult>
  /** Returns a function that stops the watch. It never stops as idle. */
  watchInbox(options?: WatchInboxOptions): () => void
  getAppInfo(options?: { signal?: AbortSignal }): Promise<AppInfo>
  /** The current protected review of a session's pending approval or question. */
  getHumanReview(
    sessionId: string,
    options: { purpose: string; signal?: AbortSignal },
  ): Promise<HumanReviewView>
  /** One field the review at `reference` shows only in part, whole. */
  readHumanReviewLongField(
    sessionId: string,
    reference: HumanReviewReference,
    key: string,
    options?: { signal?: AbortSignal },
  ): Promise<HumanReviewLongFieldView>
  /** Whether the server serves tasks. `watchTasks` throws `unavailable` otherwise. */
  readonly tasksAvailable: boolean
  /**
   * Watch the tasks that match `filter`. Each read sends the ETag of the last answer,
   * so an unchanged list costs a 304. Pauses while the page is hidden, backs off while
   * nothing changes, and never stops as idle. Returns a function that stops the watch.
   * Throws `unavailable` for an `input`, `metadata` or `run` filter when the server
   * doesn't advertise the `task_value_filters` capability, since it would ignore them.
   */
  watchTasks(
    filter: WatchTasksFilter,
    onChange: (tasks: CayuTask[]) => void,
    options?: Omit<WatchTasksOptions, "onChange">,
  ): () => void
  watchTasks(filter?: WatchTasksFilter, options?: WatchTasksOptions): () => void
}

export interface WatchJsonOptions<T = unknown> {
  /** Called with the parsed JSON body whenever it changes. */
  onChange?: (value: T) => void
  /** Called once with the non-retryable error that stopped the watch. */
  onError?: (error: CayuClientError) => void
  /** Called once when the watch stops. */
  onStop?: (reason: Exclude<WatchStopReason, "idle">) => void
  /** Refresh interval. Values below 15000 ms are raised to 15000 ms. */
  intervalMs?: number
  /** Ceiling for the backoff applied while nothing changes. Defaults to 120000 ms. */
  maxIntervalMs?: number
  /** Extra request headers, for example an `Authorization` header. */
  headers?: Record<string, string>
  /** Fetch credentials mode. Defaults to `"same-origin"`. */
  credentials?: RequestCredentials
  /**
   * Load the page again when a sign-in proxy in front of the server answers 401
   * with `X-Cayu-Sign-In: required`, which signs the person in again; once until a signed-in
   * answer. The request still fails with `kind` `auth`. Defaults to `true`.
   */
  renewSignIn?: boolean
  /** Fetch implementation. Defaults to `globalThis.fetch`. */
  fetch?: typeof fetch
  signal?: AbortSignal
}

/** Read `/api/contract`, check its version, and return a client. */
export declare function connect(options?: ConnectOptions): Promise<CayuClient>

/**
 * Watch any JSON route of the application without connecting to Cayu's API.
 * `url` is any same-origin or absolute address, relative to the page. Keeps the
 * 15-second floor, backs off while nothing changes, pauses while hidden, and
 * sends `If-None-Match` when the last answer had an `ETag` (a `304` counts as
 * unchanged). Never stops as idle; returns a function that stops the watch.
 */
export declare function watchJson<T = unknown>(
  url: string | URL,
  options?: WatchJsonOptions<T>,
): () => void
