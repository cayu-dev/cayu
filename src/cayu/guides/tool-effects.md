# Choosing a ToolEffect

`ToolEffect` tells Cayu what replay can do to externally meaningful durable
state. Classify the operation's behavior, not its implementation, transport,
price, or name.

- `NONE`: replay creates no externally meaningful durable mutation and needs no
  downstream idempotency identity.
- `IDEMPOTENT`: the operation may mutate state, but a stable downstream
  idempotency contract or key collapses repeated execution.
- `EXTERNAL`: the operation has a non-idempotent or outcome-ambiguous external
  effect that generic retry must never assume is safe to repeat.

## Canonical decisions

| Operation behavior | ToolEffect | Why |
| --- | --- | --- |
| Pure computation | `NONE` | Replay creates no externally meaningful durable mutation. |
| Stable local file, database, search, or public HTTP read, including a paid or logged read | `NONE` | Transport, billing, and observability do not turn a read into a mutation. |
| Consuming read, dequeue, or one-time-token invalidation without a stable replay contract | `EXTERNAL` | The call mutates durable state and replay may consume again. |
| Read that creates a durable snapshot or artifact without a stable replay contract | `EXTERNAL` | Snapshot creation is a durable mutation and replay may create another snapshot. |
| Write or other mutating operation with a stable downstream idempotency key or equivalent replay contract | `IDEMPOTENT` | The downstream system collapses repeated execution through a stable operation identity or equivalent idempotency contract. |
| Ordinary file write, email, payment, or other mutation without such a contract | `EXTERNAL` | Replay may repeat the mutation. |
| Mutating request whose outcome is unknown after a timeout or disconnect and has no stable replay contract | `EXTERNAL` | The caller cannot prove whether the first mutation committed or safely collapse replay. |

An ordinary public HTTP GET used for remote research is therefore `NONE`. It
does not become `IDEMPOTENT` merely because it crosses a network, is logged, is
rate-limited, or costs money. Conversely, a method or tool named "read" is not
necessarily `NONE`: dequeueing work, consuming a one-time token, or creating a
durable artifact snapshot mutates state.

When behavior is uncertain, use `EXTERNAL` until the application can name and
test a stable downstream replay contract.

The classification describes replay safety; Cayu does not retry a failed
tool call. There is one replay: when the process running a session dies inside
a `NONE` or `IDEMPOTENT` call and the next `run` or `resume` takes over that
execution, Cayu runs the interrupted call once more before the model continues.
Answering a question, resolving an approval or a provider operation also takes
over a dead execution, but closes the round with the unknown-outcome result
instead of replaying. The replay keeps the call's
`ToolContext.idempotency_key` and original arguments, and it goes through the
current tool policy and hooks. A call that current policy now denies or would
send for approval is not replayed: its first attempt started and its outcome is
unknown, so it gets the unknown-outcome result. When the replay runs the tool,
its terminal event carries `replayed_after_recovery: true`. A replay that a
`before_tool_call` hook blocks or short-circuits, or that policy refuses after a
hook changed its arguments, records that result like any call, without the flag.
A crash during the replay is not replayed again; the call then gets the usual
unknown-outcome result. If the `run` or `resume` that took over fails before the
replay runs, the round stays open (the session is `interrupted`, or `failed` if
the failure happened during the run): the next `run` or `resume` replays it, and
`recover_incomplete_session` closes it with the unknown-outcome result. Calls that never started are not dispatched by recovery. Each replay
checks the continuation's run/session limits and budgets before dispatch; a
reached limit closes unfinished calls with their recovery outcomes and stops
the continuation. `EXTERNAL` tools are never replayed.

Replay covers plain application tools in rounds without an environment, a
task contract, or invocation secrets (a vault or credential proxy), and only
when every unfinished call in the round qualifies and current policy allows
it. Tools with child sessions, workspace mutation, auxiliary inference, an
effect reconciler or their own durable recovery keep their own recovery paths.
Pass `SessionExecutionConfig(replay_interrupted_tool_calls=False)` to turn the
replay off; interrupted calls then get the unknown-outcome result.

The replay runs in a new process, so it sees only durable state. A tool that
checks state kept in process memory by earlier calls, such as "the order was
read in this turn", refuses the replay after a crash, and the model gets that
refusal as the call's result. Keep such preconditions in durable storage, or
derive them from the call's arguments and `ToolContext`, so the replay can
return the existing outcome. Deduplicate the write on
`ToolContext.idempotency_key`, which the replay preserves, rather than on
anything the crashed process held in memory.

## Act-once recovery

Use this focused protocol with the canonical `cayu guide durable-operations`
lifecycle when an external mutation may commit before its success acknowledgement
reaches Cayu. A timeout, cancellation, disconnect, worker crash, or
commit-then-raise failure can leave the local outcome ambiguous. A missing local
receipt is not proof that the external mutation did not commit.

Keep one stable operation identity through every transition:

```text
proposed -> authorized -> intent_recorded -> completed
                                  \-> outcome_unknown
                                      -> completed | safe_to_retry | manual_review
```

- `proposed` identifies one bounded mutation and target.
- `authorized` records authority for that exact proposal. Authority must come
  from policy and an authenticated product boundary, not from this state name.
- `intent_recorded` is a durable, atomic record written before dispatch. It is
  evidence that dispatch may occur, not evidence that the effect completed.
- `completed` requires a trustworthy terminal receipt tied to the same operation
  identity, plus separate fresh post-action verification.
- `outcome_unknown` means dispatch may have committed but no trustworthy terminal
  receipt is locally durable. Stop and reconcile before any retry.
- `safe_to_retry` is valid only when an authoritative downstream query proves the
  original mutation did not commit. Recheck authorization before redispatch.
- `manual_review` is required when reconciliation is unavailable, inconclusive,
  contradictory, or cannot bind its evidence to the same operation identity.

When a runtime-classified tool timeout becomes an unknown external outcome, the
`tool.effect.outcome_unknown` event retains bounded `failure_evidence` with a
`timeout` classification. This diagnostic contains neither tool arguments nor
result content and does not authorize retry or prove the external operation stopped.

When the tool raises instead, `failure_evidence` lists the exception types and keeps
`exception_message`: the message with its cause chain or group leaves, masked by the
workload secret redactor and bounded to 2,048 bytes. The `session.interrupted` event
names the call with `tool_name` and `tool_call_id`, and the process that ran the tool
logs the masked traceback at error level.

An invalid tool result is not a reconciliation receipt. Its raw response fields,
including a field named `receipt_id`, are not copied into the default unknown-effect
event. Reconcile the retained logical call using the registered adapter's lookup
or a separately supplied receipt accepted by that adapter's validator.

Interruption after the runtime persists a preparation but before dispatch consumes
it is different from an unknown external outcome. Recovery atomically settles the
exact unconsumed preparation as `tool.call.failed`, with `executed=false` and
`outcome_unknown=false` in the structured result. The effect record retains no
dispatch identity or external receipt. This settlement competes with dispatch on
the same durable comparison; it never reruns the tool. Recovery plans offer
`automatic_repair` for a prepared call when ownership and registration checks
permit it. Executing that exact plan can settle an ordinary round, retaining its
completed siblings, without calling a model or tool. Re-plan after the receipt
and inspect the remaining blockers before proceeding.

Targeted grants still require their normal continuation owner after preparation
settlement. Approval and answer requirements are unchanged. Use normal resume
or the existing approval/user-input resolution entrance when continuation is
needed; automatic repair does not authorize new research or an external retry.

A terminal receipt and fresh verification answer different questions. The
receipt is downstream evidence about the attempted operation. Verification is a
new read of the resulting state. Neither can be replaced by the durable intent,
and narration by the model is neither receipt nor verification.

The following credential-free contract uses fake process-local maps only to make
the crash window deterministic. Production intent, outcomes, and reconciliation
evidence must be durable and tenant-qualified. The fake downstream system commits
the mutation and then raises before returning its success acknowledgement. The
recovery path queries that system by the same operation identity and never calls
`dispatch` again.

```python
class CommitThenRaiseSystem:
    """Fake downstream system that loses one success acknowledgement."""

    def __init__(self) -> None:
        self.committed: dict[str, str] = {}
        self.dispatch_count = 0
        self.operation_ids_seen: list[str] = []

    def dispatch(self, operation_id: str, *, target: str) -> dict[str, str]:
        self.operation_ids_seen.append(operation_id)
        self.dispatch_count += 1
        if operation_id in self.committed:
            raise AssertionError("logical operation was dispatched twice")
        self.committed[operation_id] = target
        raise ConnectionError("lost success acknowledgement after commit")

    def reconcile(self, operation_id: str) -> dict[str, str] | None:
        self.operation_ids_seen.append(operation_id)
        target = self.committed.get(operation_id)
        if target is None:
            return None
        return {
            "operation_id": operation_id,
            "target": target,
            "status": "committed",
        }

    def verify(self, operation_id: str) -> dict[str, object]:
        self.operation_ids_seen.append(operation_id)
        target = self.committed.get(operation_id)
        return {
            "operation_id": operation_id,
            "target": target,
            "verified": target is not None,
        }


def run_commit_then_raise_contract() -> tuple[dict, CommitThenRaiseSystem, list]:
    operation_id = "change-0001"
    timeline = [
        ("proposed", operation_id),
        ("authorized", operation_id),
        ("intent_recorded", operation_id),  # persist before dispatch
    ]
    record = {
        "operation_id": operation_id,
        "target": "demo",
        "state": "intent_recorded",
        "receipt": None,
        "verification": None,
    }
    external_system = CommitThenRaiseSystem()
    try:
        external_system.dispatch(operation_id, target=record["target"])
    except ConnectionError:
        record["state"] = "outcome_unknown"
        timeline.append(("outcome_unknown", operation_id))

    # A replacement worker loads this record and reconciles before any retry.
    receipt = external_system.reconcile(operation_id)
    if receipt is None:
        record["state"] = "manual_review"
        timeline.append(("manual_review", operation_id))
        return record, external_system, timeline
    record["receipt"] = receipt
    if (
        receipt.get("operation_id") != operation_id
        or receipt.get("target") != record["target"]
        or receipt.get("status") != "committed"
    ):
        record["state"] = "manual_review"
        timeline.append(("manual_review", operation_id))
        return record, external_system, timeline
    verification = external_system.verify(operation_id)
    record["verification"] = verification
    if (
        verification.get("operation_id") != operation_id
        or verification.get("target") != record["target"]
        or verification.get("verified") is not True
    ):
        record["state"] = "manual_review"
        timeline.append(("manual_review", operation_id))
        return record, external_system, timeline
    record["state"] = "completed"
    timeline.append(("completed", operation_id))
    return record, external_system, timeline
```

For a real `safe_to_retry` result, require positive downstream evidence that the
first mutation did not commit; absence from an eventually consistent read is not
enough. Retain the original operation identity and durable uncertainty even when
an operator must finish reconciliation manually.

### Fault checklist

- **Duplicate delivery:** the same operation identity cannot describe different
  targets, and recovery does not redispatch a merely uncertain operation.
- **Restart after intent:** a replacement worker sees `intent_recorded` or
  `outcome_unknown` and reconciles before doing more work.
- **Concurrent workers:** use one transactional compare-and-set owner for each
  transition; a process-local lock is not durable fencing.
- **Timeout or cancellation:** if it can occur after dispatch, record
  `outcome_unknown`; do not translate it into failure-safe retry.
- **Commit-then-raise:** assume the mutation may have committed even though the
  tool returned an exception.
- **Lost success acknowledgement:** query the downstream system using the same
  operation identity instead of creating a new attempt identity.
- **Unavailable reconciliation:** retain uncertainty and require `manual_review`.

This is an act-once-or-stop application protocol. It does not create generic
exactly-once execution for arbitrary external systems. `ToolEffect` classifies
replay risk; it does not authorize execution. Policy, authenticated approval,
durable ownership, and downstream reconciliation remain separate controls.

## Register a reconciler

A reconciler settles an `EXTERNAL` call whose outcome is unknown by asking the
downstream system, through a lookup or by checking a supplied receipt. Pass one
per tool as `register_agent(tool_effect_reconcilers={"tool_name": registration})`,
or let the tool carry its own in `Tool.tool_effect_reconciler`: registering the
tool, in `tools` or `proposal_tools`, registers it, and an entry in
`tool_effect_reconcilers` replaces it. Tools that reach an agent another way
(a fork controller's tools, a refreshed MCP toolset) can't bring one and are
refused if they do. The
reconciler gets the call's identity and its `idempotency_key` in a
`ToolEffectReconciliationContext`, so the tool must leave something downstream
that the key finds. Every path that runs a reconciler (`reconcile_tool_effect`,
the CLI, the server) passes the same context, with two lookup aids:

- `arguments` are the call's own arguments, but only when the copy the runtime
  kept hashes to the call's `arguments_digest`. They are `None` when they can't
  be trusted to be what the tool ran with: redacted because they held a
  registered secret, changed by approval or targeting, or unavailable. They can
  still hold private data, so use them to find the effect and never log or
  return them.
- `dispatched_at` is when the runtime's clock marked the call as started, just
  before the tool ran, or `None` when the record doesn't carry it, as records
  written before 0.26 don't. The downstream system stamps the effect with its own clock, which may be
  behind ours, so an effect can carry an earlier time than `dispatched_at`.
  Read from it first, but don't treat it as a cut-off unless the downstream
  system bounds its clock's difference from yours.

A reconciler that gets `None` for either falls back to a lookup that doesn't
need it.

A reconciler never guesses. It answers `completed` only with positive evidence
tied to the call, and leaves the call unknown (`not_found`, `conflict` or
`unsupported`) whenever the system can't prove it either way.
A person who recovers a call from the inbox can send a pointer to the effect, which
reaches the reconciler as a `source="operator"` receipt. Check every receipt against
the downstream system before answering `completed`: a reconciler that accepts a
receipt as given lets a person's word settle the call.

The `slack_post_message` tool that `cayu.connectors.slack.tools(include_writes=True)`
returns carries one. Each post holds
Slack message metadata with a digest of the call's idempotency key (never the
key). When the context's `arguments` name the channel by its ID, a lookup reads
only that channel's history, or with `thread_ts` only that thread's replies:
first from `dispatched_at` on (Slack's `oldest`), then the part before it
(`latest`), since Slack states no bound on how far its clock, which stamps a
message's `ts`, may be from ours. Without them, or for a channel given by name
(which a rename can point at another channel), it reads every public channel
the app is a member of, all of each one's history and every thread in it the
app replied in. Either way it reads a page at a time until Slack has no more,
and settles the call as completed with the message it finds.
It waits out each Slack rate limit (`Retry-After`) that ends within its wait,
which is the longest `ToolEffectReconcilerSpec.timeout_seconds` allows. A
receipt whose `structured` names `channel`, `ts` and `thread_ts` (null for a
top-level message) is checked by reading that message, and is a `conflict` when
it isn't the call's. Slack can't prove a message was never posted, so a lookup
that read everything and found nothing leaves the call unknown (`not_found`). A
lookup or receipt check that can't read everything (a channel or thread Slack
refuses, a rate limit past its wait) raises `SlackLookupIncomplete` naming what
it couldn't read and why; the call stays unknown, and a later lookup or a
receipt can settle it. When the runtime's wait itself runs out, the caller gets
`ToolEffectReconciliationTimeout` and the lookup stops at its next Slack call.

The `email_send` tool that `cayu.connectors.email.tools(include_writes=True)`
returns carries one too. The email service
records a send under its key, a digest of the call's idempotency key, before it
hands the message over, so a lookup asks for that key alone and needs neither
`arguments` nor `dispatched_at`. It answers `completed` when the service says
the message was sent. A message in any other state, or none under the key,
leaves the call unknown (`not_found`) and is `retryable`: a send still on its
way can be recorded after the lookup. A receipt whose `structured` names the message's `id` is
checked the same way, and is a `conflict` when that isn't the message under the
key.

The `github_comment` tool that `cayu.connectors.github.tools(include_writes=True)`
returns carries one too. Each comment
ends with a hidden marker (`call_marker`) holding a digest of the call's
idempotency key. A lookup reads the comments of each repository the toolkit was
given (`repositories`), a page of each in turn, newest first, until GitHub has
no more, and settles the call as completed with a comment that ends with the
marker and was written by the login the tool writes as. Given no
`repositories`, it can't list where the tool may have commented, so a lookup
answers `unsupported`. A receipt whose `structured` names `repository`,
`number` and `id` is checked by reading that comment, and is a `conflict` when
it isn't the call's. A lookup that finds nothing is `not_found`, and a GitHub
failure on the way is raised; either way the call stays unknown. A lookup
still reading when the runtime's wait ends stops there and raises
`CommentLookupIncomplete`.

The toolkit's other writes leave nothing that names the call, so their
reconcilers read the state the context's `arguments` name, and a lookup without
them is `unsupported`. `github_merge_pull` is `completed` when the pull request
is merged by the tool's login at the call's `head_sha`, and a `conflict` when
someone else merged it or it merged at another head. `github_update_branch` is
`completed` when the head has a merge commit by the tool's login whose first
parent is the call's `head_sha`; while the head is still `head_sha` it is
`not_found` and `retryable`, since GitHub merges the base in after accepting.
`github_rerun_failed_jobs` is `completed` when an attempt of the run was
started by the tool's login at or after `dispatched_at`, and `unsupported`
without it, as for a call recorded before 0.26. GitHub refuses to rerun a run that hasn't finished, so an earlier
rerun by the same login could pass for this call's only if GitHub's clock ran
ahead of ours by that earlier attempt's whole run. A receipt repeating the
tool's answer is checked against the same state, and is a `conflict` when the
state doesn't bear it out. A lookup still reading when the runtime's wait ends
raises `WriteLookupIncomplete`.

The `snowflake_execute` tool that `cayu.connectors.snowflake.tools(include_writes=True)`
returns appends a marker naming
its call (`call_tag`, a digest of the idempotency key) to the query tag the
statement would have had (the user's or the account's `QUERY_TAG`, which it
reads first), and sets it for that request only. Snowflake takes a tag of at
most 2,000 characters; when the user's tag leaves no room, the statement runs
with that tag unchanged, and a lookup is `unsupported`. A lookup reads the
connection user's `INFORMATION_SCHEMA.QUERY_HISTORY` for the earliest-started
statement whose tag ends with the marker (a procedure's own statements carry its
tag and start after it): first among those that ended from `dispatched_at` on or are
still running, then those before it, since Snowflake states no bound on its
clock's difference from ours. Each read covers at most the 10,000 statements
Snowflake's `RESULT_LIMIT` allows, and one that reaches it without a match
raises `StatementLookupIncomplete`, as does a read Snowflake refuses; the
history keeps 7 days. A statement that succeeded settles the call `completed`;
one that failed settles it `failed` with a `partial` observation, since a
procedure may have committed part of its work; one still running is
`not_found` and `retryable`. A receipt naming a `statement_handle` is checked
against the statement the marker finds.

### Let a person attest a call

Some external effects have no system to ask: a call to a partner who confirms by
phone, a device with no read API. A person's word alone never settles such a
call. To let it, register `operator_attested_reconciler` for that tool; it is off
unless you do:

```python
from cayu.runtime import operator_attested_reconciler

app.register_agent(
    spec,
    tools=[book_courier],
    tool_effect_reconcilers={
        "book_courier": operator_attested_reconciler(
            receipt_schema="acme.courier.booking",
            result_schema={
                "type": "object",
                "properties": {"booking_ref": {"type": "string"}},
                "required": ["booking_ref"],
                "additionalProperties": False,
            },
        )
    },
)
```

The person who recovers the call (`cayu inbox recover`, or the inbox's `recover`
decision) names its result in `structured`, which must match `result_schema`, and
the call settles `completed` with that result. The receipt keeps
`source: "operator"`, and the call's terminal event names the person and their
reason (`resolved_by`, `reason`), so the audit says a person attested it. It does
no lookups and accepts only operator receipts. A call binds its reconciler when it
is dispatched, so registering it covers later calls, not ones already unknown.

## Inspect a receipt-reconciliation target

For an external call interrupted while resolving a user-input pause, include the
original `UserInputResponse` as `ToolEffectReconciliationRequest.user_input_response`.
The runtime compares the answer and continuation digests with the retained pause
authority before admitting recovery. Re-supply the same answer, structured data,
artifacts, metadata, actor, and review reference; a receipt does not authorize a
different answer. The response's session and task identities must match the receipt
request. Ordinary and approval-owned calls do not accept this field. Continuation
retains the paused invocation's frozen configuration; an explicit receipt
`max_steps` must agree with it. The existing user-input closure receipt proves
consumption, so identical reconciliation replay does not run the model again.


Incomplete-session recovery can report `pending_tool_effect`. It retains the
unknown call and finishes any pending session interruption without invoking the
tool or receipt validator. Inspect that call and submit an explicit receipt or
lookup request to continue; this recovery action is not a completed tool result.

If the application will never continue the session, `CayuApp.abandon_session`
ends it instead. The effect record stays `outcome_unknown` and the call is never
dispatched again; the round is retained as evidence but leaves resumable work.
The session fails with `error_type: "SessionAbandoned"`, its `session.failed`
payload lists the unknown calls under `tool_effect_outcome_unknown`, and
recovery finalizes its environment binding. The result reports
`abandoned_tool_effect`. Abandonment is permanent: resuming the session raises
`SessionStatusConflict`, while a fork of it starts without the abandonment.
It is the subclass `SessionClosedConflict`: another conflict may pass, this one never does.
Abandonment does not reconcile the downstream system: check it with the
call's idempotency key if the effect may have happened.

After receipt selection, an abandoned reconciliation stream still needs its
explicit continuation. For ordinary tool rounds, recovery plans report
`tool_effect_continuation_required`
and do not offer generic repair or manual outcome replacement for that pending
round. Incomplete-session recovery retains the selected receipt and pending round;
replay the original reconciliation request to continue without revalidating the
receipt or executing the tool again.

For an existing external call, `CayuApp.inspect_tool_effect` supplies the exact
identity and version fields needed by `ToolEffectReconciliationRequest`. Use the
round and call identifiers from public runtime events:

```python
from cayu.runtime import ToolEffectReconciliationRequest

target = await app.inspect_tool_effect(
    session_id,
    tool_round_id=tool_event.payload["tool_round_id"],
    tool_call_id=tool_event.payload["tool_call_id"],
)
request = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
async for event in app.reconcile_tool_effect(request):
    handle_event(event)
```

Inspection requires a public-authority alias codec shared by the app and store.
The memory store supplies an ephemeral keyring by default. Persistent deployments
must configure their store's keyring and keep it available across reconstruction;
inspection fails read-only when no codec is available.
The target uses field- and session-scoped aliases for the private idempotency key
and session incarnation. These are public references, not downstream keys to send
to an external system. A registered lookup receives the original stable key.

Inspection is read-only: it does not claim the session, invoke a reconciler,
reconnect an environment, or authorize execution. It can describe an already
terminal call, but only an eligible unresolved call may receive a new settlement.
Its versions may become stale; submission checks them rather than refreshing them.
Keep the original request for exact replay after acknowledgement loss. A newly
inspected target is not a replacement for that original request.

Once durable consumption is proven, exact replay returns the selected terminal
event without renewing task execution authority, even if continuation completed
the linked task. The original worker and handoff identities remain part of request
equality; changing them is a conflict, not a new authorization. Any recovery that
still requires execution retains the normal live task-authority checks.

For supplied receipts, request and receipt identity fields must use matching
representations. Resolving an alias does not authenticate external evidence:
the registered application validator must still verify the receipt. Never treat
a raw third-party response or an operator assertion as a validated receipt.

The selected `tool.call.completed` or `tool.call.failed` event includes a
versioned `receipt_evidence` envelope: receipt/schema identities, outcome, source,
observation time, content digest, and the registered integrity/resource fields.
The digest identifies the validated, redacted receipt stored by Cayu, not the raw
third-party response. This envelope is audit evidence, not an authorization token
or a replacement for application receipt validation. It is committed atomically
with the receipt-bound terminal outcome and retained on exact replay.

`ToolEffectReceipt.artifacts` preserves the original tool-result attachment
references through settlement and continuation. An image-only result can use
an empty `message`. The registered application validator must verify attachment
ownership and content evidence along with the exact call; adding a reference
does not authenticate it or grant artifact access. Attachment JSON is bounded
to 64 KiB within the receipt's overall 96 KiB limit. Empty attachment lists
preserve the content identity of existing receipts and reconciliation requests.

`tool.effect.reconciliation.started` is versioned attempt evidence, emitted after
exact request preflight and before application reconciliation. It records the
logical call, dispatch identity, intent/request hashes, expected versions, and
lookup mode, not the supplied receipt. It is neither receipt authentication nor
proof of an external mutation. Replaying an already selected reconciliation does
not emit another start; a new explicit attempt after interruption can do so.
The SDK stream yields this event before entering the reconciliation callback.
Closing the stream at that point leaves the effect unresolved without invoking
the callback; a later attempt still requires an explicit reconciliation request.
Admission stores the start event and its bounded attempt identity atomically in
the existing effect record, advancing that record's revision. Cancellation,
timeout, or stream closure does not erase this admission evidence. Inspect the
current target before making a new explicit request after an interrupted attempt.
An older observation cannot regain replay authority once a newer request has
been admitted.

If a new request or a native terminal outcome supersedes an admitted attempt,
that successor transaction also commits `tool.effect.reconciliation.conflict`
with `kind=reconciliation_superseded`. This event identifies the losing attempt
and successor using bounded digests; it does not assert that the old callback
returned or validated a receipt. The audit therefore does not depend on the old
caller remaining alive. Selecting an observation or receipt for the admitted
request itself consumes admission without creating a supersession conflict.

`tool.effect.receipt.validated` contains the bounded receipt evidence envelope,
without the result body or raw external response. Cayu commits it atomically with
the receipt-bound terminal result, then yields it before the terminal event.
Closing the stream at this validation event preserves the selected receipt and
resource versions. Resubmitting the exact original request resumes from that
selection without invoking the validator or protected tool again.

An application validator's `conflict` outcome emits a version1
`tool.effect.reconciliation.conflict` event with `kind=validator_rejected`.
It is committed with the unresolved observation, not a terminal tool result.
The effect stays `outcome_unknown`, retaining accepted partial resource evidence.
Exact request replay returns that observation and raises `ToolEffectConflict`
without another validator call. `not_found` and `unsupported` instead use
`tool.effect.reconciliation.observed` and also leave the effect unresolved.

## Native durable recovery evidence

Tools with an existing operation journal can implement the narrow
`DurableToolRecovery.reconcile_durable_tool_call` extension from
`cayu.tools.base`. It returns `DurableToolRecoveryEvidence` or `None`, not a
bare `ToolResult`. The evidence pairs a diagnostic result with one explicit
disposition:

- `confirmed`: the journal owner validated the complete call identity and has
  positive terminal evidence. Ordinary session recovery can select that result
  atomically with the external-effect record without calling the tool again.
- `not_started`: validated preparation evidence proves this journal's dispatch
  did not start. This is not a generic retry authorization.
- `unresolved`: evidence is incomplete, invalid, conflicting, or ambiguous.
  Its diagnostic result must not be interpreted as a terminal external outcome.

`None` means there is no usable journal evidence; it does not prove the effect
was absent. For an unresolved `EXTERNAL` call, only `confirmed` native evidence
may select a terminal result. The other dispositions retain the unresolved
call. Existing `NONE` and `IDEMPOTENT` recovery still use their diagnostic
result semantics. A caller-supplied result with identical text does not become
trusted journal evidence.

The registered journal implementation owns identity validation and disposition.
Recovery provides bounded observation and fenced journal settlement authority;
the extension must not dispatch the protected mutation. A stored state label
alone is insufficient when its result still describes an ambiguous operation.

Keep the retained allocation and journal available to this owner until the
selected result and required cleanup are durably settled. Deleting a Docker
guest before reconciliation can remove the only terminal receipt or workspace
that a fresh process can reconnect. Physical absence alone proves neither the
tool outcome nor native session/task settlement.

Manual `ToolRoundRecoveryRequest` is a continuation entrance, not a generic
observation-only cleanup API. Omitted controls restore the recorded invocation;
an explicit lower `max_steps` can still conflict with its exact finalization
profile. After the round is settled, model execution may continue. Use the
registered plan's supported failure/interruption disposition when no further
execution is authorized, and retain unresolved ownership if that disposition
cannot settle the effect. Do not weaken profile validation to make cleanup run.

## Check a `NONE` declaration before deployment

`verify_tool_effect(...)` is an explicit deployment-readiness test seam. It
invokes one registered tool against a bounded temporary Cayu workspace, then
reports the declared effect and any created, updated, or deleted paths:

```python
from cayu.testing.base import ToolEffectVerificationStatus, verify_tool_effect

evidence = await verify_tool_effect(
    app,
    agent_name="reporter",
    tool_name="calculate_report_total",
    arguments={"source": "input.json"},
    workspace_files={"input.json": b'{"total": 42}'},
    unobserved_systems=("reporting_database",),
)
assert evidence.status is ToolEffectVerificationStatus.CONSISTENT
```

For `NONE`, an unchanged workspace is `consistent`; any observed create,
update, or delete is a `mismatch`. This is scoped evidence, not proof that the
tool is universally pure. This first observer compares regular-file paths and
content only. Empty directories, symlinks, other non-regular entries,
permissions, timestamps, and filesystem metadata are outside its mutation
evidence, although every traversed entry counts toward the observation limit.
The result always names systems outside the boundary, including network
services, databases outside the workspace, artifact stores, runner execution,
process state, and host paths outside the temporary workspace. Add
application-specific systems through `unobserved_systems`.

The verifier supplies no runner, artifact store, vault, proxy, or knowledge
store and runs the tool directly without policy, approvals, hooks, events, or
the model loop. It rejects `ProcessIsolatedTool`; those tools must enter through
Cayu's runtime-owned process boundary so their hard deadline, containment, and
recovery contracts remain active. Build a fresh application with controlled
adapters for this test: the current Python process is not a security sandbox,
and tool-instance state is not observed. One cooperative asyncio deadline
covers workspace seeding, tool execution, both snapshots, and cleanup checks.
If it expires, the helper raises `TimeoutError` and returns no verdict because
observation did not complete. A tool or filesystem operation that blocks the
event loop can delay that failure; enforcing a hard wall-clock stop requires a
killable process boundary. Snapshots stop at configured traversed-entry and
regular-file caps, and bound per-file and total content bytes. Deadline and
observation-limit failures therefore fail closed.

`IDEMPOTENT` and `EXTERNAL` declarations require the explicit
`allow_effectful_execution=True` opt-in. They execute once and return `observed`,
which records workspace changes but does not claim replay safety. Use a
domain-specific test for the downstream idempotency or reconciliation contract.
`cayu check` remains structural and never invokes this verifier or application
tools.

## Fetch public pages with `WebFetchTool`

The public HTTP read in the table above ships as a tool. Register
`WebFetchTool` (`web_fetch`, effect `NONE`) instead of writing a fetch tool:

```python
from cayu import AgentSpec
from cayu.tools import WebFetchTool

app.register_agent(AgentSpec(name="researcher", model="your-model"), tools=[WebFetchTool()])
```

It does the address admission a hand-written `httpx` tool usually skips. It
takes only `https` URLs, resolves the host and refuses the fetch
(`destination_denied`) when an answer is not a globally reachable address
(loopback, private, link-local and the like), connects to the address it
checked instead of resolving again, and checks every redirect the same way, up
to `max_redirects` (`redirect_denied` past that). It bounds the response
(`max_response_bytes`), the text it returns (`max_content_bytes`) and the time
(`timeout_seconds`), and returns plain text with the page's title and the
redirects it followed. Fetched content is marked untrusted. Failures are results
with a stable `error` code, such as `invalid_url`, `dns_failure` or `timeout`,
that the model can act on.

The text doesn't say where a page's links go. When the model has to follow them, pass
`WebFetchTool(links=True)`: each link of an HTML page is numbered in the text, and the
numbers' addresses are listed after it, in the form the tool takes. The list shares
`max_content_bytes` with the text. The page chose those addresses, so they are untrusted
too; to decide which sites may be read, use a tool policy on the call's `url`.

When the fetch must not run in the Cayu process,
`WebBridge` (`cayu.tools`) builds the same `web_fetch` over a sandboxed browser
or a hosted adapter; see
`cayu guide docs/web-fetch`.

Do not write a second fetch tool beside it; one without admission lets a model
read the deployment's own network.

When your own code fetches public pages (a scheduled scan or a package index),
give your HTTPX client `cayu.egress.PublicHttpTransport`. For a site audit that
records every hop's status, headers, redirect target, body hash and why a chain
ended, use `fetch_hops` from `cayu.egress`, which runs over
`PublicHttpTransport` by default. `PublicHttpTransport` makes the same address
check part of opening each connection and leaves statuses, types and bodies to
you; pass the response body to `web_page_text` from `cayu.tools` to get the same
plain text `WebFetchTool` extracts, without a default byte bound or the tool's
`<untrusted_web_content>` lines. See `cayu guide references#public-pages` and
`cayu guide docs/web-fetch#an-applications-own-requests`.

```python
import httpx

from cayu.egress import PublicHttpTransport
from cayu.tools import WebPageText, web_page_text


async def fetch_page_text(url: str) -> WebPageText:
    async with httpx.AsyncClient(transport=PublicHttpTransport()) as client:
        response = await client.get(url)
    return await web_page_text(
        response.content,
        content_type=response.headers.get("content-type"),
        url=str(response.url),
    )
```

The returned text is untrusted: the page's author wrote it. Before putting it
into a prompt, mark it as untrusted; a tool that returns it sets
`untrusted_content_source = True`. See `cayu guide outside-text`.

## Keep a tool's result inside its bound

A tool's result is stored whole in its terminal event, so a result larger than
the tool's `max_terminal_payload_bytes` fails the call (`tool_output_too_large`).
Read the bound the runtime enforces instead of copying a number:

```python
from cayu.tools import fit_items, terminal_payload_limit


def order_lines(ctx, spec, orders):
    # The runtime sets the bound; a direct call in a test has none, so compute the same value.
    bound = ctx.max_terminal_payload_bytes or terminal_payload_limit(spec.max_terminal_payload_bytes)
    lines = [f"{order['id']}: {order['status']}" for order in orders]
    return fit_items(lines, max_bytes=bound, header="Orders:\n")
```

`terminal_payload_limit(declared)` returns the largest result a tool declaring
`declared` may return: the declaration as the runtime enforces it, never more
than the durable record allows. Inside a run, `ctx.max_terminal_payload_bytes`
holds the same value. `fit_items` keeps the longest leading run of whole items
that fits, says how many it left out, and adds `items_omitted` to `structured`;
`tool_result_payload_bytes(result)` measures a result the way the runtime does.
Do not truncate results by a character count of your own.

Declare the largest result the tool really returns. When that is as large as Cayu
stores, such as a file read from a repository, declare it by name:

```python
from cayu import Tool, ToolEffect, ToolSpec
from cayu.tools import MAX_TOOL_TERMINAL_PAYLOAD_BYTES


class ReadSourceFile(Tool):
    spec = ToolSpec(
        name="read_source_file",
        description="Read one file from the repository.",
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
    )
```

Every call then reserves exactly what a tool without a declaration reserves, so
naming the maximum only to silence the registration warning gains nothing: rounds
wait for capacity as before.

## Keep other controls separate

`ToolEffect` does not authorize execution. Authorization and approval belong in
tool, command, and network policy. Billing, budgets, quotas, and rate limits are
cost-governance controls. Taint tracks information flow. Events and telemetry
provide observability and audit evidence.
To make changes wait for a person once outside text was read, see `cayu guide outside-text`.

A `NONE` tool can still be expensive, sensitive, denied by policy, or heavily
audited. An `IDEMPOTENT` tool is not automatically authorized. Classify replay
semantics here, then configure those orthogonal controls explicitly.

## The current time

A model knows no date of its own. `current_time` tells it the time in UTC and in
the Agent's timezone, when it asks. Projects from `cayu new` register it; anywhere
else, `current_time_tool(app)` declares the `app.timezone` managed setting and
returns the tool:

```python
from cayu import AgentSpec, CayuApp
from cayu.tools import current_time_tool


def build(clock=None) -> CayuApp:
    app = CayuApp(clock=clock)
    app.register_agent(
        AgentSpec(name="assistant", model="your-model"),
        tools=[current_time_tool(app, timezone="America/New_York")],
    )
    return app
```

Call it once per application and share the tool between agents.
`CurrentTimeTool(timezone=...)` fixes the zone without a setting. The host's zone
is never used. Do not put the date in a prompt: it changes every request, which
defeats prompt caching, and goes stale in a session that pauses for days.

In your own tool, read the time with `ctx.now()` rather than `datetime.now()`. It
is the application's clock, so an eval or a test that builds the application with
`CayuApp(clock=...)` gets the same answer on every run.
