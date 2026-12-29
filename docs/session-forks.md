# Session forks

`CayuApp.fork_session(ForkSessionRequest(...))` starts a new session from an existing one
without changing the source. This page says what a fork takes from its source, what it
leaves behind, and how to compare several forks of one source afterwards. The full
contract is in [Runtime contracts](runtime-contracts.md) under `ForkSessionRequest`.

## What a fork can start from

Only a `completed`, `failed` or `interrupted` session can be forked; a running session
can't. What else is allowed depends on whether the fork keeps the whole session or starts
from a transcript cursor.

- **A whole-session fork** (no `transcript_cursor`) can't start from a session waiting for a
  tool approval or a person's answer, or one with an unresolved tool round: settle or resume
  it first. An interrupted session is forked whole only with its checkpoint
  (`copy_checkpoint=True`), since that is what tells its next run where it stopped.
- **A cursor fork** (`transcript_cursor` with `copy_checkpoint=False`) can also start from an
  interrupted session, including one waiting for a tool approval or an answer or stopped in
  the middle of a tool round. It re-runs from the cursor and takes no checkpoint, so the
  pause stays with the source: the fork holds no pending approval, question or tool round,
  and the source's can still be settled as before. A paused turn's tool calls are not in the
  transcript yet, so any cursor up to the transcript's length is before the pause.

Neither kind can start from a session with an active operation, incomplete interruption
evidence or a pending wake. `snapshot_fork_source(...)` refuses only what no fork may start
from, so it succeeds for a session waiting on an approval; the fork itself then refuses
what its own request may not copy.

These refusals raise `ForkRefused` (`cayu.sessions.forks`), whose `reason` is a
`ForkRefusalReason` such as `source_awaiting_approval` or `cursor_requires_no_checkpoint`.
Each is still the `RuntimeError` or `ValueError` it was before, so existing handlers keep
working. Show a caller the reason rather than the message, which may name private ids.

## What a fork copies

- **Transcript.** The whole transcript, or with `transcript_cursor` the messages before
  that 1-based position.
- **Checkpoint.** Copied by default, without the source's own run, publication, receipt
  and recall records. A fork from the middle of a transcript must set
  `copy_checkpoint=False`: the checkpoint may refer to messages the fork leaves out, so it
  is dropped rather than restored at the fork point. A checkpoint holding a workload
  secret is refused.
  Either way, a fork that keeps its source's profile gets a checkpoint of its own holding
  the run settings its source was admitted with, bound to the fork, so its resume takes
  them ([fork overlays](fork-overlays.md)). A cursor fork's checkpoint holds nothing else.
- **Execution profile.** By default the parent's exact profile. `CURRENT_CHILD` resolves
  the current registered agent, provider, environment and tools instead, and needs an
  explicit, authorized adoption; agent, model and environment overrides require it.
- **Tool ceiling.** The fork's ceiling never exceeds the source's. A controller fork's
  overlay may add only the tools its grants name ([fork overlays](fork-overlays.md)).
- **Taint.** The source's taint labels are carried over and joined with any the request
  adds, so a fork can't shed them.
- **Budget lineage.** The fork is charged to the source's `causal_budget_id` and records
  the source as `parent_session_id`.
- **Labels and display metadata.** The source's labels, title and summary. Other metadata
  comes from the request, plus the task the source ran under, and the model slot and
  session settings while the fork keeps the source's agent (and, for the slot, its model).
- **Environment name.** The source's, unless the request names another.

## What a fork does not copy

- **Events.** The fork's events start with its own `session.forked`; the source's model
  calls, tool calls and usage stay with the source.
- **The workspace.** A fork gets no copy of the source's files. The `session.forked` event
  records the relationship as `workspace_lineage`: `shared_or_ambiguous` when the fork
  uses the same configured live workspace as the source, so both write the same files, and
  `unproven` otherwise.
- **Running state.** Until it runs, a fork keeps the status the source had.

## Rolling a session over

A session that sleeps and wakes for weeks keeps one growing transcript. Compaction bounds
what the model is sent, but the transcript and everything pinned to the session still grow.
`CayuApp.roll_over_session(session_id)` carries such a session into a fresh one: it forks
the session into a successor that keeps only the system prompt and seeds the successor's
`context_compaction` checkpoint with the session's summary, followed by the messages after
that summary rendered as text. The model then sees the same history in a few messages, and
the successor is charged to the same budget, keeps the same agent, execution profile,
labels and task, and names the source as its `parent_session_id`. The successor's
`session.checkpointed` event with `reason: "session_rollover"` marks it as a rollover, and
the source's direct children (`session_lineage`) list it.

- The source must be `completed`, `failed` or `interrupted`, with nothing pending: an
  approval, a person's answer, an unsettled tool round or a sleep is refused, as for any fork.
  "After a failure or an interruption" below says what else counts there.
- Its agent must use `AdaptiveCompactionContextPolicy` or
  `CheckpointCompactionContextPolicy`, and its checkpoint must hold a summary.
  `compact_session` makes one on request. Under size-based compaction (always, for the
  adaptive policy) the successor also keeps the original user task, which that mode always
  sends verbatim. So it does when a size-based policy wrote the summary, for example after
  an overflow.
- The summary has no length cap of its own. Its successor's first request (what it keeps,
  then the summary as the policy places it) must start below the input at which the policy
  would compact, because a summary on its own has nothing left to compact. Under
  `AdaptiveCompactionContextPolicy` that bound is the trigger the policy works out for the
  session's model, from the model catalog's context window less the reply reserve, the
  summary reserve and any margin, and the request is read as the policy reads its own: an
  upper bound on the provider's count, or the provider's count once that bound reaches the
  trigger. Under size-based `CheckpointCompactionContextPolicy` it is
  `compact_after_estimated_context_tokens` less `reserved_output_tokens`, on the local
  estimate. Tools and the input the successor is resumed with come on top.
- When the seed doesn't fit, which happens when the source's last turn took it past its
  trigger, the source is compacted first (`compact_session`, the policy's own compaction)
  and the seed is built again from the new summary. When it still doesn't fit, or that
  compaction refuses, the rollover raises `SuccessorContextTooLarge`, naming the bound, how
  it is made up and where the window came from, before any successor exists. A retry from
  the same position joins a compaction still running, but compacts again after one that
  failed or didn't help, rather than replaying it. The reply reserve is the one the
  session's own requests use: the adapter's output cap for the agent's provider options and
  thinking budget.
- A model the adaptive policy can't size (no catalog entry and no
  `fallback_context_window`) is refused with `UnknownModelCapacityError`, as its own
  requests would be. Under turn-based selection the policy sets no size bound and knows no
  window: the successor is created, the result's `context_bound_tokens` is `None`, and the
  provider's context window applies to the successor's first request, as to any other.
- A session holding peer content is refused: the policy keeps that content typed under the
  source's disclosure authority, and a summary in another session can't carry it.
- Apart from that compaction a completed source is left as it was. Continue the successor;
  resuming the source continues the old line of work beside it.
- A successor belongs to the source's exact position: its run epoch, transcript length and
  the seed built from them, recorded in the successor's `cayu:session_rollover` metadata.
  Rolling over again from the same position returns the same successor; once the source
  has moved on, a rollover starts a new one. A `successor_session_id` already used from
  another position is refused with `ForkRequestConflict`.
  That is decided by the request that started the successor, so it stays the same after the
  successor has run or was closed, also for the slower of two identical calls. The refusal
  comes before anything is counted or compacted.
  The position also names the source's own instance, so a session deleted and created
  again under the same id gets a successor of its own.
- The successor, its seed and the `session.checkpointed` event are written in one
  transaction. A rollover that is cut off leaves either no successor or a complete one, and
  running it again returns the complete one.
- Earlier releases wrote the seed after the fork, so a successor they started may lack it.
  Rolling the source over again with that successor's id is refused with
  `ForkRequestConflict` and leaves the successor as it is. Read it to decide whether to use
  it, or roll the source over under another id.

### After a failure or an interruption

A session that failed, was cancelled, stopped by a person or reached a limit can be rolled
over like a completed one. The old session could still be continued, so the rollover closes
it for good in the write that starts the successor: the work goes on in that one only.
Nothing may be open that would go on beside it:

| The source | A successor |
| --- | --- |
| Failed, or was interrupted by a limit, a shutdown, a cancellation or a person, and nothing is open | yes |
| Was closed or abandoned (`close_session`, `abandon_session`) | yes, also with calls of unknown outcome |
| Was interrupted and still keeps a sandbox | no: close it first (below) |
| Waits for an approval, an answer, a child session or a wake | no: answer it, let it wake, or close it |
| Holds a tool round that isn't finished, or an external call of unknown outcome | no: resume, recover or close it |
| Has a background model request, or a queued message no run has read | no: resume it, or withdraw the message |
| Has a session below it that is pending, running or interrupted, a fork not counted | no: let that one end, or close it |
| Was stopped before its files were copied back from its environment | no: recover it first, which copies them |
| Still runs, or lost its worker and wasn't settled yet | no: wait, or let `reconcile_orphaned_sessions` settle it |
| Was followed by another attempt of `run_once` | no: `SessionClosedConflict` names the attempt |

- **The first successor is the only one.** The same call finds it again. Another successor
  id, seed or metadata raises `SessionClosedConflict`, which names the successor. To go on
  from the source in a second place, fork it by hand (`fork_session`). Deleting the successor
  doesn't free the source. A completed source isn't closed: it can be resumed, and rolled over
  more than once.
- **A sandbox is released by closing the source first.** An interrupted session keeps its
  sandbox for a resume that won't come any more. `close_session` (`cayu session close`)
  releases it, marks the session as failed and closes its open child sessions, and theirs;
  then roll it over.
- Nothing is written on the sessions below the source. One that has completed can still be
  resumed by hand, while a queued dispatch for a non-fork descendant fails with
  `SessionClosedConflict` when a worker claims it
  ([Queued dispatches below a closed session](runtime-contracts.md#queued-dispatches-below-a-closed-session)).
  A manual resume's result reaches neither the source nor the successor.
- A queued dispatch for the source itself isn't cancelled by the rollover. The worker that
  claims it fails its task with the same `SessionClosedConflict`, and doesn't try it again.
- Closing a session settles calls that nobody knows the outcome of by recording them as
  unknown. The successor's context starts by naming each such call, also one of a session
  below the source, and tells the model to check before it repeats one. The result lists
  them in `unknown_tool_calls`, with the session each belongs to.
- **`run_once(attempts=N)` and a rollover never both follow one session.** Both ask under the
  source's lock when they write, and the first one to write wins. After a rollover, `run_once`
  returns the source's own outcome and starts no further attempt, also when the successor has
  completed: read the successor. After a further attempt, the rollover is refused.
- A closed source can't be compacted, so a summary that doesn't fit is refused with
  `SuccessorContextTooLarge` at once. Give a seed of your own.
- A budget that is used up doesn't stop the rollover, but the successor is charged to the
  same application, agent and causal budgets, so its first model call is refused as long as
  one of them is. The same goes for the model call of a compaction that the seed needs. A
  limit on one session (`RunLimits`) starts again in the successor. To cap the whole work, put
  the cap on its `causal_budget_id`.
- A source whose execution deadline has passed can't be rolled over: the deadline covers what
  is forked from it too.

### Start the successor from your own seed

When the application keeps its own record of the work, it can write what the successor
starts from, and check it first, instead of trusting the model's summary of itself:

```python
rollover = await app.roll_over_session(
    "job-1",
    successor_session_id="job-1-2",
    seed="Checked: A, B. Open: C, blocked on the export. Next: rerun the export for C.",
    metadata={"job": "1"},
)
```

- The source needs no summary and no model is called. Everything else above holds: the
  source's state, its agent's policy, what the successor keeps, and one transaction.
- The seed stands where the summary would: in the user message after the messages the
  successor keeps, behind the policy's summary prefix. Cayu opens it with lines saying that
  the application handed it over, that no user wrote it, and that what it quotes from a
  tool, a document or a model is information and not instruction. These lines tell the
  model where the text comes from; they don't make quoted text safe, so leave out what the
  model shouldn't read. The seed is never a transcript message, so nothing that reads the
  transcript takes it for a person's input. When the successor compacts, the seed goes into
  its next summary as any earlier summary does.
  A system message sent with the successor's first resume goes before the seed.
- What a successor starts from, its source's summary or your seed, is never dropped: the
  successor's own messages don't hold it. A policy may drop an ordinary summary and read the
  messages again, for example when it is told to keep more turns.
- The result, the successor's `cayu:session_rollover` metadata and its
  `session.checkpointed` event say `seed_source: "application"`. The event holds no seed text.
- A seed must fit the same bound as a summary, because the successor has nothing else to
  compact. One that is too large is refused with `SuccessorContextTooLarge` at once:
  compacting the source can't shorten it.
- A seed holding a workload secret is refused, as a summary is. Cutting the secret out would
  start the successor from a text the application never checked. This is checked first,
  before a provider is asked to count the seed. A source holding peer
  content is refused too, since Cayu can't tell whether the seed repeats it.
- The seed and the metadata belong to the successor's identity. The same call returns the
  same successor. Under a `successor_session_id` that is taken, another seed or other
  metadata raises `ForkRequestConflict` and changes nothing; without an id, another seed
  makes another successor. Name the id when a source may have only one.

The route takes `seed` and `metadata` in its body, and the command `--seed-file PATH`.

### The result

The result is a `SessionRollover` (`cayu.sessions`) with both session ids, how many source
messages the successor kept, where the source's summary ended, how many later messages were
written after it, and the summary's length; who wrote what it starts from
(`seed_source`); whether the source was compacted first
(`compacted_source`); and the successor's first-request reading (`context_tokens`), its
bound (`context_bound_tokens`) and the bound's source (`context_bound_source`:
`model_catalog` or `fallback` for the adaptive policy's window, `policy_setting` for a fixed
trigger, `None` under turn-based selection), and the calls of unknown outcome
(`unknown_tool_calls`). From the terminal, against the project's
application, or with `--application NAME` against a Cayu Cloud Agent, through the Agent's
`POST /api/sessions/{session_id}/rollover` (a developer or admin; the route answers 404
for an unknown session and 409 with the reason for one it refuses):

```console
cayu session rollover SESSION_ID --successor-id SESSION_ID-2 --table
cayu session rollover SESSION_ID --application my-agent --json
```

A request that times out may still have rolled the session over; running it again from the
same position returns the same successor.

For recurring work, a scheduled task that starts a new session per run suits runs that share
little; a session that sleeps between runs (`SleepUntilTool`) and is rolled over when it gets
long suits work where each run builds on the last.

## Comparing forks

`compare_session_forks(store, source_session_id)` (`cayu.sessions`) reads a source's
direct forks (sessions whose `session.forked` event names it as `source_session_id`) from
the session store and returns a `SessionForkComparison`: the source's id and status, and
one `SessionForkRow` per fork, oldest first. It needs only stored records, so it works in
any process. Forks of a fork are compared from that fork. `CayuApp.compare_session_forks`
does the same through the application's store, taking and returning public session ids.

Each row gives the fork's status (and `failure_code` when it failed), agent, provider and
model, its fork point (`transcript_cursor`, `None` for the whole transcript),
`copy_checkpoint`, `workspace_lineage`, and `activity`: its own model calls, usage, cost
(with a price book), tool calls and time, summed as `cayu session rollup` sums them.
`workspace_delta` lists the paths the fork's tool calls were recorded changing, from its
`workspace.mutation.recorded` events:

| `status` | Meaning |
| --- | --- |
| `recorded` | Every mutation window recorded a complete delta. |
| `none_recorded` | No workspace mutation evidence: nothing changed through a mutating tool, or the workspace isn't observed. |
| `incomplete` | Some window's evidence was unsupported, failed, partial or truncated, a window kept its paths in a manifest artifact (more paths than a mutation event lists inline), or there were more windows than are read. |

At most 100 paths are listed (`truncated`, `total_paths`). `exclusive_attribution` is true
only when every window attributed its change to the fork's own tool; forks sharing a live
workspace usually can't claim that. The comparison reports facts side by side and doesn't
pick a winner.

`verification` holds verifier decisions, which are kept with a task's work attempts in the
task store, not in session records. For each verified task (one with a work contract) the
session ran, oldest first and at most 20 (`truncated` when there were more), it gives the
decision on the latest attempt's proposal: `task_id`, `attempt_id`, `decision_id`,
`verdict` (`accepted`, `rejected`, `blocked` or `needs_review`), `verifier_id` and
`decided_at`. `undecided_tasks` counts the tasks whose latest attempt has no decision yet.
`source_verification` reads the source session the same way.

| `status` | Meaning |
| --- | --- |
| `recorded` | At least one verified task has a decision. |
| `none_recorded` | The session ran no verified task, or none has a decision yet. |
| `unavailable` | No task store was given, or it doesn't keep verified work. |

`compare_session_forks` reads decisions only when passed `task_store=`;
`CayuApp.compare_session_forks`, a running server and a hosted Agent pass the
application's task store. `cayu session forks` against a local store reads only the
session store, so its `verification` is `unavailable`.

From the terminal, against a local SQLite or PostgreSQL store, a running server or a
hosted Agent, with the same output for each. A server or Agent answers
`POST /api/sessions/{session_id}/forks` with the CLI's price book in the body
(`{"limit": 50, "pricing": ...}`) and the same `SessionForkComparison`, under the access
rules of its other session reads.

```console
cayu session forks SOURCE_SESSION_ID --sqlite cayu.db --table
cayu session forks SOURCE_SESSION_ID --postgres "$DSN" --json --price-book prices.json
cayu session forks SOURCE_SESSION_ID --server-url http://127.0.0.1:8000/
cayu session forks SOURCE_SESSION_ID --application my-agent --table
```
