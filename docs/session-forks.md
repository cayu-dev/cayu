# Session forks

`CayuApp.fork_session(ForkSessionRequest(...))` starts a new session from an existing one
without changing the source. This page says what a fork takes from its source, what it
leaves behind, and how to compare several forks of one source afterwards. The full
contract is in [Runtime contracts](runtime-contracts.md) under `ForkSessionRequest`.

## What a fork can start from

Only a `completed`, `failed` or `interrupted` session can be forked. A running session
can't, and neither can one waiting for a tool approval or a person's answer, or one with an
unresolved tool round: settle or resume it first. An interrupted session can only be forked
with its checkpoint (`copy_checkpoint=True`).

## What a fork copies

- **Transcript.** The whole transcript, or with `transcript_cursor` the messages before
  that 1-based position.
- **Checkpoint.** Copied by default, without the source's own run, publication, receipt
  and recall records. A fork from the middle of a transcript must set
  `copy_checkpoint=False`: the checkpoint may refer to messages the fork leaves out, so it
  is dropped rather than restored at the fork point. A checkpoint holding a workload
  secret is refused.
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
