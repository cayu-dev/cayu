# Human-attention notifications

Use this integration when a person must answer a question, approve a tool, or
reconcile a manual-recovery gate after leaving the live stream. Runtime owns the
pending execution state and validates resolution. Your application owns recipient
scope, channel credentials, durable delivery, reminders, and routing. The agent
only calls `ask_user` or encounters its configured approval/recovery gate; it does
not call a separate notification tool.

The runnable, credential-free companion is
[`examples/human_attention/`](https://github.com/cayu-dev/cayu/tree/main/examples/human_attention/).
It uses SQLite for Runtime state and a separate SQLite database as a durable test
destination. Replace that destination with a service that durably commits before
acknowledging. Keep vendor adapters outside Runtime core. The broader operational
lifecycle remains `cayu guide durable-operations`.

## Supported entry points

```python
from cayu.runtime import HumanAttentionRequest
from cayu.sessions import PendingActionQuery

page = await app.session_store.query_pending_actions(
    PendingActionQuery(limit=100)
)
for action in page.actions:
    notification = HumanAttentionRequest.from_pending_action(action)
    if notification is None:
        # A delegated parent is navigation only. Inspect its child within your
        # authorized scope. A legacy/custom row without incarnation is unavailable.
        continue
    current = await app.get_human_attention_state(notification.reference)
    if current.state == "active":
        await destination.accept(notification)  # return only after durable commit
```

`destination` is application-owned. The example's `Inbox.accept` makes one atomic,
unique insert, and `DurableAttentionSink.emit` commits event hints before returning.
`get_human_attention_state` is a read-only SDK surface that returns bounded state
and reason fields; it never claims delivery, retries tools, answers, or grants an
approval. Direct SDK callers must authorize access to the referenced session.

These are supported discovery contracts:

| Entry point | Contract |
| --- | --- |
| `SessionStore.query_pending_actions(PendingActionQuery(...))` | Bounded authoritative current actions, issues, and pagination |
| `PendingActionRecord.attention_id` | Stable logical attention identity, or null when no safe actionable identity exists |
| `PendingActionSession.instance_id` | Session incarnation, read in the same store snapshot as the action |
| `HumanAttentionRequest.from_pending_action(action)` | Fixed content-free summary plus exact SDK correlation reference |
| `CayuApp.get_human_attention_state(reference)` | Current action or positive terminal evidence; absence alone is unavailable |
| Protected `GET /api/human-attention/{attention_id}` | The same state and reason over the optional server, for a reference a receiver already holds |
| `EventSink.emit(event)` | At-least-once refresh hint delivery, acknowledged only after durable destination acceptance |
| `CayuApp.recover_persisted_event_side_effects(limit=...)` | Bounded recovery of committed event fan-out |

The optional server's protected `GET /api/pending-actions` includes `attention_id`
and the existing public resolution/navigation references. HTTP clients use those
public `input_id`, `approval_id`, `round_id`, and `tool_call_id` fields with the
corresponding protected resolver. They must not decode public event IDs into
execution authority. SDK `HumanAttentionReference` values belong inside the
trusted consumer/resolver boundary; HTTP responses use the server's normal
public-ID projection instead. Do not reconstruct an SDK reference from arbitrary
callback data or a public event payload.

### Read settled state over HTTP

A receiver that was handed a reference, for example through the handoff below, can
check its exact state through the Agent's own protected server instead of running
code in the Agent:

```http
GET /api/human-attention/{attention_id}?session_id=...&session_instance_id=...&kind=user_input&action_id=...&source_sequence=12
```

Pass the reference fields as query parameters, with `round_id` and `tool_call_id`
when the reference has them. `session_id` may also be the server's public session
alias. The route calls `get_human_attention_state` and returns its result as is:

```json
{"attention_id": "attention_...", "state": "resolved", "observed_at": "...", "reason": "durable_closure"}
```

The response never carries question text, choices, tool arguments, receipts or
exception text, and is sent with `Cache-Control: private, no-store`. The route uses
the server's configured authentication like `/api/pending-actions`. When the
authenticated identity has a verified tenant, only sessions whose invocation origin
has that same tenant are visible. An unknown session, an unresolvable alias, a
reference whose `attention_id` does not match its fields, and another tenant's
session all return the same `unavailable` / `session_unavailable` answer, so the
route does not reveal whether an identity exists. Without a tenant on the
authenticated identity it remains an operator read, like the rest of the mounted
surface. It is a read and never answers, approves or resumes anything.

## One underlying action

Deduplicate within a configured Runtime-store namespace by `attention_id`, not by
the display row `id`, event sequence, question text, or session ID alone. The
attention ID binds session ID, durable session incarnation, kind, and exact pause
identity. Manual recovery also binds its round/call identity. Deleting and creating
a session with the same name creates a different attention ID. Store namespaces
are deployment-owned: never collapse unrelated Runtime databases into one dedup
namespace, and keep identity keying stable across consumers/restarts.

For user input, both committed `session.awaiting_user_input` and
`session.interrupted` prompt refresh. The first can arrive before the interrupted
boundary is discoverable; the latter is the durable paused boundary. Both lead to
one attention ID. A missed early observation is repaired by later hints and
periodic queries, not by manufacturing an action from the event.

A `delegated_action` row represents a parent waiting on a child. It has no
attention ID and does not duplicate child question/approval content. Follow
`delegated_action.child_session_id` within authorized scope, query that child's
current pending action, and use the child's attention ID and exact resolver.
Nested delegation follows the same rule. An all-session authorized consumer will
discover the child directly. A parent-only enrollment must explicitly include an
authorized child scope or show the navigation request to an operator; it cannot
assume permission to inspect or answer the child.

## Safe notification content

The default summaries are exactly “User input required.”, “Tool approval
required.”, and “Manual recovery required.” The projection contains identities,
not questions, choices, arguments, checkpoints, transcripts, prompts, or arbitrary
exception messages. The demo's inspection output shows only the attention ID,
kind, summary, and notification state.

A pending action has no arguments of the waiting call; `cayu guide long-running` ("Show a
person what they approve") has a queue that shows them.

Keep detailed inspection access-controlled. Use `app.inspect_human_review(...)`
with a configured `HumanReviewPolicy` and verified `HumanReviewContext` when a
human needs permitted question/approval content. Recipient authorization and
policy-controlled disclosure are distinct from sink delivery. Do not copy private
`HumanReviewSource`, quarantined arguments, or generic raw event payloads into a
notification. Known-secret redaction alone cannot establish safe disclosure of
unknown deployment data. Application-owned IDs and links also need appropriate
scope; use the server's public session link projection for external navigation.

## Durable delivery and repair

1. Configure a persistent SessionStore and the same destination sink in every
   producer/recovery process. The durable handoff protects configured fan-out
   after commit. An `emit` return means the destination has committed durable
   work, not that a network request was launched or a background coroutine exists.
2. Let the sink enqueue only a bounded refresh hint. The example deduplicates
   immutable callbacks by `(session_id, event_id)` in a deployment-specific inbox.
   Notifications deduplicate separately by `attention_id`. Delivery can repeat
   after acceptance but before acknowledgement; callbacks may arrive out of order.
3. On consumer startup and periodically, enumerate authoritative pending actions.
   The example explicitly enrolls **all current actions**, including those that
   predate consumer enrollment. An application that intentionally excludes older
   work must persist an enrollment boundary and document that policy; filtering
   only future events otherwise silently misses existing pauses.
4. Follow `next_cursor` with unchanged filters. `limit` is bounded at 200.
   `has_more`, `issues`, byte-limit errors, repeated/malformed cursors, store errors,
   or a consumer page budget mean incomplete inspection. Never mark unseen work
   resolved because it was absent from one page. Session updates can move rows
   during pagination; repeat full scans for eventual repair.
5. Recheck `get_human_attention_state(reference)` before dispatching delayed work.
   A late opening event cannot recreate a settled request. The destination keeps
   terminal states monotonic with a conditional update, so a concurrent stale
   consumer cannot reopen one. A state can change immediately after a read; a
   notification is an invitation to inspect, never permission to execute.
6. Reconcile already-enrolled references independently of the global scan. A
   deleted session, a different incarnation, truncated query, store outage, or
   missing retained terminal evidence is `unavailable`, not resolution. Keep the
   notification/evidence and retry later. Do not pretend the canonical store is
   available by treating the notification database as pause authority.

The example caps work per invocation with `max_pages` and leaves event hints
unprocessed after an incomplete scan. Each destination write is independently
committed and idempotent. A consumer crash after a notification insert but before
acknowledgement is safe: another consumer repeats the same logical acceptance.
Notification failure never clears the pending action or rolls back a committed
pause. Polling complements durable fan-out and repairs enrollment or configuration
gaps; it does not grant exactly-once external delivery.

Refresh on approval request/approved/denied/expired events, input awaiting and
interrupted events, `session.delegated_action.updated`, checkpointed/resumed/
completed/failed session events, and completed/blocked/failed tool events. This is
a wake-up set, not a second lifecycle reducer. A `session.resumed` event does not
prove an answer completed; execution may still be uncertain. Do not subscribe to
or emit health changes through the same sink to repair its own failures.

## Ready-made handoff to an HTTP receiver

When the destination is a service reached over HTTP, use
`cayu.human_attention_handoff` instead of writing the consumer above. It is the same
integration, packaged: an `EventSink` plus a bounded reconciler that speak the versioned
`cayu.human-attention-handoff/v1` receiver protocol (`cayu guide docs/runtime-contracts#human-attention-handoff-receiver-protocol`). Any
service can implement the receiver; Runtime names none.

It needs no code. `CayuApp` reads `CAYU_ATTENTION_HANDOFF_URL` and
`CAYU_ATTENTION_HANDOFF_TOKEN` and, when both are set, adds the sink and binds it; the
server preset (`create_server`, `cayu serve`) runs the repair loop for the lifetime of
the server. Cayu Cloud sets both for every Agent it deploys, so every approval,
question and recovery item reaches Cloud. Without them nothing is handed off, so the
same code runs locally.

To change the options, configure it in code:

```python
from cayu.human_attention_handoff import HumanAttentionHandoff

handoff = HumanAttentionHandoff.from_environment(requester_label="customer")
app = CayuApp(session_store=store, human_attention_handoff=handoff)
```

Applications inherit both variables by default. To disable the handoff for a private
application in the same process, pass
`CayuApp(human_attention_handoff=HumanAttentionHandoff(None))`. Runtime does this for its
internal judge, replay, acceptance, benchmark and campaign apps, so their sessions never
reach the receiver. Eval cases the server runs use the deployed application itself, so
Runtime marks every session a trial creates instead (runtime-owned metadata
`cayu:eval_trial`, which callers cannot set). The handoff skips an eval trial, a session
whose metadata sets `cayu:attention_handoff` to `false`, and every session created under
either as a subagent or fork, in both the sink and the repair scan. Runtime copies both
marks onto each subagent and fork when it creates it. Set
`{"cayu:attention_handoff": false}` on a run of your own that nobody should be asked
about. It only quiets the receiver: the paused action still waits for an answer. Leave the variables out of separate evaluation
processes and coding workspaces. Only one of them set is a configuration error for an app
using the environment default.

`app.human_attention_handoff` is the handoff the application owns, or `None`. An
application that puts `handoff.event_sinks()` in `event_sinks` itself (the form before
the handoff was automatic) keeps owning it: it calls `handoff.bind(app)` and runs
`handoff.run()` in its web lifespan or a worker. Configuring it both ways is refused.
Pass `HumanAttentionReceiver(url=..., token=...)` to name a receiver in code.

- The sink synchronizes a session on attention lifecycle events and returns only after
  the receiver answered 2xx, so Runtime's persisted delivery retries anything else.
  Frequent `session.checkpointed` and `tool.call.*` events synchronize only sessions this
  process knows to hold an open request.
- After a transport or 5xx failure the sink fails fast for `failure_backoff_seconds`
  (30 s). A 401, 403 or 409 means the receiver declined; it is logged and not retried.
- `reconcile_once()` scans `query_pending_actions` from the cursor the receiver persisted
  (32 pages of 200 by default), reads the exact state of every request the receiver
  still holds open, and reports the pass. `run()` repeats it at start-up and then every
  `reconcile_interval_seconds` the receiver advertises (300 s by default).
- Verification resumes after the last accepted reference page on the next pass and
  wraps after reaching the end. This cursor is local to the handoff instance; a process
  restart begins verification from the start. Unavailable reads make the affected
  scan or verification phase incomplete.
- Only identities, Runtime's fixed summary, state, reason, agent name and the requester
  reference leave the process. The requester reference is the session label named by
  `requester_label`, set by application code through `RunRequest(labels=...)`; a delegated
  child inherits its nearest ancestor's. Delegated parents are never handed off.
- When the receiver takes them, open notices and pending knowledge proposals are handed
  over too, by their ids and times only: on each repair pass, when a session's run ends,
  and when an until-idle worker returns. A receiver that also takes notice details gets each
  notice's role, agent, link and fields, redacted. Knowledge is listed only when it changed. In a
  process of your own that stops without either, call `await handoff.hand_off_changes()`.
- A receiver that can reach the Agent's protected server can also confirm settlement
  itself with `GET /api/human-attention/{attention_id}` and a reference it was handed
  (see "Read settled state over HTTP"). Treat `unavailable` there the same way: it never
  settles a request.
- Run `run()` in one long-lived process. A second one is harmless because receiver writes
  are idempotent. An SDK-only worker without the server preset passes
  `recover_event_side_effects=True` so the loop also runs bounded event recovery.

## Interpreting state

| State | Evidence and consumer behavior |
| --- | --- |
| `active` | The exact incarnation-bound pending action is currently queryable; inspect again before deciding |
| `resolved` | Exact user-input/approval closure or matching definite manual-recovery evidence (including an operator-confirmed failed outcome); suppress future reminders |
| `cancelled` | Confirmed denied approval, an approval whose session was closed or stopped before anybody decided, or blocked manual recovery; no execution grant is implied |
| `superseded` | Runtime's exact user-input supersession evidence, including an operator interruption; it is not an answer |
| `expired` | Runtime committed approval expiry and closure; the consumer did not invent a deadline |
| `unavailable` | Read failed, incarnation/session changed, query incomplete, or terminal evidence is absent; preserve and retry |

The inspector looks for what ended the pause among at most 100 terminal events and returns
`unavailable` when that bound prevents proof. For an approval it then reads the
decision events between the request and that ending, 100 at a time, up to the
approval's own. If none is there, it reads those before the request, because a
request can pause again after its decision. It does not expose receipt bodies or
source events. User-input closure and supersession use the existing exact durable
receipts/evidence. A committed manual-recovery failure resolves the attention
request even though the tool failed. Synthetic failures marked outcome-unknown or requiring manual
reconciliation remain unavailable. Manual recovery without a matching definite
result remains unknown. No user-input expiry is introduced. Approval expiry still
gates only the first grant: recovery of an approval granted in-window can continue after its
wall-clock expiry. An expired timestamp alone does not let a notification service
cancel authorized recovery; the resolver owns that decision.

## Answer through Runtime

A delivery receipt acknowledges transport only. It cannot resume a session.
After authenticating and authorizing the person, refresh the current action and
use the existing exact-action API. Over HTTP, the optional server's
inbox (`cayu guide docs/inbox`) lists the same
actions with their `attention_id` and settles an approval or question in one
non-streaming call, recording the authenticated person. From a terminal,
`cayu inbox list`, `show`, `approve`, `deny` and `dismiss` use those routes, locally or
for a Cayu Cloud Agent with `--application`; each takes an item id or `--session ID`.

A page of the application's own shows and settles the approval with the
dashboard's Inbox parts (`cayu guide app-ui#use-the-dashboards-inbox-parts`) or
`client.js` (`cayu guide app-ui#show-the-agents-inbox`), as the signed-in person
and with no decision route of its own. `app.resolve_tool_approval(...)` is for a
trusted caller that settles the approval itself.

In code:

- Question: `app.resolve_user_input(UserInputResponse(...))` or
  `POST /api/user-input/resolve`.
- Approval: `app.resolve_tool_approval(ToolApprovalRequest(...))` or
  `POST /api/tool-approvals/resolve`.
- Manual recovery: inspect its gate, obtain the independently verified outcome,
  and use `recover_user_input`, `recover_tool_approval`, or `recover_tool_round`
  with the corresponding typed recovery request. Never blindly retry the tool.

The paused session's execution deadline is separate from the approval's own
expiry, and the inbox and pending actions show it as `execution_deadline`. A
session started in a task handler without its own deadline gets back, when the
person decides, the time it had left when it paused (`waiting_counts: false`).
An explicit deadline keeps running while the person decides; once it has passed,
a settle is refused with `ExecutionDeadlineExceeded` naming the deadline. To
continue the session anyway, settle from code with a new deadline, admitted like
a new run's:

```python
from cayu.deadlines import ExecutionDeadline

app.resolve_tool_approval(ToolApprovalRequest(..., execution_deadline=ExecutionDeadline.after(3600)))
app.resolve_user_input(UserInputResponse(..., execution_deadline=ExecutionDeadline.after(3600)))
```

An approval that was waiting while the application was upgraded keeps the
execution profile its run started with. A Cayu-only upgrade is adopted when the
person decides, unless the application configures an `ExecutionProfilePolicy`.
Any other change needs `profile_adoption` on the request (the inbox answers 409
`profile_changed` without it) and a policy that adopts it; the paused call is
checked against the current tool and policy first. An approval whose agent
gained, lost or redescribed a tool can only be approved by the version that
proposed it. A denial always settles: when the paused round can't continue under
the changed profile, denying ends the session (`session.failed` with
`error_type: "SessionAbandoned"`) after recording `tool.call.approval_denied`, as
long as the session has no environment binding or task of its own. See
`cayu guide diagnostics#execution-profile-mismatch`.

When human review is configured, pass the current review reference; notifications
cannot replace that authorization/content binding. The CLI demo treats its local
operator as trusted. It is not an internet-facing authentication handler.

## Tell a person without pausing a session

Everything above starts from a session paused on a person. When the application
only needs someone to know something (its nightly scan keeps failing, a quota is
nearly used up), raise a notice. It shows in the same inbox, and nothing waits
on it:

```python
from cayu import CayuApp
from cayu.storage.notices_sqlite import SQLiteNoticeStore

app = CayuApp(notice_store=SQLiteNoticeStore("app.db"))


async def nightly_scan_finished(app, error):
    if error is None:
        await app.resolve_notice("nightly-scan")
    else:
        await app.raise_notice(
            "nightly-scan", "Nightly scans are failing", text=str(error).strip() or None)
```

Both calls are idempotent by key. Raising a notice that is open, or that a
person acknowledged, updates its title, text and severity (`info`, `warning` or
`error`) and keeps it one inbox item; raising one that was resolved, or never
raised, opens a new occurrence. Resolving a resolved or unknown notice changes
nothing. A person acknowledges an occurrence from the inbox (`cayu inbox
acknowledge`), which takes it out of the inbox until the application resolves it
and raises it again; `reopen=` with the acknowledged occurrence asks again at
once. Title and text pass through the application's secret redactor first. When
the attention receiver takes notices, the handoff hands it the open ones.
`PostgresNoticeStore` (`cayu.storage.notices_postgres`) shares notices between
workers. See `cayu guide docs/inbox#notices`.

A notice can also say who it is for and what it is about: `role=`, `agent=`, a `link=` to
your own page (`https://...`, or a path such as `/claims/1042`), and `fields=`, a few exact
values (`str`, `int`, `Decimal`, `date`, or `NoticeAmount(amount, currency)`; never a
`float`). `await app.notice_store.list_notices(role="analyst", limit=50)` reads one role's
notices (`cayu inbox list --role analyst --sort due` from a terminal, `role=analyst` over
HTTP), and `sort_notices(notices, "due")` (from `cayu.notices`, like `NoticeAmount`) orders them
by a field. A role is an address, not an access rule: it hides the notice from nobody. Each
raise replaces all four. Update every worker before you use them, because one on an earlier
release leaves the earlier values when it raises the notice again.

A notice can ask a person for an answer while no session waits: pass
`question=NoticeQuestion(choices=("Raise it", "Stop"), answer_by=deadline)` (from
`cayu.notices`), record what they say with `app.answer_notice(key, occurrence, text, by=...)`,
and read `notice.question_state` and `notice.answer` on a later pass. Both arguments of the
question are optional. See
`cayu guide docs/inbox#asking-a-person-a-question`.

The notice store keeps the latest occurrence under your key, with its status
and who acknowledged it. A newer occurrence replaces it, and the older inbox
item reads as `superseded`, so the store is not a history of acknowledgements.
Do not keep an alerts table or a "notified" flag of your own for the current
alert.

## SDK and optional-server recovery

SDK-only deployments must own a scheduled loop that invokes bounded
`recover_persisted_event_side_effects(limit=...)` sweeps, waits between sweeps, and
keeps failures observable. The CLI `consume` command performs one bounded sweep
and one bounded reconciliation invocation. Run it on a deployment-owned schedule.
Respect existing durable retry deadlines; do not spin on failing deliveries.

For the optional server, construct `create_server(app, config=ServerConfig.protected(...))`
with the persistent store and sink. It owns startup and periodic handoff recovery.
Run the consumer independently against the same authorized store. The example's
`server.create_demo_server` factory demonstrates this setup and closes its store
on shutdown. Protected pending-action/resolution routes use the configured auth;
the open liveness route is not an inbox or notification channel.

Recovery stops automatically at dead-letter exhaustion. Inspect bounded delivery
rows with `SessionStore.list_persisted_event_side_effect_deliveries(...)` and fix
the destination before operator reconciliation. On Runtime versions with the
operational-health surface, use `get_persisted_event_side_effect_health()` and the
protected `/api/event-side-effects/health` endpoint for aggregate backlog/retry
pressure; this integration does not require it. Preserve dead-letter evidence and
reconcile external acceptance before any manual repair. Do not delete the session
or rerun providers/tools to clear an alert.

## Runnable proof

From a checkout with development dependencies installed:

```sh
attention_state=$(mktemp -d)
uv run python -m examples.human_attention.app pause "$attention_state"
uv run python -m examples.human_attention.app consume "$attention_state"
uv run python -m examples.human_attention.app inspect "$attention_state"
uv run python -m examples.human_attention.app answer "$attention_state"
uv run python -m examples.human_attention.app consume "$attention_state"
uv run python -m examples.human_attention.app late-hint "$attention_state"
```

Every command is a fresh process. There is one active notification before the
answer and one resolved notification afterward; the late opening hint leaves it
resolved. Use a fresh directory with `pause --kind tool_approval`, then `approve`
or `deny` instead of `answer`, to exercise approval handling.

Fault injection is intentional and limited to this fixture:

- `pause --crash-before-delivery` exits 17 after the pause boundary commits but
  before that sink delivery. A fresh `consume` discovers the pending action even
  while the crashed producer's delivery lease remains live.
- `pause --fail-after-accept` commits the destination hint and loses its
  acknowledgement. The original action remains available.
- `consume --crash-after-accept` exits 18 after the notification insert. Repeating
  `consume` or running concurrent consumers leaves one logical notification.
- `interrupt` supersedes a question through Runtime; the next `consume` records
  `superseded`, not `resolved`.

Focused contract tests and the actual fresh-process proof are separate:

```sh
uv run pytest tests/core/test_human_attention.py tests/core/test_foreground_child_pending_actions.py
uv run pytest tests/examples/test_human_attention_example.py
```
