# The agent's inbox

The inbox is what an agent is waiting on a person for: tool approvals, questions
the agent asked with `ask_user`, recovery items after an interrupted tool call,
notices the application raised for a person to know about, and knowledge proposals
waiting for review. Each item is the agent's own record, so a
decision made in one place is settled everywhere: Cayu Cloud, the agent's own app
and its Developer dashboard (`/cayu/`) all read and settle the same records, and the
settled record names the person who decided.

The optional server serves it next to the rest of the control plane:

| Route | Does |
| --- | --- |
| `GET /api/inbox` | Lists what is waiting: approvals, questions and recovery items, then notices, then knowledge proposals |
| `GET /api/inbox/{item_id}` | Reads one item's current state, wherever it was settled |
| `GET`, `POST /api/inbox/{item_id}/ask` | Reads and continues the caller's side conversation with the agent about one item |
| `POST /api/inbox/{item_id}/settle` | Approves, denies, answers, dismisses, keeps, drops or acknowledges one item as the caller |

`GET /api/contract` advertises the routes under `capabilities.surfaces.inbox`. A
browser app uses them through the served `client.js`; see
[Application UIs](../src/cayu/guides/app-ui.md#show-the-agents-inbox). Every response
is sent with `Cache-Control: private, no-store`.

## Items

An item has an `id`, a `kind` (`approval`, `question`, `recovery`, `notice` or `knowledge`),
`title` and `detail`, `created_at`, and the `decisions` it accepts:

| Kind | Comes from | Decisions |
| --- | --- | --- |
| `approval` | A tool call a `ToolPolicy` sent for approval. `detail` is the policy's `reason`; `tool_name` names the tool; `approval` says what kind of action it is and why it was asked (see [What an approval is for](#what-an-approval-is-for)). | `approve`, `deny` |
| `question` | An `ask_user` call. `question` and `options` hold what the agent asked, and `question_calls` [what goes on with the answer](#what-an-answer-lets-run). | `answer` |
| `recovery` | A tool call whose outcome is unknown after an interruption. `recovery` says what recovering it takes. | `recover`, when the call can be checked or has no effect record (see [Recovering a recovery item](#recovering-a-recovery-item)); `dismiss`, when the session will never continue (see [Dismissing a recovery item](#dismissing-a-recovery-item)) |
| `notice` | A notice the application raised (see [Notices](#notices)). `notice` names its `key`, `occurrence` and `severity` (`info`, `warning` or `error`), and its `role`, `agent`, `link` and `fields` (see [Who a notice is for, and what it is about](#who-a-notice-is-for-and-what-it-is-about)); `title` is the notice's title and `detail` its whole text. One that [asks a question](#asking-a-person-a-question) has it in `question`, its choices in `options` and its deadline in `notice.answer_by`. | `acknowledge`, or `answer` for one that asks a question |
| `knowledge` | A knowledge entry waiting for review. `knowledge` names its `entry_id`, `revision` and `kind`; `title` is the entry's title, or the start of its text when it has none, and `detail` is the start of its text (up to 500 characters). | `keep`, `drop` |

A knowledge entry that [merges other entries](memory-foundation.md#atomic-reviewed-knowledge-maintenance)
says in `detail` what a keep and a drop do. Read on its own (`GET /inbox/{item_id}`), it
also has `knowledge.merges`: every entry it merges, with its whole text, whether a keep
`archives` it or `leaves` it as it is, and whether it `changed` since (then the text is what
it says now, or null when the entry is gone). An entry that someone may not read as it is
now, such as one archived since for a role without full access, is named with `withheld` and
without its text or title, and the merge can still be dropped. `cayu inbox show` and `cayu knowledge show`
print them. If one of them has changed or is gone, only `drop` is offered, and a `keep`
answers 409 with the code `superseded`, merges nothing and closes the item. Someone who may not see one of the
entries, by the application's [access rule](#who-decides-and-who-may) or the review's
access scope, doesn't see the item, and gets 404 for it, also after it was kept or dropped
and for a decision they repeat. A kept merge is then read as the ordinary entry it became.

When a role policy gives you read-and-decide access, recovery items stay visible
but their `decisions` list is empty. Ask someone with full access to recover the
call or end the session. This applies both to the list and to an individual item.

Approvals, questions and recovery items also carry `session_id` (the public session
alias), `agent_name` and `attention_id`, the same human-attention identity that
`GET /api/pending-actions`, supervision events and the
[attention handoff](runtime-contracts.md#human-attention-handoff-receiver-protocol)
use. A delegated parent waiting on its child is not listed; the child's own item is.

A fork controller's fork is never listed or counted, and its items can't be read
or settled here (404, like an unknown id). Its gates wait for the controller
that owns the fork; see
[Gates in a controller's fork](fork-overlays.md#gates-in-a-controllers-fork).

They also carry `execution_deadline`, the paused session's stored execution
deadline, or `null` when it has none. `expires_at` and `source` say when and who
set it; `origin` says how the session got it: `explicit` (the request set
`execution_deadline`), `run_default` (the default for runs started inside a task
handler, from `run_task_worker(execution_timeout_s=...)`) or `enclosing` (an
enclosing `execution_deadline_scope`), and `null` for a session started before
Cayu recorded origins. `waiting_counts` is `false` when settling the item gives
the session back the time it had left when it paused, which is the case for a
top-level session whose deadline is `run_default`. Otherwise the deadline keeps
running while the item waits, and a settle after it passes is refused with 409
`conflict`, naming the deadline's expiry and origin. To continue such a session,
settle it from code with a new deadline, for example
`app.resolve_tool_approval(ToolApprovalRequest(..., execution_deadline=ExecutionDeadline.after(3600)))`.
Once that deadline has passed, an approval's `decisions` is `["deny"]`: denying
still settles it, and ends the session instead of continuing it (see
[Approvals across an upgrade](#approvals-across-an-upgrade); the failure's
`reason` is `"tool_approval_denied_after_deadline"`).
`GET /api/pending-actions` returns the same `execution_deadline` on each action.

An `id` names one exact pause or proposal revision. A new question, or a revised
proposal, is a new item with a new id, so an id never changes meaning under a
reader. It is a locator, not a credential: every read and settle re-derives the item
from durable state.

Text fields are untrusted and already redacted for known secrets; render them as
escaped text. The Runtime does not show a tool's proposed arguments before it runs
the call, so an approval shows the policy's reason, not the arguments. To show a
person more, configure a [human-review policy](human-review.md), which decides what
each reviewer may see.

`GET /api/inbox` accepts `session_id`, `agent_name`, `kind` (`approval`,
`question`, `recovery`, `knowledge`), and `q`. Filters combine with AND.
Session, specialist and kind filters constrain the source query; public-text
search filters each bounded page after access checks and redaction. Knowledge proposals have no session or
specialist identity, so session/specialist filters exclude them. Blank filters
and unknown kinds return 422. A cursor belongs to its filters; changing them
requires starting without a cursor. The browser client's `listInbox` and
`watchInbox` accept these same filters.

`role` lists the notices the application raised for exactly that role, and nothing else,
since only a notice names one. It narrows what the caller may see and never widens it.
When an [inbox access rule](#who-decides-and-who-may) limits the caller, a page of a role's
notices reads on until it has one the caller may see or the list ends, so an empty page
never hints at hidden ones. `GET /api/inbox/counts` takes `role` too, and then counts by
reading the list. A server that takes it advertises the contract's `inbox_role_filter`
surface. One that doesn't would ignore the parameter and answer with everything that waits,
so `client.js` refuses to send it there and the dashboard doesn't offer it. System
diagnostics leave that surface out, because an older `cayu diagnostics system` refuses
surfaces it doesn't know. A person's
[scoped inbox](resource-access.md) holds no notices, so with a `role` it is empty.

`GET /api/inbox/counts` accepts `session_id`, `agent_name` and `q` and returns
`counts` for all four kinds, `total_count`, `complete`, and `unavailable_reason`.
Without `q`, a store that keeps stored counts answers from them: SQLite and
PostgreSQL count approvals, questions and recovery items from the pending-action
flags each checkpoint write stores (`SessionStore.count_pending_actions`), and
pending proposals with one count over the knowledge store. That is one indexed
read whatever the history, but it doesn't rebuild each item, so a waiting
session whose state doesn't decode, or a recovery round whose every call already
finished, counts once where the list reports an issue or nothing until the
session moves on. With `q`, or a store without stored counts, it follows the
same bounded source pages to exhaustion, independently of the list's page size,
deduplicating exact item identities. It never returns a capped subtotal. The
response carries a weak `ETag`; send it back as `If-None-Match` and an
unchanged count answers `304` with no body, so the badge poll every page makes
costs no body while nothing changes. With an inbox access rule, `counts` and `total_count` are null,
`complete` is false and `unavailable_reason` is `access_limited`; no hidden
store totals are exposed. Source issues or conflicting representations of an
item similarly return null counts with `source_incomplete`. Read failures and
cancellation do not publish partial totals. A repeated cursor returns 409.
The queue is live, not a transactional snapshot across sources; refresh after
settling an item. `client.getInboxCounts` reads this endpoint. The read-only
`inbox_queries` capability advertises filters, counts and argument availability.

Approval and recovery items explicitly return `arguments: null` with a reason.
`arguments_unavailable_reason: "no_review_policy"` means the app configured no
human review policy, so it shows no arguments for approvals; configure one such
as `ToolArgumentReview` ([human review](human-review.md)) to show selected
arguments. `"quarantined"` means the app has a policy: the inbox still lists no
arguments, and the policy decides what protected human review shows. Other kinds
return a null reason.
The public API never reconstructs executable arguments from private checkpoints
for display. The separately authorized human-review policy remains the route
for reviewer-specific disclosure; this field does not bypass it.

To say what each approval is about without opening it, read the list with
`review_purpose`, the purpose the policy's reviews are asked for with (`GET /api/app`
answers it as `human_review_purpose`). Each approval then has a `review`, built for the
signed-in caller as `GET /api/sessions/{id}/human-review` builds theirs:

- `text` and `label` are the one line the policy chose for a list (`summary` in
  [human review](human-review.md)); null when it chose none, or when `status` is
  `redacted` or `unavailable`;
- `calls` is how many calls approving covers. The line can be about one of several,
  so say so beside it.

`review` is null for other kinds, for a caller the policy refuses, and without a
verified caller. The list is `private, no-store`: don't log or cache these lines.
Each one costs the reads of one review and calls the policy's `audit` once. A search
(`q`) doesn't match them.

A recovery item's `command_summary`, on a single-item read (`GET /api/inbox/{item_id}`,
`cayu inbox show`) and null in the list, says what the call's runner commands ran,
without their arguments: `programs` (in order, at most eight), one `effect_class`
and `programs_withheld`. Each command records it on `runner.exec.started` before it
runs, so it survives a crash mid-command. The class comes from a fixed table in
Cayu. Names come only from plain commands: `NAME=value` assignments, a program
word, its arguments, `|`, `&&`, `||`, `;`, newlines and plain redirects. Any other
shell syntax (`$`, quotes around the program, `(`, `{`, `#`, `\`, keywords such as
`if` or `eval`, a heredoc, a wrapper such as `sudo` with options) makes the whole
summary `unknown` with no names. A quote makes that command's class `unknown`. Otherwise
the class is `push` if any command publishes (`git push`, `docker push`, `npm
publish`, `twine upload`, `cargo publish`), else `unknown` if any program or
subcommand isn't in the table, or a read-only program has an option that runs or
writes (`find -exec`, `find -delete`), else the widest of `read_only`, `local_write`
(a `>` redirect counts) and `network`. Environment variables set for the command,
inline or by the tool, make a read-only command `unknown`. A program word maps to the
table, or is looked through as a wrapper, only when it is a bare name or a path in
`/usr/bin`, `/bin`, `/usr/local/bin`, `/opt/homebrew/bin`, `/usr/sbin` or `/sbin`;
any other path, such as `script/test` or `./env`, is the workload's own program:
`unknown` and unlisted. A program the
table doesn't list is named only when the round's secrets were all known before it
ran (a static secret scope) and its name passes redaction; otherwise it is withheld
and `programs_withheld` is true. It is null for other kinds, for a tool that doesn't
publish its arguments, and for a call recorded before Cayu kept it. `cayu inbox
show` prints it as `command  sleep, git (push)`, and `cayu session tools` lists each
runner command with its summary, and in `unfinished_runner_commands` each one that
started and never completed.

The list is paged. Follow `next_cursor` until it is `null`, including when a page
has no items. Knowledge proposals come after the session items, starting pages of
their own. Each request scans at most ten knowledge store pages of 200 proposals,
applying the inbox access rule before returning up to `limit` items. The cursor
continues after the last scanned proposal, including hidden proposals, so those
proposals cannot block later permitted ones. Settling or deleting preceding
proposals does not shift this keyset position. The queue is live: a proposal whose
priority or update time changes can move before the position; refresh to see it.
`issues` names sessions too large or invalid to list and reports an incomplete
source scan when the source cannot supply a continuation.

An item's arguments are never part of the list, so long ones don't hide it: a session
whose stored arguments take more than a page reads for several sessions together gets
a page to itself. Follow `next_cursor` until it is `null`, since such a page can hold
one item. Only a session with more than 16 MiB of them is named in `issues` instead.

Paging needs no configuration: `cayu serve`, `create_server`, `mount_cayu` and
`create_router` page every inbox to its end. A caller no
[inbox access rule](#who-decides-and-who-may) limits may see every item, so its
cursor holds a plain keyset position. A caller the rule limits gets pages of its own
session items only: each session page continues after the last item the caller can
see, so a cursor never names other people's sessions, and the store's issues, which
name those sessions, are left out. A page can therefore hold fewer than `limit`
items, or finish a session's items past it. Each request reads at most ten store
pages of `limit` actions; when they hold only items the caller may not see, the page
is empty and its cursor seals the position the scan reached, so the caller keeps
paging to its own items behind them. A limited caller's knowledge cursor is always
sealed, since it can name a hidden proposal. `GET /api/pending-actions` pages a
limited caller the same way: a sealed cursor starts with `sealed_`, and `has_more`
always comes with a cursor.

A sealed cursor is encrypted and authenticated with AES-256-GCM, bound to the
verified subject and tenant and to the listing (the knowledge review scope and
query, and the inbox or pending-action filters), and expires after 15 minutes. Decoding
permits an issuing worker's clock to be up to 60 seconds ahead; it does not extend
the 15-minute expiry measured from the authenticated issuance time. Every page
rechecks current authorization.

The key is `inbox_cursor_key`, an optional 32-byte key passed to `create_server`,
`mount_cayu` or `create_router`; a person's own inbox on `create_resource_router` uses
the same key. Without one, each server generates a key of its
own when it starts, so its sealed cursors stop working when it restarts and don't
work on another worker. When several workers serve an inbox with an access rule,
give them the same key, kept in the install's secret store, so a cursor works on
any of them; keys are specific to one inbox deployment, so don't share them between
applications. With a configured key, restarting preserves unexpired cursors and
rotation invalidates them. Either way, a malformed, expired or wrongly scoped
cursor, or a sealed cursor the key can't open, returns 422; restart the list from
no cursor. `client.watchInbox` does this once within the same refresh, dropping
the pages it read, and stops with the 422 as its error if the restarted listing is
refused too.

The key is a trusted server construction argument, not an HTTP field or a
serialized `ServerConfig` value. The host must load it from its secret source.
For example, a deployment can provision a base64-encoded secret named
`CAYU_INBOX_CURSOR_KEY_B64` and wire it explicitly in its server entry point:

```python
import base64
import os

cursor_key = base64.b64decode(os.environ["CAYU_INBOX_CURSOR_KEY_B64"], validate=True)
server = create_server(
    app,
    config=ServerConfig.protected(auth),
    inbox_access=inbox_access,
    inbox_cursor_key=cursor_key,
)
```

This environment name is an example host convention; Runtime does not read it
automatically. Hosts using `mount_cayu` or `create_router` pass the same decoded
bytes to that function instead. Neither this code nor Runtime prints a key.

### What an approval is for

An approval item's `approval` holds what the Runtime recorded when it paused for the
call, so a person can tell what kind of action they are deciding and whether untrusted
content came before it:

- `tool_effect`: the tool's declared `ToolEffect` (`none`, `idempotent` or `external`).
- `policy`: which policy asked, when the Runtime can tell: `taint_aware` (a
  `TaintAwareToolPolicy` matched the session's taint labels), `mandatory_control` (a
  mandatory control of the tool authorization grants), or `approval_floor` (the tool's
  own `approval_reason`). Another policy leaves it `null`; `detail` still holds its reason.
- `matched_taint_labels`: the labels the tool is protected from that were active, when
  `taint_aware` asked; otherwise empty.
- `taint_sources`: for each matched label, the earliest tool call whose result added it:
  its `tool_name`, the labels it added, and `event_id`, the session event that recorded
  its result (`GET /api/sessions/{id}/events?event_id=...` reads it). `event_id` is `null`
  for an earlier call in the same tool round, which has not run yet. A label the run
  request or the session's metadata seeded has no source. Sources name calls, never
  their content.
- `calls`: every call the decision settles, in the model's order, with the one that asked
  among them. One decision settles the whole tool round: approving runs each `eligible`
  call, and denying runs none. `on_grant` says what approving does with each: `eligible`
  runs, `denied` was refused by the policy, and `withheld` can't run because nothing
  allows it. A withheld call has no `tool_name`, since the model may have made it up.
  When the session's execution profile changed since it paused, the list marks `eligible`
  calls `unchecked` without reading checkpoints or running policies, and opening the item
  re-checks them read-only, marking any call the current profile would refuse `refused`
  (deny so the agent can ask again).
  A call that the policy
  [held](../src/cayu/guides/outside-text.md#hold-the-call-and-let-the-conversation-go-on) isn't
  listed: it has an item of its own, and this decision leaves it alone.
  `reason` is the policy's, public under the same rule as the item's `detail`. Arguments
  and the other calls' effects aren't here; a human review shows the arguments its policy
  selects. The field is absent when the calls can't be read: tell the person that the list
  isn't known, because approving may run more than the call named. A call's name and
  reason are matched by `q`. `GET
  /api/pending-actions` doesn't have it.
  A call whose tool planned runs in other places lists them in `planned_runs`: `tool_name`,
  `place`, whether that run `needs_approval`, and the `reason`. The answer covers them too.
  Their arguments are left out as the call's own are.

These are names the application chose (its tools' declared effects, its taint labels and
tool names), not model or outside text, so they are shown without a human-review policy.
They are still redacted for known secrets like every other text field. A label in
`matched_taint_labels` is matched by `q`. `GET /api/pending-actions` returns the same
record on a tool approval as `approval_context`, with `event_sequence` in place of
`event_id`.

```json
"approval": {
  "tool_effect": "external",
  "policy": "taint_aware",
  "matched_taint_labels": ["web"],
  "taint_sources": [
    {"tool_name": "web_fetch", "event_id": "cayu_event_8", "taint_labels": ["web"]}
  ],
  "calls": [
    {"tool_name": "send_email", "on_grant": "eligible", "reason": "Untrusted content."},
    {"tool_name": "publish_page", "on_grant": "eligible", "reason": null}
  ]
}
```

`cayu inbox list` and `show` print them, and the Developer dashboard's approval card
marks an external effect and each matched label, with the rest under "Why this needs
approval".

### What an answer lets run

A model can call other tools in the step in which it asks a question. They wait with the
question, and the answer lets them go on. A `question` item lists every call of the step in
`question_calls`, in the model's order, with the same fields as an approval's `calls`:
`eligible` runs once the question is answered, `denied` was refused by the policy, and
`withheld` can't run and has no name. The call that asks is one of them, so a list of one
means that nothing else goes on. `reason` is always `null` here, also in `planned_runs`.

A call that the policy
[held](../src/cayu/guides/outside-text.md#hold-the-call-and-let-the-conversation-go-on) isn't
listed: it has an item of its own, and the answer leaves it alone.

None of these calls needs a person's approval: when one does, the step waits for that
approval and not for the question. The field is absent for other kinds, and when the calls
can't be read; tell the person that they aren't known, because answering may run some. A
call's name is matched by `q`, and `GET /api/pending-actions` doesn't have the field.

### The knowledge a waiting call rests on

When the call's environment has a knowledge store, the Runtime freezes with the approval
the kept-knowledge revisions the session was shown before the call (and, for a child
session, what its parents were shown). `GET /api/inbox/{item_id}` on a pending approval
reads that record against the knowledge as it stands now and returns it as
`knowledge_relied_on`; the list never reads it. Each revision has its `entry_id`,
`revision`, `store_id`, how it was shown (`text`, `preview` or `listed`), its `state`
(`current`, `replaced`, `retired`, `not_found`, or `store_unavailable` when its store
isn't here or can't be read), and the reasons of the open flags on it in its store. A
revision that isn't current or is flagged is `in_doubt`. `complete` is `false`, with
`incomplete_because`, when the record may be missing something (a tool read knowledge
without saying what it showed, a lookup named no store or revision, a parent couldn't be
followed) or the read couldn't finish (a store or the notice store couldn't be read, or a
flag names no store and may be another store's). Show that as "may be incomplete".
An empty list says the call used no kept knowledge only when `complete` is `true`.

A revision is read in the store its `store_id` names, among the stores the application
knows: its own, those `ApplicationStores.knowledge_store_for` built, each registered
environment's, and each environment factory's `configured_knowledge_store`. A store a
factory attaches per session isn't known outside that session, so its revisions read
`store_unavailable`. Flags need only the notice store, so a revision whose store isn't
here still carries the flags that name its store.

Seeing an approval doesn't allow seeing its knowledge. A caller with full access whom no
`inbox_access` rule limits gets every revision. Anyone else gets a revision only when the
knowledge routes would show them its entry (an archived one takes full access, and an
entry in another store isn't theirs to read there), and a flag only when the rule also
lets them see its notice. The scoped inbox (`(await app.access(subject)).inbox`) shows its
people no knowledge. When something is held back, `withheld` is `true`, `complete` is
`false` and `incomplete_because` has `withheld`; nothing says which entry, store or flag
it was, how many, or whether it is in doubt, and `in_doubt` covers only what is listed.
The CLI and the card say that some knowledge isn't shown.

`cayu inbox show` prints it as "relies on", one revision a line with what is in doubt,
and the dashboard's approval card has it under "Knowledge it rests on", read when the
section is opened. In code, `cayu.knowledge.reliance.knowledge_relied_on(app,
session_id, approval_id)` gives the same read.

### Approving only what you were shown

An approval covers the doubts that stand when it is given, and one can appear between
reading the card and approving. `knowledge_relied_on.digest` names everything that answer
said. Send it as `knowledge_seen` with `approve`, and the Runtime reads that
answer again for this caller, just before the approval is claimed, and compares. When they differ the
answer is 409 `knowledge_changed`: nothing is approved and the call keeps waiting, so
read the item again and decide. The digest is of what the caller was shown, so a change in
what is withheld from them doesn't refuse their approval; the approval covers it, as below.
Without `knowledge_seen` nothing is compared.

`cayu inbox show` prints it as "knowledge digest", for `cayu inbox approve ITEM_ID
--knowledge-seen DIGEST`. The approval card sends it once "Knowledge it rests on" was
opened, and opens that section with the current answer when the approval is refused.
`POST /api/tool-approvals/resolve` and the route that approves and remembers a grant take
`knowledge_seen` too.

### Finding the waiting calls a changed revision affects

Nothing is kept per revision. When one turns out wrong, read the approvals that are
waiting and ask each what it rests on:

```python
from cayu.knowledge.reliance import knowledge_relied_on
from cayu.sessions.pending_action_contracts import PendingActionKind, PendingActionQuery


async def waiting_on(app, store_id: str, entry_id: str, revision: int):
    """The waiting approvals that rest on this store's revision, and those that may."""

    rests, may_rest, cursor = [], [], None
    while True:
        page = await app.session_store.query_pending_actions(
            PendingActionQuery(kind=PendingActionKind.TOOL_APPROVAL, cursor=cursor, limit=200)
        )
        for action in page.actions:
            if action.approval_id is None:
                continue
            now = await knowledge_relied_on(app, action.session.id, action.approval_id)
            if now is None:
                continue
            stores = {
                r.store_id for r in now.revisions if (r.entry_id, r.revision) == (entry_id, revision)
            }
            if store_id in stores:
                rests.append(action)
            elif None in stores or not now.complete:
                may_rest.append(action)
        cursor = page.next_cursor
        if cursor is None:
            return rests, may_rest
```

`store_id` is `await store.read_store_identity()`: two stores can hold an entry of the same
id. It costs one checkpoint read and the knowledge reads for each waiting approval, so run it
when a revision is flagged or replaced, not on a timer. Without it nothing unsafe runs: an
approval given before the change is stopped at dispatch, as the next section says, and one
given after it shows the doubt.

### When the knowledge changes after the approval

Approving the call keeps, with the decision, the doubts that read found: each flag, newer
revision (and the revision that replaced it), retired or missing entry, by store, entry
and revision. When the approved call is dispatched, after its hooks and before its last
authority checks, the Runtime reads the record again. A doubt the approval didn't cover
(a flag raised, or a revision replaced, after the approval was read) stops the call
before it runs. The call ends with an error result whose `structured` has
`error: "knowledge_changed_since_approval"`, `executed: false` and the uncovered doubts
under `knowledge_in_doubt`; no effect intent is begun for it, and hooks see the result
but can't replace it. The run goes on: the model sees the error. If it proposes the call
again, the usual approval policy decides whether that call waits for approval, and its
card then shows the doubts.

Only an uncovered doubt stops a call. When the answer may be incomplete (the record
says so, a store or the notice store can't be read when the call runs, or the approval
was given by a release that kept no doubts), the call runs and its `tool.call.completed`
or `tool.call.failed` event names what was missing in `knowledge_check_incomplete` (a
stopped call's event does too). A call whose approval kept no doubts runs, marked
`coverage_unrecorded` and nothing else: nothing says who gave it or what they were
shown. A call that didn't wait for approval, or rests on no record, costs no read.

The reads take no longer than the call's own time limit allows (its tool timeout, within
what the run's limit leaves) and, at the approval, than the deadline the continuation
runs under (renewed when the approval settles, as for a top-level session that took a
default deadline). Each store is read on its own, and its flags straight from the notice
store, so a store that is slow or doesn't answer leaves only its own revisions unread,
and the answer incomplete; what was read is kept, and once every entry is found the read
doesn't wait for the rest.

A person can approve a call without being allowed to see all the knowledge it rests on
(their card says `withheld`). The approval still covers every doubt standing then, so a
call can't be stopped over and over for one its approver can't see. The call's terminal
event then has `knowledge_check_incomplete: ["withheld_from_approver"]` and no other
reason, since the person may read that event. A doubt raised after such an approval
stops the call like any other, but its error doesn't name the doubt: without
`knowledge_in_doubt`, whenever the approver's access is limited. An approval given in
code, with no caller, has nothing withheld.

## Notices

A notice tells a person about something with no session to pause: the application's
scheduled work keeps failing, a quota is nearly used up. The application raises it and
resolves it by a `key` of its own, and needs a notice store for that:

```python
from cayu.storage.notices_sqlite import SQLiteNoticeStore

app = CayuApp(..., notice_store=SQLiteNoticeStore("app.db"))

await app.raise_notice(
    "nightly-scan", "Nightly scans are failing", text=last_error, severity="error"
)
...
await app.resolve_notice("nightly-scan")  # once a scan succeeds again
```

Both are idempotent by `key`, so the application can call them on every run. Raising a
notice that is open, or that a person acknowledged, updates its title, text and severity
and keeps it one item; raising it after it was resolved opens a new `occurrence`, which
is a new item with a new `id`. To ask again about something a person acknowledged,
pass `reopen=` with the acknowledged occurrence: while the notice is still that occurrence,
raising opens the next one, in the same transaction, so callers that decided at once open
one. Pass `reopen_if_changed=True` to ask again only when the stored text differs (after
redaction, checked in the same transaction): the same text leaves the acknowledged
occurrence unchanged (title, text, times and acknowledgement stay), while another text
opens the next occurrence and keeps the acknowledged one with its text. Resolving a resolved or unknown notice changes nothing.

An occurrence that a later one replaced is kept as it stood, with its text, who acknowledged
or answered it and why it ended. `await app.notice_store.list_earlier_notices(key, limit=20)`
returns them newest first, and `get_notice_occurrence(key, occurrence)` reads one. Neither
checks access, and seeing the current occurrence gives none to an earlier one. Before you show
one, check its own `role`, and `notice_text_audience(notice)` for who may see its text: the
evidence behind a knowledge flag can differ each time it is raised. An occurrence that was
replaced before the database was upgraded, or by a process on a release that doesn't keep them,
is gone.

In the inbox, the item of an earlier occurrence keeps saying what became of it, or `superseded`
when it was replaced unanswered; it takes no decision any more. Reading a notice on its own
(`GET /api/inbox/{item_id}`, `cayu inbox show`) gives what an item that no longer waits said in
`past_item`, and the item before it in `previous_id`. The inbox judges each occurrence by its
own `role`. What a knowledge flag that no longer waits said is shown only to a caller who can
read its entry now, and an earlier flag isn't shown to anyone else at all.

`PostgresNoticeStore` (`cayu.storage.notices_postgres`) shares notices between workers,
`InMemoryNoticeStore` (`cayu.notices`) is for tests, and any `NoticeStore` works.
Resolving a notice keeps its text; `notice_store.delete_notice(key)` erases it for
good, with its earlier occurrences. After that the store keeps one number, the highest
occurrence it ever erased, and a key it doesn't hold starts above it: a late answer to an
erased question can't settle a new one.

`notice_store.delete_notices_with_prefix("customer-7:")` does the same for every notice whose
key starts so, settled or open, and returns how many there were. Use it when your application
erases a customer or a project. End the prefix where the name ends: `"customer-7"` also starts
the keys of customer 70. An empty prefix is refused. Stop raising notices under the prefix
first, and make the call again if it was cut short.

From a terminal, `cayu inbox delete-notices customer-7:` lists the notices that would go, asks
for the prefix and erases them, on a running agent or, with `--sqlite` or `--postgres`, in a
local database. `--dry-run` only lists them. With `--sqlite`, `--vacuum` also rewrites the file
so that no old copy of the text stays in it. When a deletion in a local database fails after
some notices went, the result says why (`unfinished` with `--json`) and the command exits with
1. Over HTTP, `GET /api/notices/erasure?prefix=...` lists them a page at a time (pass
`next_notice` as `after` until it is null) and `POST /api/notices/erase` with `{"prefix":
"..."}` erases them; both need full access. The keys are shown, the text isn't.

Copies of the text can outlive the deletion outside the table. On SQLite the store overwrites
what it deletes, but the write-ahead log holds old pages until it is checkpointed and written
over, text that an older Cayu version changed can stay in the file until `VACUUM` rewrites
it, and backups keep theirs. On PostgreSQL the bytes stay in the table's files until
`VACUUM FULL` rewrites them, and in the write-ahead log, its archives and replicas.

A notice is never refused for being long. A stored notice is one durable record, bounded
by Runtime's durable record limit (`DURABLE_EVENT_LIMITS`, as `NOTICE_RECORD_MAX_BYTES`):
when its text, title or an acknowledgement's reason would take it past that, the largest of
them is cut to fit and ends with a line saying it was cut and by which limit, and a warning
is logged; a short reason on a notice whose text was cut stays whole. `app.raise_notice`
and `app.acknowledge_notice` pass the title, text and reason through the application's
secret redactor before storing them, so a cut never keeps part of a secret. A key is an identifier the stores index and
the inbox carries in item ids, so it is bounded like a session id (`MAX_SESSION_ID_BYTES`
UTF-8 bytes); a longer one is refused. The inbox lists, shows and serves each notice's
whole title and text, through the application's secret redactor.

### Who a notice is for, and what it is about

A notice can name the role it is for and the Agent it is about, link to the application's
own page, and hold a few values:

```python
from decimal import Decimal

from cayu.notices import NoticeAmount, sort_notices

await app.raise_notice(
    "claim:1042",
    "Claim ready for review",
    role="analyst",
    agent="claims",
    link="/claims/1042",
    fields={"claimed": NoticeAmount(Decimal("1250.10"), "USD"), "due": claim.due},
)
waiting = await app.notice_store.list_notices(role="analyst", limit=50)
by_due_date = sort_notices(waiting, "due")
```

- **`role`** is an address, not an access rule. It says who should deal with the notice and
  hides it from nobody; who may see a notice is the inbox access rule's to decide.
  `list_notices(role=...)` returns those raised for exactly that role. Notices without a role
  are in no role's list. A role is at most `NOTICE_ROLE_MAX_BYTES` UTF-8 bytes, which is
  what PostgreSQL's index entry leaves beside the key.
- **`agent`** is the name of the Agent the notice is about. It doesn't have to be registered.
- **`link`** is an `https://` address, or a path on the application's own site that starts
  with one `/`. Everything else is refused: other schemes, `//host`, a user part before the
  host, a backslash, and any character a URL has to percent-encode. A path means nothing in
  a mail or a chat message, so join it to your site's address there, and escape the link
  like any other text where you print it as markup.
- **`fields`** maps names to a `str`, `int`, `Decimal`, `datetime.date` or `NoticeAmount`
  (an exact amount and its currency). A `float` is refused, because it isn't exact.
  `Notice.fields` holds them in the order given, each with its `name`, `type`, exact `value`
  text and `currency`.

Raising the notice again replaces all four, as it replaces the text: one you leave out is
cleared. It keeps an acknowledgement, also when the role changes; pass `reopen=` to ask the
new role. They count toward the record limit and are never cut: the text makes room for
them, and they are refused when they don't fit by themselves. `app.raise_notice` redacts
configured secrets from a field's text, and refuses one in a role, an agent, a link, a
field's name, or a number, amount or date, where a redacted value would say something else.

`sort_notices(notices, field, descending=False)` sorts the notices you have already read.
Values of different types, or amounts in different currencies, are never compared: amounts
come first, one currency after another, then numbers, dates and texts. Notices without the
field come last either way.

The SQLite and PostgreSQL stores read a role's notices from an index.
`InMemoryNoticeStore` and a store of your own that doesn't override `_list_role` read every
notice in the statuses asked for. A store of your own keeps the four by writing
`stored_notice_details(notice)` beside the record, in the same write, and reading it back
with `with_notice_details(notice, stored)`; it then sets `keeps_details = True`. Until it
does, raising a notice with any of them fails instead of losing them.

Update every worker before you use them. A worker on a release without them that raises the
same notice again changes the title and text but leaves the earlier role, agent, link and
fields in place, until a worker that has them raises it again.

### Asking a person a question

A notice can ask for an answer while no session is waiting: a limit to raise, a choice only an
operator can make. The title and text are the question.

```python
from datetime import UTC, datetime, timedelta

from cayu.notices import NoticeQuestion

notice = await app.raise_notice(
    "limit",
    "Raise the spending limit?",
    text="90 of 100 USD are spent.",
    question=NoticeQuestion(
        choices=("Raise it", "Stop"), answer_by=datetime.now(UTC) + timedelta(hours=8)
    ),
)
if notice.question_state == "answered":
    decide(notice.answer.text, by=notice.answer.by)
    await app.resolve_notice(notice.key)
```

Without `choices` the answer is free text, and without `answer_by` the question never expires.

A person answers it in the dashboard's inbox, with `cayu inbox answer ITEM_ID TEXT` (or
`--option N`), or with `{"decision": "answer", "answer": "..."}` on the item's settle route, which
records the signed-in person as `by`. Whoever may acknowledge a notice may answer one. The request
takes only the answer: a `reason` or a task or review field is refused with 422, and so is text
that isn't one of the choices. An answer that came too late gets 409: `already_settled` with who
answered and what (`settlement.answer`, and in the message), `expired`, or `superseded` when the question was asked again, which is a new item. The
same answer again replays. An application that takes answers on a page of its own calls
`app.answer_notice(key, occurrence, text, by=...)`.

`notice.question_state` says what came of the question:

| State | Meaning | Raising the same question again |
| --- | --- | --- |
| `open` | Waiting for an answer | Changes nothing; the first deadline stays |
| `answered` | `notice.answer` holds the `text`, `by` and `at` | Returns the answer |
| `expired` | `answer_by` passed without an answer | Returns it as expired |
| `withdrawn` | Resolved without an answer, with `resolved_reason` when one was given | Asks again |
| `acknowledged` | A worker on a release without questions acknowledged it | Asks again |

- **One occurrence is one question:** its title, text, choices, link and fields. Raising other
  ones opens the next occurrence, so nobody's answer is read as the answer to something else. Over
  an answer that raises `NoticeConflict`, since it would erase the answer: resolve the notice once
  you have used it, or pass `reopen=` with its occurrence. `reopen=` is also the only way to ask
  an answered or expired question again. Put a value that changes on every pass, such as the time,
  in neither the text nor the fields.
- **The first answer counts.** The same answer again replays. Another one, or one to a question
  that was withdrawn, expired or replaced, raises `NoticeConflict`, which says so and holds the
  notice as recorded. Text that isn't one of the choices raises `ValueError`.
- **Acknowledging a question is refused**: seeing it is no answer. Its item doesn't offer it, and the settle
  route answers 409 `not_settleable`.
- **Nothing announces that a question expired.** It is read from the clock, so your next pass sees
  it. An expired question leaves the inbox's list and `count_notices`; `list_notices` still
  returns it, and the inbox item, read by its id, is settled with the decision `expire`.
  `notice.waits_on_person` says whether an open notice can still be acted on; `status` stays
  `open`. A receiver of the attention handoff learns of it at the next reconciliation.
- **`resolve_notice(key, reason=...)`** withdraws a question. If an answer came first, the notice
  it returns carries the answer.

A session can sleep until the answer. A wake tool whose `may_wake_early` reads the notice wakes
when it is answered or withdrawn, and at its deadline otherwise
([sleeping](task-scheduling.md)):

```python
from cayu.tools import SleepUntilTool


class WaitForLimit(SleepUntilTool):
    def wakes_early_on(self, notice_key: str) -> bool:
        return notice_key == "limit"

    async def may_wake_early(self, arguments, *, app) -> bool:
        notice = await app.notice_store.get_notice("limit")
        return notice is not None and notice.question_state != "open"
```

Update every worker before you ask questions. A worker on a release without them shows a question
as a plain notice, which a person can acknowledge, and one that raises the notice again with other
words or as a new occurrence turns it into one that asks nothing. No answer is ever shown for
words it wasn't given to. After a rollback the older release reads every notice.

### Acknowledging a notice

A person acknowledges a notice with `{"decision": "acknowledge", "reason"?: "..."}` (or
`cayu inbox acknowledge`): it leaves the inbox and its settlement names them. Repeating
the acknowledgement replays. A notice the application resolved before anyone
acknowledged it reads as settled with `decision: "resolve"`, and an occurrence followed
by a newer one reads as `superseded`. The inbox lists open notices by key, after the
session items and before knowledge proposals, and only when the listing isn't filtered
by session or agent. The dashboard and `client.js` items carry the role, agent, link and
fields; the dashboard shows a link by its address, so its text can't claim another
destination. A path is a link there only when the application's API is on the dashboard's own
origin; otherwise it is shown as text, since nothing says which site it is on.
`GET /api/inbox/counts` counts them under `notice`. An inbox access
rule sees each one as `InboxItemScope(kind="notice", notice=...)`;
`resource_access_rule` hides notices from every caller it limits, as it hides knowledge
proposals. When the attention receiver takes notices, the handoff hands it the open ones
(see the [receiver protocol](runtime-contracts.md#human-attention-handoff-receiver-protocol)).
A receiver that takes knowledge is handed the pending proposals the same way, without their text.

A [knowledge flag](memory-foundation.md#knowledge-flags) is a notice too: its key starts
`knowledge-flag:` and names the knowledge revision that may be out of date. Acknowledging
it records that the entry is still correct.

## Item state

`GET /api/inbox/{item_id}` answers with the item's `status`:

| Status | Means |
| --- | --- |
| `pending` | Still waiting. `item` holds the item. |
| `settled` | Decided. `settlement` holds the `decision` (`approve`, `deny`, `expire`, `answer`, `recover`, `keep` or `drop`), `decided_by`, `decided_at` and the optional `reason`, and for a notice's question the recorded `answer`. |
| `superseded` | Replaced before anyone decided it: an operator interrupt replaced the question, or the proposal was revised. |
| `unavailable` | The state can't be read right now, for example while the Runtime is between recording a decision and publishing it. Read it again. |

`decided_by` is the person the Runtime recorded, with `subject`, `tenant` and
`source`. Knowledge decisions made through the inbox retain authenticated reviewer attribution.
A decision made outside a reviewed workflow can have no recorded reviewer.
Under open local access, session decisions have no authenticated actor and
reviewed knowledge decisions use the trusted-local identity. An approval that expired before anyone decided it is
settled with the decision `expire` and the system actor `cayu:approval-expiry`.

Search `q` is a case-insensitive substring match against the item's public,
redacted text and identities. Knowledge search covers its visible title and
preview, not undisclosed source text. Arguments are never searchable. Search
runs after access and redaction and may produce an empty page with a continuation;
counts traverse those same pages to exhaustion. Changing `q` invalidates a cursor.

## Ask the agent about an item

`POST /api/inbox/{item_id}/ask` with `{"question": "Why this vendor?"}` asks the agent about an
approval or a question it is waiting on, and `GET` reads the conversation:

```json
{
  "item_id": "inbox_...",
  "session_id": "inbox-ask-...",
  "messages": [
    {"sender": "person", "text": "Why this vendor?"},
    {"sender": "agent", "text": "It is the one on the signed order."}
  ],
  "answering": false,
  "failed": false
}
```

The `POST` returns once the question was accepted, with `answering: true`; read the conversation
until it is `false`. `failed` says the last question ended without an answer; asking again goes
on from there. A second question while one is being answered gets 409, and so does a question
about an item that is settled. The conversation can still be read afterwards.

The question goes to a [fork](session-forks.md) of the paused session, one for each person and
item, so:

- The paused session takes no part. Its pending call doesn't change, and it can be decided at any
  point, also while an answer is on its way. It never learns what was said: put what the agent
  should know in the decision's `reason`.
- The fork has no tools. It answers from the conversation up to the pause and can't act, look
  anything up or ask for an approval of its own.
  [An application can let it look things up](#let-an-answer-look-things-up).
- It is told what is waiting in the words the item shows: the tool and the policy's reason, or the
  question and its options. It isn't told the arguments, and neither is a session's reader: a
  [human review](human-review.md) shows those to one person, and the fork is an ordinary session
  that others may read. Quote an argument in the question to ask about it.
- An answer is one turn with the conversation as its input. It is charged to the paused session's
  causal budget and held to the budget limits that run was given. The web search a provider runs
  for the agent is left out, and no before-stop policy keeps the turn going: those are for the
  paused work.
- It keeps the paused run's settings, so an agent with a structured output answers in that
  structure, shown as JSON.

Whoever may settle an item may ask about it, with the same [access rule](#who-decides-and-who-may);
anyone else gets 404. An answer can quote anything in the agent's conversation, so give the inbox
only to people who may read its sessions' transcripts, as the control plane's own roles do. A
person's [scoped inbox](resource-access.md) doesn't serve these routes. Recovery items, notices
and knowledge proposals have no paused conversation to ask, and get 409.

### Let an answer look things up

The [managed setting](managed-settings.md) `inbox.ask_tools` is off unless the code says
otherwise with `CayuApp(inbox_ask_tools=True)`. A value set in Cayu Cloud wins over the code's and
applies to the next question. When it is on, an answer may use those of the paused session's own tools that declare
`effect=ToolEffect.NONE`, that their tool policy always allows, and that don't
pause the session. A tool that changes something, one a person approves, one whose policy decides
call by call, and every MCP tool stay out, so nothing asked here can act or raise an approval. An
answer can then take several model calls, each held to the same budget limits.

A conversation keeps the tools it began with. When the setting changes which tools an answer may
use, an answer on its way finishes and can still be read, and the next question begins a new
conversation, which is the one shown from then on. A release that changes the agent's tools also
changes what the paused session was started with, so asking may be refused with 409 until the
item is settled.

## Settle an item

```http
POST /api/inbox/{item_id}/settle
Content-Type: application/json

{"decision": "approve", "reason": "Checked against the vendor master."}
```

| Field | For | Meaning |
| --- | --- | --- |
| `decision` | all | `approve`, `deny`, `answer`, `recover`, `dismiss`, `keep`, `drop` or `acknowledge`; it must be one of the item's `decisions` (422 otherwise) |
| `reason` | all | Rationale, durably bound to the decision: required for `recover` and `dismiss`, optional for the others, and not taken with the answer to a notice's question; returned only when its public audit policy permits |
| `arguments` | `approve` | The changed arguments the tool runs with: approve with changes. The tool's schema and policy check them again; a refused edit leaves the approval pending (409 `conflict`). |
| `approval_revision` | `approve` | `{"proposed_digest", "approved_digest"}` naming an edit the application stored itself |
| `answer` | `answer`, `recover` | The answer to the question; for `recover`, only when the item's `recovery.answer_required` |
| `structured` | `recover` | The evidence naming the call's effect, a JSON object (at most 64 KiB) matching `recovery.evidence_schema`; or, with `outcome`, the call's structured result |
| `outcome`, `message` | `recover` | `completed` or `failed`, and the call's result text (at most 16,384 characters), for an item whose `recovery.evidence` is `outcome`; they go together |
| `review_reference` | `approve`, `deny`, `answer`, `recover` | Required when the application configures a human-review policy; read it from `GET /api/sessions/{id}/human-review`. It can't be combined with `arguments`. For `recover`, only a call in an approval's or question's round takes it. |
| `task_worker_id`, `task_handoff_id` | `approve`, `deny`, `answer` | Exact task continuation authority, as on the ordinary resolve routes. `task_handoff_id` requires `task_worker_id`. |
| `task_continuation` | `approve`, `deny`, `answer` | Optional `"claim"` explicitly delegates a workerless interrupted task continuation to the runtime. Cannot be combined with worker/handoff IDs. |
| `profile_adoption` | `approve`, `deny` | `{"idempotency_key", "reason"}`: settle an approval after an upgrade changed the application's execution profile (see below). The caller is the requester. Without authentication, `requested_by` names them, otherwise the request is recorded as `unauthenticated-local-development`. |

With a configured `ControlPlaneRoles` policy, changed arguments and approval
revisions require a role in that policy's `full_access` set. The maintained server
wrapper applies this check to proxy authentication and custom auth dependencies
that expose the policy; a role spelling or unrelated claim does not grant access.

Without `task_continuation`, task-linked decisions retain the ordinary exact
worker/handoff authority requirements. With `"claim"`, the runtime claims its own
receipt-backed continuation for the selected task/session incarnation and pause;
it never borrows another worker's IDs or takes over an active lease. A competing
worker or changed handoff returns 409. Stores without bound, cancellation-quiescent
claims return 501. Decisions without an attached task use ordinary resolution.
The runtime revalidates the pause and protected review before dispatch, and the
authenticated person remains the recorded decider. Generated worker authority is
not returned to the browser. Observing an item never claims work.

A successful decision response means the decision was durably accepted; execution
may still be running. Closing the HTTP observer does not stop that continuation.
Cancelling its execution owner fences the task and retains ownership until already
dispatched work has drained; it does not prove a tool has stopped.

Answer reasons use the documented `UserInputResponse.metadata` key
`cayu.user_input.decision_reason`. It is included in the existing exact answer
and recovery digests. The reason a person gives with an approval, a denial, an answer or a
manual recovery is published in events and settlement views, also when the environment
has a vault. What the application's `secret_redactor` recognizes is redacted there. A
vault's value isn't recognized, even if a tool of the same session has used it, so don't put
a secret into a reason: it stays in the event. The exact
request is bound privately: a different reason conflicts on replay. Recovery must
retain the answer metadata; its separate `reason` still describes the recovery.
Knowledge keep reasons are part of the exact reviewed-approval annotations.
Reviewed drops atomically publish an archived revision and its exact publication
receipt, preserving chunks and source evidence. They use the same bounded source
material limits as reviewed approval and refuse incomplete material before any
write. Repeating the same actor and reason replays the decision; changing either
returns a conflict. Stored annotations without matching publication evidence are
not a reviewed rejection.

The call returns once the Runtime durably accepted the decision. The agent carries on
in the background, as it does after a dashboard client disconnects, so a settle never
waits for the rest of the run. The response is the settled item:

```json
{
  "replayed": false,
  "item": {
    "id": "inbox_...",
    "kind": "approval",
    "status": "settled",
    "session_id": "close-september",
    "agent_name": "close-agent",
    "item": null,
    "settlement": {
      "decision": "approve",
      "decided_by": {"subject": "user_01J...", "tenant": null, "source": "http_auth"},
      "decided_at": "2026-10-21T09:14:03Z"
    }
  }
}
```

A refused settle answers 409 with the item's current state in `detail.item`, so the
caller can show who decided instead:

| `detail.code` | Means |
| --- | --- |
| `already_settled` | Someone settled it first, or this caller settled it differently |
| `superseded` | It was replaced before it was settled |
| `expired` | The approval expired before anyone decided it |
| `unavailable` | Its state can't be read right now; try again |
| `not_settleable` | A recovery item whose session can't be abandoned now (still active, a task still running, or waiting on something else); recover it instead. A recovery of an external call no matching reconciler can check, or of a call whose `recovery.answer_required` is true without the `answer`. Also a question asked before the application changed, which can't adopt the change (answer it from a server running the configuration it was asked under, or dismiss it), and an item whose session was started under a provider this server doesn't register |
| `conflict` | The Runtime refused this decision and the item is still pending, for example an edit its schema rejects |
| `profile_changed` | The application changed while the approval waited and the decision didn't adopt the change; settle again with `profile_adoption` |
| `knowledge_changed` | The approval's `knowledge_seen` isn't what the call rests on now; read the item again, then decide |
| `evidence_rejected` | The tool's reconciler found the recovery's evidence doesn't match the call; the item is raised again, in `detail.item` |
| `outcome_still_unknown` | The tool's reconciler couldn't tell what the call did (nothing found, couldn't finish, or its wait ran out); the item is raised again, in `detail.item` |

An unknown id and an item the inbox access rule hides both answer 404, so the routes
don't reveal what exists.

### Approvals across an upgrade

A pending approval keeps the execution profile its run started with. When only
Cayu changed and the application has no `ExecutionProfilePolicy`, approving or
denying adopts the new Cayu version on its own. Any other change, such as a new
tool version, answers 409 `profile_changed` to an approval until the settle carries
`profile_adoption` and the application's policy adopts it. A settle that already
carried `profile_adoption` and was refused answers 409 `conflict`. Before anything runs,
the paused call is checked against the current tool and policy; if they would no
longer authorize it the same way, the settle answers 409 `conflict` and the
approval stays pending, so deny it and let the agent propose the call again. A
change to the agent's tool set (a tool added, removed or redescribed) can't be
adopted: approving answers 409 `conflict`. The
Developer dashboard offers the same decision under the update after a
`profile_changed` refusal, and `cayu inbox approve|deny --adopt-profile --reason ...`
sends it from a terminal. Use a new `idempotency_key` for each adoption.

A question asked before only Cayu changed is answered as usual when the application
has no `ExecutionProfilePolicy`: the answer adopts the new Cayu version, as an
approval does.

A question can't adopt any other change the way an approval can: answering one after the
application changed answers 409 `not_settleable`, naming the changed components.
Answer it from a server running the configuration it was asked under, or dismiss it,
which closes the session. A session started under a provider this server doesn't
register can't continue here either; its items answer 409 `not_settleable` with the
provider's name, and so does `/api/resume`.

A denial always settles. When the change can't be adopted, or the session's
execution deadline passed while the approval waited, the paused round can't
continue, so a denial ends the session instead of continuing it: nothing runs,
`tool.call.approval_denied` is recorded with the person, reason and metadata as usual, and
the session fails with `error_type: "SessionAbandoned"` and `reason:
"tool_approval_denied_after_profile_change"` (or
`"tool_approval_denied_after_deadline"`). The settle answers 200 with a `deny`
settlement; repeating it replays. This applies to a session with no environment
binding and no task of its own, such as a `propose_tool_call` proposal; any other
session still answers 409 until the application version that proposed the call
settles it.

### Recovering a recovery item

A recovery item that lists `recover` can be settled with the evidence of what the
call did, and its session continues from the call's result. The item's `recovery`
says what it takes:

| `recovery.evidence` | The call | Send |
| --- | --- | --- |
| `lookup` | An `EXTERNAL` call whose tool has a reconciler that can look calls up | Nothing, and Cayu asks the external system through the reconciler; or `structured` naming the effect |
| `structured` | An `EXTERNAL` call whose reconciler can only check evidence, such as an [`operator_attested_reconciler`](../src/cayu/guides/tool-effects.md#let-a-person-attest-a-call) | `structured` naming the effect |
| `outcome` | A call with no effect record: a terminal write that was lost, or a call in an approval's or question's round | `outcome` and `message`, and optionally `structured`, saying what happened |

`recovery.evidence_schema` is the reconciler's result schema: the fields that point at
the effect, such as `{"channel", "ts", "thread_ts"}` for `slack_post_message`.
`structured` must match it (422 otherwise, naming where it failed but never the
value). The reconciler checks the pointer against the external system, and the
call's result is the reconciler's own answer, not the person's text. A call
that crashed in an approval's or question's round, after the pause was decided, is a
recovery item too, and a question's item keeps its `question`. Its round already
resumed with the answer on record, so the recovery reuses it. When that answer can't
be read back, `recovery.answer_required` is true for an external call, so send the
question's `answer` too: exactly as it was given, since it keeps the identity and
reason of whoever gave it (one given with a review, structured data, artifacts or other
metadata, or whose recorded reason was withheld or redacted, can't be restated, and answers 422; nor can one
an authenticated caller with auth claims gave before this release). A call with no
effect record in an answered question's round takes `outcome` and `message` when the
accepted answer can be read back; otherwise it lists only `dismiss`. Dismissing it is
refused too (`not_settleable`), since its session can't be abandoned with no effect
record to abandon, so it stays pending for the Developer dashboard.

```http
POST /api/inbox/{item_id}/settle

{"decision": "recover", "reason": "Found the message in #ops.",
 "structured": {"channel": "C0123", "ts": "1766300000.000100", "thread_ts": null}}
```

`reason` is required. The person and reason are recorded on the call's terminal
event (`resolved_by`, `reason`), and the settlement reads `decision: "recover"`
with them. As for a manual recovery, the reason is published, redacted by
the application's `secret_redactor`. The settle answers once the call's result is durable; the session goes on
in the background. With `ProxyIdentityAuth`, recovering requires a `full_access`
role, as dismissing does, whether or not evidence is given.

A person's word alone never settles an `EXTERNAL` call: the Runtime can't tell
whether it happened, and settling it wrongly could repeat a charge or a message. A
recovery item for an external call whose tool has no reconciler, or a reconciler
other than the one the call was made under, lists only `dismiss`, and `recover`
answers 409 `not_settleable`. To let a person's word settle a tool's calls, register
an `operator_attested_reconciler` for it; it applies to calls made afterwards.

When the reconciler can't settle the call, the item stays pending and the settle
answers 409: `evidence_rejected` when the reconciler found the evidence doesn't
match the call, and `outcome_still_unknown` when it found nothing, couldn't finish,
or its wait ran out (a reconciler can take up to 300 seconds). The message names the
reconciler's outcome, never the evidence. The check interrupts the session again,
so the item is raised anew under a new `id` with the same `attention_id`;
`detail.item` is that item. A call made before the application changed (its execution
profile differs) is refused with 409 `not_settleable`: a recovery adopts no change, so
recover it from a server running the configuration it was made under, or dismiss it.

The operator receipt Cayu builds from `structured` takes its id from the item, the
person and the evidence, and its time from the item, so the receipt the reconciler
checks is the same however often it is sent. A second settle while the first is
still being checked is refused with 409 `conflict`; read the item again for the
outcome. Once settled, the same person's recovery with the same reason replays,
whether or not the reason was published: the terminal event keeps a private digest of
both. Anything else, including a dismissal, gets 409 `already_settled` with the
settlement.

### Dismissing a recovery item

A recovery item stays until someone says what became of the call. When its session
will never continue, for example one from a run that ended long ago, settle it with
`{"decision": "dismiss", "reason": "..."}`; the reason is required. Dismissing
abandons the session the way `CayuApp.abandon_session` does: the call's outcome
stays recorded as unknown and is never run again, and the session fails with
`error_type: "SessionAbandoned"`, `reason: "inbox_dismissed"`, and the person and
reason in its `metadata`. The session can't be resumed; fork it to continue its
conversation. The settlement reads `decision: "dismiss"` with the person and reason,
and repeating the same person's dismissal with the same reason replays, including
finishing terminal publication after an interrupted abandonment. With
`ProxyIdentityAuth`, dismissal requires a `full_access` role (`admin` or
`developer` by default); `read_and_decide` members cannot abandon sessions.

A session that abandonment doesn't end is refused with 409 `not_settleable` and the
item stays pending: one with a live execution owner, a task that isn't finished, or a
pause other than an unknown tool outcome (such as a question it is still waiting on).

The process that settles the item doesn't need the session's environment. A session
that ran in an environment this application doesn't register, such as a per-run
environment only the worker that ran it registered, or one an earlier release had,
is still dismissed: abandoning continues nothing, so the session fails without
reconnecting its environment, and its environment binding stays recorded for
recovery where that environment is registered. Such a session must be interrupted on
its unknown tool outcomes, with no approval or question, no unfinished child
session other than a fork, and no other recovery holding it; anything else is
refused with 409 `not_settleable`.

A session can also fail after a tool call started and before anything recorded how
it ended, for example when its sandbox refuses the run part way. It is already
`failed` with its own `session.failed`, but it keeps the call's round, so the call is
still a recovery item (its detail says the call started "before the session
failed"). Dismissing it needs neither the call's arguments nor the session's
environment: the round leaves resumable work and is kept, with the unknown calls and
the person and reason, in the session's abandonment record, and the session stays
`failed`. No second `session.failed` is published, so the settlement's
`decided_at` is when the round was abandoned. A failed session whose round waits on
an approval, a question or a wake, or whose owner is live or held by another
recovery, is refused with 409 `not_settleable`.

A settle answers 200 only with the item settled. When the decision didn't settle it,
the route answers 409 with the item's state, and `cayu inbox` exits non-zero with the
reason; it never reports a decision done while the item is still pending.

### Dismissing an approval or a question

An approval or a question whose session can never resume, for example one stranded
when the application's execution profile changed under it, can be dismissed too:
settle it with `{"decision": "dismiss", "reason": "..."}`. Dismiss isn't listed in
the item's `decisions`, because it doesn't decide the call or answer the question; it
closes the session as `CayuApp.close_session` does. The session fails with
`error_type: "SessionAbandoned"`, `closed: true`, `reason: "session_closed"`, the
person and reason in its `metadata`, and the `approval_id` or `input_id` it waited
on. Nothing runs, and its transcript and events are kept. The settlement reads
`decision: "dismiss"`, and repeating the same person's dismissal replays. A session
that is running, has a task or a child session still running, or no longer waits
on this item (it was answered and paused again) is refused with 409
`not_settleable`. A subagent's item is refused while its parent waits on it; close
the parent session with `cayu session close`, which closes the subagent too.
A fork of the session keeps its own waiting items, and goes on once they are settled.

### Repeating a settle

Settling is idempotent per person and decision. Sending the exact same decision
again, after a lost response or from a second tab, answers 200 with
`"replayed": true` and the recorded settlement; nothing runs twice. "Exact" is the
Runtime's own rule for retrying a resolution: the same person, decision, reason,
arguments and answer. Any other settle of a settled item gets 409 `already_settled`.
A person's identity is `subject`, `tenant` and the verified source, not the token's
other claims, so a refreshed token repeats the same request.

For a knowledge proposal, both Keep and Drop bind the exact proposal revision,
reviewer and optional reason to a recorded decision. Repeating that decision as
the same reviewer with the same reason replays its receipt; changing the reviewer
or reason conflicts. A decision made outside the reviewed workflow may have no
recorded reviewer; that is not a reviewed Drop receipt.

## Who decides, and who may

The person who decides is always the verified caller: the server's authentication
produces the `AuthContext`, and the settlement records its `subject` and `tenant`
with source `http_auth`. A request can't name anyone else. A service acting for a
person, such as Cayu Cloud, calls with a token that identifies that person, so the
Runtime records the person and not the service.

By default every caller the server's authentication admits may see and settle every
item, as with the rest of the control plane. A deployment that decides per person
passes an inbox access rule to `create_server(..., inbox_access=...)` or
`mount_cayu(..., inbox_access=...)`:

```python
from cayu.server import AuthContext, ServerConfig, create_server
from cayu.server.inbox import InboxItemScope


async def inbox_access(person: AuthContext, item: InboxItemScope) -> bool:
    # Each tenant sees its own sessions; recovery needs an operator.
    if person.tenant is not None and item.origin_tenant != person.tenant:
        return False
    return item.kind != "recovery" or "operator" in person.claims.get("roles", [])


server = create_server(app, config=ServerConfig.protected(auth), inbox_access=inbox_access)
```

The rule sees an `InboxItemScope`: the item's `kind`, `agent_name`, `session_id`
(public alias), `attention_id` and `origin_tenant` (the tenant its session was
started under), or `knowledge` (`entry_id`, `revision`, `kind`) for a proposal.
A notice's scope is `notice`, with its `key`, `severity`, `role`, `agent`, `link` and
`fields`. A notice nobody addressed has `role=None`, so a rule that reads the role has to
say who sees those.
Every route describes a session item with that same complete scope, including
its exact `attention_id` during recovery and when retrying a settled decision.
Returning anything but `True` hides the item from that caller. The rule needs
authenticated access; with open access, `create_server` and `mount_cayu` refuse it.
The claims it reads are whatever the authentication dependency put in
`AuthContext.claims` (for `OidcBearerAuth`, its `claims_mapper`).

The rule is one decision point: the server applies it on every route that lists or
settles an item, not only on the inbox routes.

| Route | A hidden item |
| --- | --- |
| `GET /api/inbox`, `GET /api/pending-actions`, `GET /api/knowledge/pending` | Isn't listed |
| `GET /api/inbox/{item_id}`, `GET /api/knowledge/pending/{entry_id}`, `GET /api/knowledge/kept/{entry_id}` | 404 |
| `POST /api/inbox/{item_id}/settle`, `POST /api/tool-approvals/resolve`, `POST /api/tool-approvals/recover`, `POST /api/tool-rounds/recover`, `POST /api/user-input/resolve`, `POST /api/user-input/recover`, `POST /api/tool-authorization-grants/approve`, `POST /api/knowledge/{entry_id}/approve` and `/reject` | 404, before anything is replayed or changed |
| `GET /api/sessions/{id}/human-review` | 403 |
| `GET /api/human-attention/{attention_id}` | `unavailable` |
| `POST /api/supervision-events/query` | The touch that settled it isn't returned; interrupts and steering settle no item and are unaffected |

Because the store pages and counts across every session, a caller the rule limits
gets pages of its own items: `GET /api/pending-actions` and `GET /api/inbox` leave
out delegated parent rows and the store's issues, which name other sessions,
continue session pages after the caller's last visible item (or from a sealed
position past other people's items, as [paging](#items) describes), and report no
store-wide count (`total_count` is null, and `total_entries_known` counts only what
was returned).

The rule governs the items. Session reads and session operations (events,
transcripts, state, the follow stream, messages and interrupts) stay the operator
surface; don't give a person the rule hides items from access to those routes.

A verified tenant is provenance here, as in the rest of the control plane: it
doesn't filter the inbox by itself. To keep each tenant to its own sessions, check
`item.origin_tenant` in the rule, as above. The human-attention and supervision
reads keep their own tenant filter as well.

When the application configures a [human-review policy](human-review.md), approving,
denying and answering also need its `review_reference`, issued to the same person,
exactly as `POST /api/tool-approvals/resolve` and `POST /api/user-input/resolve` do.

### A person's own inbox

An application whose own users decide (the b2b preset's customers) shouldn't open
`/api` to them: the rule above scopes the items, not the session routes beside them.
Give them their inbox through the [resource access policy](resource-access.md)
instead. `(await app.access(subject)).inbox` is a `ScopedInboxAccess`: the approvals
and questions of sessions that subject may continue, the rule
`ScopedCayuAccess.resume` uses (the session's stored resource binding names the
subject under the policy's authority, and the subject's current decision covers the
session's labels for `execute`). In b2b that is the conversation's owner.

```python
inbox = (await app.access("alice")).inbox
page = await inbox.list()                     # list(kind=None, session_id=None, cursor=None, limit=50)
counts = await inbox.counts()
state = await inbox.get(page.items[0].id)
await inbox.settle(page.items[0].id, InboxSettleRequest(decision="approve"), tenant="acme")
view = await inbox.review(session_id, "approvals")
```

It lists from the person's own waiting sessions, so it counts exactly
(`source_incomplete` when a session couldn't be read or the scan ran out). Its
`next_cursor` is sealed like a limited caller's on `/api`, since the store's position
names a private session id: it opens only for the same person and filters, for 15
minutes, and any other cursor gets 422. It uses the deployment's `inbox_cursor_key`
(below): the one `create_server`, `mount_cayu` or `create_router` was given for the app,
or, for a resource router served without them, `create_resource_router(...,
inbox_cursor_key=...)`. Without one, each process makes its own key, so with several
replicas a cursor works only on the one that issued it. Reads and
settles use the same inbox code as `/api`, with the subject as `decided_by` and the
continuation run under the session's stored binding, so revoking the person's access
stops it. A person approves or denies the call as the agent proposed it, or answers
a question; changing the call is an operator's decision, as on `/api`, where changed
arguments need a `full_access` role. Knowledge proposals and recovery items stay with
operators and are never listed. So `arguments`, `approval_revision`, `dismiss`,
`keep`, `drop`, `task_worker_id`, `task_handoff_id`, `task_continuation` and
`profile_adoption` raise `InboxRefused` (422). An item the person can't see raises
`ResourceAccessDenied`.

`create_resource_router(..., inbox=True)` serves it under the router's prefix on the
paths and bodies of `/api`: `GET /inbox`, `GET /inbox/counts`, `GET /inbox/{item_id}`,
`POST /inbox/{item_id}/settle`, `GET /sessions/{id}/human-review?purpose=` and
`POST /sessions/{id}/human-review/long-field`. A hidden, foreign or absent item gets
404 `Resource unavailable.`; a refused settle gets the same 409 `InboxConflict` as
`/api`; the operator-only fields get 422; a review reference issued to someone else
gets 403. When `authenticate` returns a `ProductPrincipal` (with `principal_subject=`
naming its subject), its `tenant_id` is the decider's tenant. Because the app's own
sign-in names the person, this works under
`cayu serve --dev` too, where `/api` has no caller and records no decider.

For operators or Cloud members who do use `/api`, `cayu.server.inbox.resource_access_rule(app)`
is the same rule as an `InboxAccess`. `cayu serve` takes a rule factory, called with
the app:

```toml
[tool.cayu.serve]
auth = "cayu.server.environment_auth:OPERATOR_ONLY_AUTH"
inbox_access = "cayu.server.inbox:resource_access_rule"
```

Under `--dev` there is no authenticated caller, so the rule isn't applied, and
`cayu serve` says so; `cayu serve --identity-proxy` shows it as a signed-in person.
`cayu check` reports `SERVE_INBOX_ACCESS_UNRESOLVABLE` for a target that doesn't load
or isn't callable.

## One record, three places

The inbox doesn't keep a copy. Settling an item claims the same pending approval or
question that `POST /api/tool-approvals/resolve` and `POST /api/user-input/resolve`
claim, and keeps or drops the same entry `POST /api/knowledge/{id}/approve` and
`/reject` do. So a decision made anywhere shows everywhere:

- `GET /api/inbox/{item_id}` reports it settled, with the person, wherever it was
  decided.
- `GET /api/pending-actions` stops listing it, and the Developer dashboard's
  Inbox and session page show it resolved.
- `POST /api/supervision-events/query` returns the touch (`approve`, `edit`, `deny`,
  `answer`) with the same `attention_id` and actor.
- `GET /api/human-attention/{attention_id}` and the attention handoff report it
  `resolved` or `cancelled` once the Runtime closes it.

An Agent's own web app can show the same Inbox as the Developer dashboard: see
[Use the dashboard's pages in your own app](control-plane.md#use-the-dashboards-pages-in-your-own-app).

## From the command line

`cayu inbox` lists, shows and decides the same items from a terminal. Its list names each
approval by the line the human-review policy chose for you, when it chose one:

```console
$ cayu inbox list
$ cayu inbox show inbox_...
$ cayu inbox approve inbox_... --reason "Checked against the vendor master."
$ cayu inbox deny inbox_... --reason "Wrong vendor."
$ cayu inbox recover inbox_... --reason "Ask Slack whether it was posted."
$ cayu inbox recover inbox_... --reason "Found it in #ops." --structured @message.json
$ cayu inbox dismiss inbox_... --reason "The run ended on Oct 25."
$ cayu inbox approve --session invoice-7 --reason "Checked."
$ cayu inbox ask inbox_... "Why this vendor?"
$ cayu inbox answer inbox_... "Week of 17 November"
$ cayu inbox answer --session auditor-visit --option 1
$ cayu inbox acknowledge inbox_... --reason "Disk cleaned up; watching the next run."
$ cayu inbox list --as alice
$ cayu inbox approve inbox_... --remember
```

In what `show` prints, a line that starts with `|` continues the text above it, so a title,
detail, question, choice or reason of several lines can't pass for a row or a call of its own.

`recover` recovers a recovery item that lists `recover`, as
[Recovering a recovery item](#recovering-a-recovery-item) describes, with the required
`--reason`. With no evidence, the tool's reconciler looks the call up; `--structured`
(a JSON object, or `@FILE` naming one) names the effect for it to check; and for a call
with no effect record, `--outcome completed|failed --message TEXT` says what happened.
`--answer TEXT` adds the question's answer for a call in a question's round. `show`
prints what the item takes and the command to run, with the evidence fields its
reconciler reads. A recovery item that lists only `dismiss` is refused
(`not_recoverable`) before anything is sent. Locally the session then continues in this
process, as after an approval. When the reconciler can't settle the call
(`evidence_rejected`, `outcome_still_unknown`), the error names the item it waits as
again. On a Cayu Cloud Agent, `recover_unsupported` means the Cloud, or the Agent's
Cayu, can't recover yet, and the error says which; when Cloud stops waiting for a slow
check (`decision_outcome_unknown`), the command reads the item back for up to 330 seconds and
reports it settled once it is. `cayu inbox` sends no `review_reference` with a
recovery, so in an application with a human-review policy a call from an approval's
round is refused with `not_settleable`; recover it through the settle route with a
review issued to you.
`ask` asks the agent about an approval or a question, waits for the answer and prints it
([Ask the agent about an item](#ask-the-agent-about-an-item)); without a question it prints the
conversation so far. It exits non-zero when the agent didn't answer.
`dismiss` takes recovery items, approvals and questions, as described above.
`acknowledge` takes notices. On a Cayu Cloud Agent (`--application`),
`acknowledge --idempotency-key KEY` (1 to 128 characters) sends the acknowledgement under
your key, so sending it again with the same key acts once; without one each command
chooses a fresh key. The local inbox takes no key and refuses the option.
`answer` answers a question with TEXT, or with `--option N`, the question's choice
number N as `show` numbers them (from 1). It goes through the same settle and
human-review flow as `approve`, is recorded with you as its decider, and locally
continues the session in this process like an approval does. A question asked under
the demonstration provider (`cayu session start --scripted-tool-call ask_user=...`)
continues with its canned replies, since the local inbox registers it as
`cayu serve --dev` does.
`approve --remember` also remembers the approval as a
[tool authorization grant](tool-authorization-grants.md#from-the-command-line), so
later calls of the same kind run without asking; `cayu grants` lists and revokes them.
Locally, `--as SUBJECT` reads and decides through
`app.access(SUBJECT).inbox`, so a developer sees exactly what alice sees and her
decisions are recorded as hers; the application needs a resource access policy.

`list` starts an approval that decides several calls with how many (`1 of 3 calls:`), or with
`1 of ? calls:` when the calls aren't known; `show` lists them as `decides`.
A review that can't be read, or that counts other calls than the approval lists, leaves them
unknown. A question starts the same way when its step has other calls that go on with the answer.
`approve`, `deny` and `answer` print every call they settled when it isn't only the one named,
and with `--json` give them in `calls`, null when they aren't known. A call there has
`tool_name`, `on_grant` and `reason`, without a name when it is withheld. `show` doesn't give such
a name either: the review's calls say `an unnamed call`.
`list` marks an approval whose tool's effect is external with `[external]` and the
taint labels that asked for it with `[taint: LABEL, ...]`; `show` prints the tool's
`effect`, which policy asked (`asked by`), the matched labels (`taint`) and the calls
that added them (`taint from`), as [What an approval is for](#what-an-approval-is-for)
describes.

`list` reads the inbox page by page until every item is listed, then prints them
oldest first, so a large inbox is listed whole. `--limit N` (1 to 200) lists one page
instead, in the inbox's own order (approvals, questions and recovery items, then
knowledge proposals; the same order on every read), and prints where the next page
starts (`next_cursor` in `--json`); pass it to `--cursor`, with the same filters, until
there is none. `--kind` lists one kind whole, or page by page with `--limit`. `list`
also says how many items of each kind wait (`counts` in `--json`): a whole listing
counts what it listed, and a page asks `GET /api/inbox/counts`, so `cayu inbox list
--limit 1` answers whether anything is waiting without listing every item. When the
inbox can't count exactly, `counts` is null and `counts_unavailable_reason` says why.

`--role ROLE` lists the notices raised for that role. `--sort FIELD` orders a whole listing
by a notice's field, with `--descending` for the largest or latest first, in the order
`sort_notices` gives; items without the field come last. It can't go with `--limit` or
`--cursor`, because a page is in the inbox's own order:

```console
$ cayu inbox list --role analyst --sort claimed --descending
```

When no listed item has the field, a note says that nothing was sorted. `--as` refuses both
options, because a person's own inbox holds no notices. `show` prints a link that is a path
as a path on the application's own site.

A Cayu Cloud that doesn't pass a notice's role and fields on is refused with
`notice_details_unsupported` when a listing that needs them has a notice in it.

`show`, `approve`, `deny`, `answer`, `recover` and `dismiss` take the item's id, or `--session ID` instead:
the session's pending actions are then read directly (as `list --session` reads them,
not through the paged listing), and the command acts on the session's one item of
the kind it settles. A session waiting on several is refused with their ids. `cayu
session show` lists the inbox item id of each pending action under
`pending_action.inbox_items`, so a waiting session leads straight to its item.

Without `--application`, the commands open the project's application (`[tool.cayu]
factory`, or `--target module:factory`) and its store in this process, and serve
these same routes to themselves. A project with a public service (`[tool.cayu]
service`) is opened through it, so its sessions continue with the policies
`cayu serve` gives them. Decisions are recorded as `--reviewer`, by default
`local:` followed by your user name. After an approval, the approved call and the
rest of the turn run in this process, so `approve` returns when the session pauses
again or ends and the work it continued (such as a parent an approved child resumes)
has finished, or after `--wait-seconds` (default an hour), when what is left is
stopped and can be resumed later.

With `--application NAME`, they read a Cayu Cloud Agent through Cloud's inbox routes
with your `cayu cloud login` (or `--context`), in the login's Organization or the one
`--organization ORG_ID` names. Cloud carries a decision to the Agent
as you, so it needs Cloud sign-in on the Agent, and the Agent continues on its own.
`list` shows items asked before the Agent's current Release in their own section
(`asked_before_release: true` in `--json`): they may well resume, so show and settle
them like the others, or dismiss the ones that won't. A Cloud that leaves those items
out of its listing and names only their ids has each one read by its id; one that
can't be read makes the listing incomplete, with a note. Each page is one request
through Cloud to the Agent, so the listing isn't bounded by what one request can read;
a Cloud that doesn't page answers with its own bounded read, which says whether it is
complete.

`cayu inbox --application` works with one Agent at a time. To see what every Agent in your
Organization is waiting on a person for in one listing, decide items there, or read Cloud's
decision records across Agents, use `cayu cloud inbox` (see
[The Organization's inbox](cayu-cloud.md#the-organizations-inbox)). It prints JSON and sends
each decision as given, without a review, so decide the items of an Agent with a
human-review policy here, with `cayu inbox`.

`show` prints the item and, for a pending approval or question, the
[human review](human-review.md) the application's policy builds for you: the
arguments it shows, the calls the decision covers, and its guidance. It never shows
more than that policy allows, and with no policy it says that no arguments can be
shown. `--full` reads values the review shows only in part, whole. `--purpose`
selects the review purpose (the application's own by default, or `approvals` for a
Cloud Agent). When the application has a policy, `approve` and `deny` ask for a
fresh review and send its `review_reference` with the decision; a review that
withholds the call's content can only be denied. For a session whose task worker let
it go while it waits, `--claim-task` sends `task_continuation: "claim"`. When a settle
is refused with `profile_changed`, settle again with `--adopt-profile --reason ...`,
which sends `profile_adoption` (see [Approvals across an upgrade](#approvals-across-an-upgrade)).
`approve --knowledge-seen DIGEST` approves only what `show` printed under "relies on" (see
[Approving only what you were shown](#approving-only-what-you-were-shown)).
`dismiss` dismisses a recovery item, with the required `--reason`, by abandoning its
session (see [Dismissing a recovery item](#dismissing-a-recovery-item)).

### What Cloud recorded

Cayu Cloud keeps its own record of every decision it carries to an Agent: who decided
what, on which item and session, when, and what the Agent answered. `cayu inbox
decisions --application NAME` lists those records, newest first, so a batch of
decisions can be checked without reading every item from the Agent. That matters
after a decision answered `decision_outcome_unknown`, or once a new Release has given
an item a new id:

```console
$ cayu inbox decisions --application month-end-close --since 12h --outcome failed --outcome refused
REQUESTED                  DECISION  OUTCOME  CODE     KIND      ITEM        SESSION    BY
2026-11-06T06:00:00+00:00  approve   failed   timeout  approval  inbox_...   invoice-7  user_...
```

`outcome` is `pending` while Cloud is still asking, `settled`, `replayed` (the Agent
had already recorded that exact decision), `refused` (with the Agent's code, such as
`already_settled`), or `failed` when Cloud couldn't tell, with why in `code`. A
`failed` record means its item needs reading (`cayu inbox show`). `--since` and
`--until` take a span back from now (`90m`, `12h`, `2d`) or an ISO 8601 time;
`--outcome` (repeat it for several), `--item ITEM_ID` and `--session SESSION_ID`
narrow the list further. `--limit N` lists up to N records (50 by default, at most
1000), reading Cloud's pages of up to 100. When more remain, it prints where to go
on: pass that to `--cursor` with the same filters. `--json` prints the records whole,
along with the filters Cloud applied. A Cloud too old to apply the filters refuses
them (`decision_filters_unsupported`) instead of listing records they would have
left out. These records are Cloud's own, so the command needs `--application`.
Cloud shows them to anyone who may see the Agent.

A coding agent decides with the login of the person it works for, so with
`--application` each decision also says who made it, and Cloud records that beside the
person it was made for. The CLI recognizes Claude Code, Codex and Antigravity by what they
set in the commands they run. Any other agent names itself with `--acting-agent
NAME[:SESSION]` or the `CAYU_ACTING_AGENT` environment variable; so does one that another
agent runs, since the CLI can't tell which of the two decides and then says nothing. With no
agent at all, the decision is recorded as the person's own when standard input is a terminal,
which includes a script started from one, and otherwise says nothing. In
the records, `actor_type` is `person`, `agent` or null, with `acting_agent` and
`acting_agent_session`; the table shows an agent after the person (`user_... via codex`).
`--actor-type person|agent` and `--acting-agent NAME` choose by them. This is a record of
what the caller said: it never changes whose decision it is or who may decide.

The output is a table by default and JSON with `--json`, with a `schema_version`.
An item someone else settled first is reported with who decided and when.
