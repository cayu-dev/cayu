# Long-running jobs

Long-running jobs need approval before side effects, waits for outside replies,
reminders and deadlines, a spend cap, and proof that all of it survives a
restart. Use Cayu's part for each instead of approval tables, timestamp polling
or throwaway restart scripts. The default `cayu new` project already pauses for
approvals and questions; [the last section](#add-timers-and-a-spend-cap-to-a-project)
adds timers, a spend cap and restart tests to it.

## Approval before a side effect

```python
from cayu import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.tools import AlwaysRequireApprovalToolPolicy

PAID = {}  # Stands in for the payment provider, keyed by idempotency key.

class PayInvoice(Tool):
    spec = ToolSpec(
        name="pay_invoice", description="Pay one invoice.", effect=ToolEffect.IDEMPOTENT,
        input_schema={"type": "object", "properties": {"invoice_id": {"type": "string", "maxLength": 256}}},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="pay_invoice", behavior_version="1", implementation_version="1"),
        max_terminal_payload_bytes=64 * 1024)

    async def run(self, ctx, args):
        if len(args["invoice_id"]) > 256:
            return ToolResult(content="Input exceeds the 256-character limit.", is_error=True)
        PAID.setdefault(ctx.idempotency_key, args["invoice_id"])  # A repeat pays nothing.
        return ToolResult(content=f"Paid {args['invoice_id']}.")

approval_policy = AlwaysRequireApprovalToolPolicy(
    tools=["pay_invoice"], expires_in_seconds=72 * 3600)
```

Register the tool with `tool_policy=approval_policy`. Each call pauses the
session durably until the approval is resolved; resolving after the expiry
denies the call. A page of the application's own shows and settles the approval
with the dashboard's Inbox parts (`cayu guide app-ui#use-the-dashboards-inbox-parts`)
or `client.js` (`cayu guide app-ui#show-the-agents-inbox`), as the signed-in person
and with no decision route of its own. The Developer dashboard's Pending page
resolves it too, and `app.resolve_tool_approval(...)` is for a trusted caller that
settles the approval itself.
`ctx.idempotency_key` is stable for the call, including Cayu's one replay after
a crash, so pass it to your provider. Deep guides: `cayu guide durable-operations`
and `cayu guide tool-effects`.

To ask only once a mail or other outside text was read, see `cayu guide outside-text`. It also
says what to do when the user keeps talking while a call waits: a resume is refused until then.
For a conversation that must go on while a change waits, let the policy decide
`ToolPolicyDecision.HOLD`: [the call waits beside it](outside-text.md#hold-the-call-and-let-the-conversation-go-on).

Cayu keeps the exact arguments of a waiting call, edited ones included, until it settles,
and the decision and who made it until you delete the session. With SQLite or PostgreSQL
stores all of it survives a restart, so don't copy it into a table of your own. Read a
decision from the session's `tool.call.approved` or `tool.call.approval_denied` event.

The event has the person's reason and metadata, redacted by the application's
`secret_redactor`. A vault's value isn't recognized there, even if a tool of the same session
has used it, so tell people not to put a secret into a reason. A denied call's event doesn't
have its arguments; `app.inspect_decided_approval(...)` reads them back (below),
with a vault only the ones your review policy attests.

A process can also die after the decision is stored and before the tool starts. Then the
call waits, decided and not run. `cayu serve` and `cayu worker` finish it when they next
start, once, also weeks later; an approval that shouldn't run that late needs an expiry.
Otherwise finish it yourself. You don't need the request again:

```python
from cayu.approvals import ToolApprovalFinishRefused


async def finish_approval(app, session_id, approval_id):
    try:
        async for event in app.finish_tool_approval(session_id, approval_id=approval_id):
            ...
    except ToolApprovalFinishRefused as refused:
        return refused.refusal
```

It yields nothing when there is no stored decision to finish, and it never runs a call that
may have started. It also refuses after a person stopped the session, and when the approval
has expired by now, even though the person decided in time. An approval without an expiry
can be finished however old the decision is, so decide yourself which ones still make sense.

If the request holds a secret, or you close the stream early, only an equal
`ToolApprovalRequest` finishes the call. Keep it then, until `app.resolve_tool_approval(...)`
yields a `session.checkpointed` event whose payload has `cleared` true.

## Show a person what they approve

A pending action leaves the call's arguments out on purpose: they can hold what not every
reader of the list may see. The app's human review policy says who sees which of them.
`ToolArgumentReview` shows the arguments you name:

```python
from cayu.approvals import ToolArgumentReview

review_policy = ToolArgumentReview({"pay_invoice": ("invoice_id",)})
```

Pass it as `CayuApp(human_review_policy=review_policy, ...)`, in every process of the app. A
durable store needs a key for it: `cayu keys generate --review-key --env-file .env` writes
`CAYU_HUMAN_REVIEW_KEY`, and Cayu Cloud sets one for you. With a policy, a decision has to
carry the `reference` of the review the person saw.

A page of the application's own can use the dashboard's Inbox parts
(`cayu guide app-ui#use-the-dashboards-inbox-parts`) or `client.js`
(`cayu guide app-ui#show-the-agents-inbox`). With this policy, configure
`ProtectedReviewPart` or fetch the review and send its `reference` as
`review_reference` (`cayu guide docs/human-review#in-an-agents-own-app`).
The page settles the approval as the signed-in person without a decision route
of its own. `app.resolve_tool_approval(...)` is for a trusted caller that
settles the approval itself.

This is a whole approval queue for the terminal, with no table of its own:

```python
# approval_queue.py
import asyncio
import html
import sys

from cayu.approvals import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.review import HumanReviewContext
from cayu.sessions import PendingActionKind, PendingActionQuery

from app import build_app

# Who asks. In a server, take the recipient from the signed-in user.
REVIEWER = HumanReviewContext(recipient="local-operator", purpose="approvals")


def show(view):
    for field in view.fields:  # The texts are HTML-escaped.
        print(f"  {html.unescape(field.label)}: {html.unescape(field.text)}")
    if view.status != "permitted":
        print(f"  not shown: {view.status}")


async def waiting(app):
    cursor = None
    while True:
        page = await app.session_store.query_pending_actions(
            PendingActionQuery(kind=PendingActionKind.TOOL_APPROVAL, cursor=cursor))
        for action in page.actions:
            print(f"{action.session.id}  {action.approval_id}  {action.tool_name}")
            show(await app.inspect_human_review(action.session.id, context=REVIEWER))
        if not page.has_more:
            return
        cursor = page.next_cursor


async def decide(app, session_id, decision):
    view = await app.inspect_human_review(session_id, context=REVIEWER)
    if view.kind != "tool_approval":
        sys.exit("No approval waits in that session.")
    show(view)
    if input(f"{decision}? [y/N] ") != "y":
        return
    request = ToolApprovalRequest(
        session_id=session_id,
        approval_id=view.interaction_id,
        tool_round_id=view.tool_round_id,
        tool_call_id=view.tool_call_id,
        decision=ToolApprovalDecision(decision),
        review_reference=view.reference,
    )
    async for _ in app.resolve_tool_approval(request):
        pass


async def decided(app, session_id, approval_id):
    view = await app.inspect_decided_approval(
        session_id, approval_id=approval_id, context=REVIEWER)
    print(view.decision or view.reason)
    show(view)
    if view.changed_by_approver:
        print("  These were proposed. The approver changed them.")


async def main(command="list", *arguments):
    async with build_app() as app:
        if command == "list":
            await waiting(app)
        elif command == "show":
            await decided(app, *arguments)
        else:  # "approve" or "deny"
            await decide(app, *arguments, command)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
```

List what waits, decide, and read a decided one back. The app doesn't read `.env` itself, so
`uv run` loads the key:

```sh
uv run --env-file .env python approval_queue.py
uv run --env-file .env python approval_queue.py approve SESSION
uv run --env-file .env python approval_queue.py deny SESSION
uv run --env-file .env python approval_queue.py show SESSION APPROVAL
```

`app.inspect_decided_approval(...)` works for any decided approval, also a denied one, one of
several calls, and one settled with `app.recover_tool_approval(...)`. `decision` is what was
decided, not what became of the call: an approved call may never have run, for example because
the session was stopped first. The arguments are shown as they were proposed, as far as the
policy you have now names them, and `changed_by_approver` says that the approval was for other
ones. What it can't show comes back `unavailable` or `redacted` with a `reason`, for example
after the session was deleted.

When the call's environment has a vault, a credential proxy, or a factory that doesn't
declare a static secret scope, the policy shows nothing until you say that the named arguments
are safe to show: `ToolArgumentReview(..., attest_listed_arguments=True)`.

## Approval without a model turn

When your workflow already knows the exact call, use `app.propose_tool_call(...)`.
No model is called, so the text can't drift. The agent's tool policy decides
whether to ask for approval, just as for a model-raised call. Guards apply
even to an approver's edits. If approval is required, the session pauses as
usual. A page of the application's own shows and settles the approval with the
dashboard's Inbox parts (`cayu guide app-ui#use-the-dashboards-inbox-parts`) or
`client.js` (`cayu guide app-ui#show-the-agents-inbox`), as the signed-in person
and with no decision route of its own. The Pending page resolves it too,
`app.resolve_tool_approval(...)` is for a trusted caller that settles the
approval itself, and a restarted worker can resume the session. Use
`ToolCallProposalOutcome.from_events(...)` to check the proposal's status. Pass
`task_id`, `task_worker_id` and `task_lease_expires_at` to attach a task, or
run `cayu.approvals.tool_call_proposal_request(...)` yourself. The arguments
are stored with the session, so keep secrets out of them.

Register a tool with `app.register_agent(spec, proposal_tools=[merge_tool])`
when only your code should ever raise it. The model is never offered it, under
any exposure policy, and the runtime runs it only for the exact call
`propose_tool_call` recorded; a person approving it can't change the arguments.
Its tool policy still decides, so guard it as you would any external tool.

From the terminal, `cayu tools propose AGENT TOOL --args '{"invoice_id": "7"}'`
does the same in the project's application: `--session-id` makes it
idempotent (a repeat prints where that proposal stands), `--dry-run` shows the
policy's decision without recording anything (`app.preview_tool_call`), and
`--as` names who proposed it (default `local:<your user name>`). A call the
policy allows runs in the CLI process, and the policy decides only when the
call is proposed, so a call of an external-effect tool always asks first, or
needs `--yes` without a terminal. `app.read_tool_call_proposal(session_id)`
reads where a proposal stands.

A worker that may restart calls `app.run_tool_call_once(...)` with a `session_id` instead:
it proposes the call once, reads it back after that, and finishes one whose worker died
(`cayu guide lost-worker#send-something-once-from-a-worker`).

The outcome names what was decided (`decision`) and who answered (`decided_by`, `decided_at`), so you can read the
decision back with only the `session_id`. It leaves out the arguments: once the tool
ran, `requested_arguments` and `effective_arguments` in
`RunOutcome.from_events(...).tool_calls` have what was proposed and what ran, with
secrets redacted. They are `None` when the tool keeps its arguments private or the call
was settled with `app.recover_tool_approval(...)`; `app.inspect_decided_approval(...)` still
shows the proposed ones that your review policy names. To withdraw a proposal, call
`app.close_session(session_id, reason=..., closed_by=..., waiting_on=approval_id)`,
which is refused if a person answered first. It then reads `closed` with that `reason`
and `closed_by`, so a withdrawal is not mistaken for a person's `denied` or for a lost
worker's `unsettled`. After a deploy that changed the tool, a call can still wait while
approving it would fail: `approval_refusal` then says why. Close it and propose it again
under another ID, or let `app.propose_tool_call_once(...)` do both.

A worker that comes to the same question on every pass calls `app.propose_tool_call_once(...)`
with a `subject`. It returns the current proposal about that subject, and asks only when there
is none:

```python
async def propose_payment(app, invoice_id):
    return await app.propose_tool_call_once(  # .status is "pending_approval" until decided.
        "invoices", "pay_invoice", {"invoice_id": invoice_id}, subject=f"pay-{invoice_id}")
```

The outcome's `session_id` is the proposal's. What a person approved or denied is returned
and not asked again on its own. A waiting call that `approval_refusal` names is closed with
that reason and asked again. A call that failed or was blocked before anyone was asked,
expired, was closed, or stopped before anyone answered is asked again too. To decide that
yourself, pass `ask_again=`, a function that gets the ended proposal's outcome:
`lambda outcome: False` never asks again, and `lambda outcome: outcome.status == "failed"`
tries an approved call that failed once more. A person approves each new proposal.

The proposal stays as it was asked when a later pass brings other arguments. Put what must
be asked separately in the subject, or close the proposal to have it asked with the new ones.
When two workers ask at once, one of them raises the proposal, and the other may read it as
`unsettled` until it was asked. `cayu guide docs/runtime-contracts#toolpolicy` has the table of every status.
Once the last proposal was deleted with `app.delete_session(...)`, the subject isn't asked
about again: that raises `RunOnceSessionDeleted`, since the call may have run. Use another
subject to ask again.

### Replace a proposal when its evidence changes

When new evidence changes the call you want approved, keep the current revision number on
your application's own record and bump it only when the evidence changes (not on a new
scan, a restart or a failed filing). Put the revision in the subject and label each
proposal with this workflow, the record ID and its revision:

```python
from contextlib import suppress

from cayu.approvals import ResolutionActor
from cayu.sessions import SessionQuery, SessionStatusConflict

SCANNER = ResolutionActor(subject="nightly-scan")


def ask_again(outcome):  # Never one the scan withdrew, or a person answered.
    return outcome.status != "closed" and outcome.decided_at is None


async def propose_filing(app, records, recommendation_id, revision, arguments):
    outcome = await app.propose_tool_call_once(
        "costs",
        "file_recommendation",
        arguments,
        subject=f"filing-{recommendation_id}-r{revision}",
        labels={
            "workflow": "costs-filing",
            "recommendation": recommendation_id,
            "revision": str(revision),
        },
        ask_again=ask_again,
    )
    # After proposing, not before: whichever pass comes last sees both proposals.
    current = await records.current_revision(recommendation_id)
    cursor = None
    while True:
        page = await app.session_store.list_sessions(
            SessionQuery(
                labels={"workflow": "costs-filing", "recommendation": recommendation_id},
                cursor=cursor,
            )
        )
        for session in page.sessions:
            raw_revision = session.labels.get("revision")
            if raw_revision is None or int(raw_revision) >= current:
                continue
            waiting = await app.read_tool_call_proposal(session.id)
            if waiting is None or waiting.status != "pending_approval":
                continue
            # A person may answer first; leave their decision intact instead of retrying.
            with suppress(SessionStatusConflict):
                await app.close_session(
                    session.id,
                    reason=f"Replaced by revision {current}.",
                    closed_by=SCANNER,
                    waiting_on=waiting.approval_id,
                )
        if page.next_cursor is None:
            return await app.read_tool_call_proposal(outcome.session_id)
        cursor = page.next_cursor
```

- **Commit the new revision to the record first, then propose, then close the older ones.**
  `ask_again` alone isn't enough. A slow pass that read revision 1 can ask for it for the
  first time after a newer pass has already proposed revision 2 and looked for older ones.
  Because every pass proposes first and then reads the record again, the slow pass withdraws
  its own proposal.
- **A worker lost between proposing and closing** leaves two proposals waiting until the
  next pass, which closes the older one.
- **`ask_again` leaves a withdrawn proposal closed.** A proposal Cayu itself closed because
  approving it would be refused (`approval_refusal`) is asked again whatever `ask_again` says.
- **A close that is refused** because a person answered first is not retried. The helper
  returns only the requested revision's outcome. To see what the person decided on an older
  revision, read `await app.read_tool_call_proposal(session.id)` in a `SessionStatusConflict`
  handler.
- **A denial of one revision doesn't answer the next one.** Because each revision has its
  own subject, a person's denial of revision 1 doesn't stop revision 2 from asking; see
  [Remember what a person denied](#remember-what-a-person-denied) (`DenialMemory`) when an
  application wants it to.

## React to approval outcomes

```python
from cayu.events import EventType
from cayu.observability import EventWatcher, serve_event_watchers
from cayu.sessions import EventQuery

OUTCOMES = {}  # Stands in for your records.
decided = (EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED)


def record_outcome(context):
    event = context.record.event
    OUTCOMES[event.session_id] = event.type.value  # Keyed, so a redelivery is harmless.


approval_outcomes = EventWatcher(
    name="approval-outcomes", query=EventQuery(event_types=decided), handler=record_outcome)


async def run_watchers(app, stop):  # A [tool.cayu.workers] entrypoint.
    await serve_event_watchers(app, stop)
```

Call `app.register_event_watcher(approval_outcomes)` in the factory. `cayu
serve` runs registered watchers while it serves, so a denial on the Pending
page reaches the handler there; `run_watchers` runs them in a worker. Delivery
is ordered, at least once, retried up to `max_attempts` and leased by watcher
name. An app built on `open_application_stores(...)`'s session store keeps its
watcher cursors in the same SQLite file or PostgreSQL database
(`stores.event_watcher_store`), so a restart does not deliver old events again.
Otherwise pass `CayuApp(event_watcher_store=SQLiteEventWatcherStore(path))` or
`PostgresEventWatcherStore` (from `cayu.storage`). Without either the store is in
memory, so a restart delivers every old matching event again; the example keeps
it only because its test app is too.

Storage retention keeps a session until a watcher in the same database has its events.
It knows a watcher once a process has run it, so start the application with a new watcher
before the next `cayu storage prune`. After you remove a watcher, run
`cayu storage watchers --forget NAME`, or it keeps those sessions for good.

You can change a watcher's query and keep its name. An event that waits for a retry and that no
version's query matches any more becomes a dead letter; `list_dead_letters` on the store shows it.
While an old version still runs beside the new one, keep `lease_seconds` above the time between
two passes of either: an event that nobody touched for that long counts as abandoned.

A worker that exits when it has nothing to do calls
`await run_event_watchers_until_idle(app)` instead, before its tasks, so what the
handlers queue runs in the same visit. It delivers until nothing is waiting and
returns a result per watcher: `reason` is `nothing_waiting`, or says why events may
be left (`held_elsewhere`, `failed`, `later_events`, `stopped`). A failing event is
tried once per call.

## Keep an outcome after its session

Deleting a session deletes what was decided in it, and `read_tool_call_proposal` then returns
`None` for an approved call and for a denied one. If you delete sessions, by hand or with
storage retention, save the outcomes you need in a table of your own first:

```python
from cayu.events import EventType
from cayu.observability import EventWatcher, run_event_watchers_until_idle
from cayu.sessions import EventQuery

KEPT = {}  # Stands in for a table of yours, one row per invoice.
answered = (EventType.TOOL_CALL_APPROVED, EventType.TOOL_CALL_APPROVAL_DENIED,
            EventType.TOOL_CALL_APPROVAL_EXPIRED, EventType.TOOL_CALL_COMPLETED,
            EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED)


async def save_outcome(app, session_id):
    session = await app.session_store.load(session_id)
    invoice = session and session.metadata.get("invoice")
    outcome = await app.read_tool_call_proposal(session_id) if invoice else None
    if outcome is None or outcome.status == "pending_approval":
        return  # Not one of these proposals, already deleted, or not answered yet.
    kept = KEPT.get(invoice)
    if kept is None or kept["asked_at"] <= session.created_at:  # Never an older one over a newer.
        KEPT[invoice] = {"asked_at": session.created_at, **outcome.model_dump(mode="json", include={
            "status", "decision", "result", "reason", "decided_by", "decided_at", "decision_reason"})}


def outcome_keeper(app):
    async def keep(context):
        await save_outcome(app, context.record.event.session_id)

    return EventWatcher(name="kept-outcomes", query=EventQuery(event_types=answered), handler=keep)


async def delete_kept_session(app, session_id):
    for result in await run_event_watchers_until_idle(app):
        if result.reason != "nothing_waiting":
            raise RuntimeError(f"{result.watcher_name} isn't done: {result.reason}")
    await save_outcome(app, session_id)  # The watcher may have given it up. If this raises,
    await app.delete_session(session_id)  # nothing is deleted.


async def save_given_up(app):
    store = app.event_watcher_store
    while letters := await store.list_dead_letters("kept-outcomes"):
        for letter in letters:
            at = letter.event_sequence
            event = EventQuery(after_sequence=at - 1, before_sequence=at + 1)
            for record in await app.session_store.query_events(event):
                await save_outcome(app, record.event.session_id)
            await store.resolve_dead_letter("kept-outcomes", at)
```

Register it in the factory with `app.register_event_watcher(outcome_keeper(app))`, and propose
with `metadata={"invoice": invoice}`. The row is keyed by what the proposal is about, because
the session id means nothing once the session is gone. Look in the table before you propose:
Cayu can't say any more what was decided. After retention deleted the session,
`propose_tool_call_once` asks again, and after `app.delete_session(...)` it raises
`RunOnceSessionDeleted`. If people may read only some of your rows, save the session's `labels`
too and check them. A row that says `unsettled` with a `decided_at` is a call that a person
answered and whose end isn't known. What a failed tool said itself is in `result`.

Save first, then delete. Compacting a session keeps its outcome. Storage retention waits for a
watcher that has run in the same database, but a person who deletes a session in the CLI or the
dashboard doesn't, and neither does `app.delete_session`. If the outcome isn't saved by then, it
is lost.

So delete with `delete_kept_session` in your own code. It waits for every registered watcher,
because a session's events are deleted with it, and a watcher that still waits for one never gets
it. Then it saves the outcome once more: a watcher with nothing waiting may have given an event up
after `max_attempts` failures, such as when your table was down.

Such an event is a dead letter, and storage retention keeps its session until the letter is
resolved. When your table works again, call `save_given_up`: it saves each outcome and resolves
the letter, so retention can go on. If saving fails, the letter stays.

For denials alone, `DenialMemory` below does this for you.

## Remember what a person denied

An agent that proposes the same thing after a person said no wastes that person's time.
`DenialMemory` keeps each denial as a knowledge entry and finds it before the next proposal:

```python
from cayu.approvals import DenialMemory


def denial_memory(app):
    return DenialMemory(
        app.knowledge_store, access_scope=app.knowledge_access_scope, namespace="denials",
        kinds=["duplicate", "won't pay"], default_kind="won't pay")


async def propose_once(app, denials, vendor, invoice):
    standing = await denials.standing(vendor, fingerprint=invoice["sha256"])
    if standing is not None:
        return standing.why  # Report it: "Denied by ada on 2026-03-01: duplicate: 7".
    return await app.propose_tool_call("invoices", "pay_invoice", {"invoice_id": invoice["id"]})


async def remember_denial(app, denials, session_id, vendor, invoice):
    outcome = await app.read_tool_call_proposal(session_id)
    return await denials.record(outcome, subject=vendor, fingerprint=invoice["sha256"])
```

The subject is what a proposal is about and the fingerprint is the version of what it
rested on, such as a hash of its evidence. A denial holds while the fingerprint is exactly
the one denied. For any other rule pass `still_holds=`, a function of one `ProposalDenial`
(its `kind`, `detail`, `fingerprint`, `denied_by`) that returns why it still holds, or
`None`. `kinds` are the prefixes your people write in a reason (`duplicate: 7`), and a
reason without one is the `default_kind`.

Call `record` from a watcher of `tool.call.approval_denied` (above) or from the next pass.
It writes one entry per denied proposal however often it runs, so a worker that dies
first loses nothing: the denial is still in the session's events. It records only a
person's denial. An expiry, and a request your application withdrew with
`app.close_session(...)`, record nothing. People see the entries with `cayu knowledge
list --namespace denials`. An entry doesn't expire and outlives the proposal's session,
and archiving one lets the agent propose that subject again. The knowledge scope must
allow the namespace.

## Remembered approvals

A person approving a paused call can have it remembered as a tool authorization
grant, so the same kind of call in that session runs without asking again.
`cayu new NAME --with remembered-approvals` (presets agent and b2b)
generates the wiring:

- `configuration/storage.py` keeps the grants beside the sessions, in the same
  SQLite file or PostgreSQL database (`open_application_stores(...,
  tool_authorization_grants=True)`). A test that injects its own session store
  gets them in memory.
- `policies/tools.py` names the approval gate `external-effect` and wraps the
  policy in `ToolAuthorizationGrantPolicy` once an agent has an external tool
  other than knowledge proposals.
  A grant covers any call to its tool under that gate (`--pin PATH` keeps an
  argument fixed). Questions and knowledge proposals are never granted.
- `policies/grants.py` holds the policy id, `GrantOwners` (who may grant), and
  reads mandatory controls and the default sampled-review rate from
  `cayu-objectives.toml`, or its own constants when the project has none.
- `app.py` calls `host_remembered_approvals(...)`: `cayu serve` serves
  `{api}/tool-authorization-grants`, and `cayu serve` and `cayu worker` settle
  grants a stopped process left staged.
- `tests/test_remembered_approvals.py` approves and remembers a paused call (from
  a second app, as after a restart, when the project has recovery), runs the
  same call again without a pause, and shows that a member can't grant and a
  mandatory control is never granted.

The grant policy is part of the execution profile of each agent it wraps, so
adding it or changing its controls is a change a waiting session meets like any
change to its tool policy.

Only a caller the grant routes authenticated may create, revoke or read grants:
through `cayu serve`'s auth, or locally as the CLI's `--reviewer`. It needs a
full-access role (admin or developer on Cayu Cloud, never member) or a subject
listed in `CAYU_GRANT_OWNERS`, comma-separated exact subjects, empty by default.
Approving one call at a time is unchanged. Locally, list yourself and approve as
that subject:

```console
$ export CAYU_GRANT_OWNERS=local:me
$ uv run --no-sync cayu inbox approve ITEM_ID --remember --reviewer local:me
$ uv run --no-sync cayu grants list --status active
$ uv run --no-sync cayu grants show GRANT_ID
$ uv run --no-sync cayu grants uses GRANT_ID
$ uv run --no-sync cayu grants revoke GRANT_ID --reason "No longer routine."
```

`--remember` can't be combined with `--as`, `--claim-task` or `--adopt-profile`.
`cayu guide docs/tool-authorization-grants#from-the-command-line`
has every option, and `--application NAME` for a Cayu Cloud Agent. A grant
applies in its session; `--scope workspace` needs a workspace the application
named with `workspace_id=`.

Each grant sends a share of its calls to a person anyway: `sampled_review_rate_bps`
in `cayu-objectives.toml` (500 is 5%), or `--sample-rate-bps` for one grant. The
draw depends only on the call's identity, and `cayu grants uses` shows each call
a grant allowed or sent for review. A mandatory control names a tool, or one
gate on it, that a person always approves; existing grants never apply to it and
it can't be remembered:

```toml
[[mandatory_controls]]
tool_name = "pay_invoice"
```

`cayu grants revoke` ends a grant at once, and the next call asks again. A grant
also ends when it expires (`--expires-in-seconds`); deleting its session does not
revoke it.

## Waiting for an outside reply

```python
from cayu.approvals import UserInputResponse
from cayu.sessions import PendingActionKind, PendingActionQuery
from cayu.tools import UserInputTool

ask_user = UserInputTool()  # When the model calls ask_user, the session pauses.


async def record_reply(app, session_id, reply_text):
    """Call this when the email, document or receipt arrives, days later."""
    page = await app.session_store.query_pending_actions(
        PendingActionQuery(session_id=session_id, kind=PendingActionKind.USER_INPUT)
    )
    [question] = page.actions
    reply = UserInputResponse(session_id=session_id, input_id=question.input_id, answer=reply_text)
    async for _ in app.resolve_user_input(reply):
        pass
```

`ask_user` waits for a reply that a person sends, or that application code relays
from an email or a document; it is not an external-event wait. For a machine event
with a deadline, see [Waiting for a webhook](#waiting-for-a-webhook).

The question is stored with the session, so any process can answer it and the
run continues from there. Questions never expire; give each a deadline timer.
If the answering process dies mid-turn, the question is closed but the session
stays `running`. `app.recover_abandoned_sessions(...)` settles sessions with no
live owner, and a `ResumeRequest` with the same `budget_limits` continues them;
`expected_run_epoch` keeps two workers from both continuing one session.
Deep guide: `cayu guide human-attention`.

### Ask by email and go on when the reply comes

The model does not need to send an email and then make a second call to `ask_user`.
Register `ask_user` for the model and keep the mail-sending tool (`send_question`)
outside the model's turn: when the model calls `ask_user`, the session pauses,
application code sends the question once through `app.run_tool_call_once(...)` under
the agent's tool policy, and the task completes with `{"paused_session": outcome.session_id}`
so no worker is held while waiting days for the reply.

Register the `SendQuestion` tool (for example in `proposal_tools=[SendQuestion(mail)]`)
and its recipient policy from `cayu guide lost-worker#send-something-once-from-a-worker`,
allowing `ask_user` on the agent and matching `ask-...` sending session IDs against the
item's pre-approved recipient so an unapproved address pauses for human approval.
Give `CayuApp` a `HumanReviewPolicy` such as `ToolArgumentReview` (configured with
`CAYU_HUMAN_REVIEW_KEY` or a keyring, as in
[Show a person what they approve](#show-a-person-what-they-approve)): pending-action
rows leave the question text out on purpose, so application code reads it with
`app.inspect_human_review(session_id, context=...)` and passes the view's `reference`
to `app.resolve_user_input(...)` when the reply arrives.

```python
import asyncio
import contextlib
import html
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cayu import Message, RunOutcome, RunRequest
from cayu.approvals import ToolCallProposalStatus, UserInputResponse
from cayu.approvals.review import HumanReviewContext
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.sessions import (
    PendingActionKind,
    PendingActionQuery,
    SessionQuery,
    SessionStatus,
    active_time_limit,
    run_once,
)
from cayu.tasks import (
    TaskCreate,
    TaskDeferred,
    TaskRetryBudget,
    TaskStatus,
    complete_managed_task,
    create_task_once,
)

QUESTION_REVIEWER = HumanReviewContext(recipient="mail-relay", purpose="approvals")


def _normalize_address(address: str) -> str:
    return address.strip().casefold()


def init_question_db(path: Path) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS email_questions ("
            "session_id TEXT NOT NULL, input_id TEXT NOT NULL, "
            "item_id TEXT NOT NULL, recipient TEXT NOT NULL, "
            "send_session_id TEXT NOT NULL UNIQUE, message_id TEXT UNIQUE, "
            "PRIMARY KEY (session_id, input_id))"
        )


def _record_question(
    path: Path,
    session_id: str,
    input_id: str,
    item_id: str,
    recipient: str,
    send_session_id: str,
) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO email_questions "
            "(session_id, input_id, item_id, recipient, send_session_id) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (session_id, input_id) DO NOTHING",
            (session_id, input_id, item_id, _normalize_address(recipient), send_session_id),
        )


def _store_message_id(path: Path, send_session_id: str, message_id: str) -> None:
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "UPDATE email_questions SET message_id = ? "
            "WHERE send_session_id = ? AND message_id IS NULL",
            (message_id, send_session_id),
        )


def _find_question(path: Path, message_id: str) -> tuple[str, str, str, str] | None:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT session_id, input_id, item_id, recipient "
            "FROM email_questions WHERE message_id = ?",
            (message_id,),
        ).fetchone()
    return None if row is None else (row[0], row[1], row[2], row[3])


def _questions_without_message_id(path: Path) -> list[str]:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            "SELECT send_session_id FROM email_questions WHERE message_id IS NULL"
        ).fetchall()
    return [row[0] for row in rows]


def _question_body(view: Any, input_id: str) -> str:
    if view.kind != "user_input" or view.status != "permitted" or view.interaction_id != input_id:
        raise RuntimeError(f"Question {input_id!r} cannot be read: {view.status}.")
    return "\n\n".join(
        html.unescape(field.text)
        if field.label == "Question"
        else f"{html.unescape(field.label)}:\n{html.unescape(field.text)}"
        for field in view.fields
    )


def _proposal_message_id(outcome: Any) -> str | None:
    if (
        outcome is None
        or outcome.status is not ToolCallProposalStatus.COMPLETED
        or outcome.result is None
        or not isinstance(outcome.result.structured, Mapping)
    ):
        return None
    message_id = outcome.result.structured.get("message_id")
    return message_id if isinstance(message_id, str) else None


async def enqueue_email_reply(
    app: Any,
    *,
    mail_id: str,
    sender: str,
    in_reply_to: str,
    body: str,
    max_wait_seconds: float,
) -> Any:
    """Call after authenticating the webhook; queues one task per mail id."""
    return await create_task_once(
        app.task_store,
        TaskCreate(
            type="email-reply",
            retry_key=mail_id,
            restartable=True,
            retry_budget=TaskRetryBudget(max_attempts=1, max_elapsed_seconds=max_wait_seconds),
            input={
                "sender": _normalize_address(sender),
                "in_reply_to": in_reply_to,
                "body": body,
            },
        ),
    )


def make_email_review_handler(db_path: Path, *, item_limit_s: float, defer_seconds: float) -> Any:
    async def handle_task(app: Any, task: Any, worker_id: str) -> TaskDeferred | None:
        if task.type == "review-item":
            await _handle_review_item(app, task, worker_id)
            return None
        if task.type == "email-reply":
            return await _handle_email_reply(app, task, worker_id)
        if task.type == "answer-question":
            await _handle_answer_question(app, task, worker_id)
            return None
        raise ValueError(f"Unknown task type: {task.type!r}")

    async def _settle_item_outcome(
        app: Any,
        task: Any,
        worker_id: str,
        outcome: RunOutcome,
        *,
        item_id: str,
        recipient: str,
        labels: dict[str, str],
    ) -> None:
        if outcome.status is SessionStatus.INTERRUPTED:
            page = await app.session_store.query_pending_actions(
                PendingActionQuery(
                    session_id=outcome.session_id,
                    kind=PendingActionKind.USER_INPUT,
                )
            )
            if page.actions:
                [question] = page.actions
                assert question.input_id is not None
                send_id = f"ask-{outcome.session_id}-{question.input_id}"
                view = await app.inspect_human_review(outcome.session_id, context=QUESTION_REVIEWER)
                body = _question_body(view, question.input_id)
                await asyncio.to_thread(
                    _record_question,
                    db_path,
                    outcome.session_id,
                    question.input_id,
                    item_id,
                    recipient,
                    send_id,
                )
                sent = await app.run_tool_call_once(
                    "reviewer",
                    "send_question",
                    {"to": recipient, "body": body},
                    session_id=send_id,
                    labels=labels,
                )
                if (message_id := _proposal_message_id(sent)) is not None:
                    await asyncio.to_thread(_store_message_id, db_path, send_id, message_id)
                await complete_managed_task(
                    app.task_store,
                    task,
                    worker_id,
                    {"paused_session": outcome.session_id},
                )
                return
            if outcome.limit_reached == "execution_deadline":
                await complete_managed_task(
                    app.task_store,
                    task,
                    worker_id,
                    {"session_id": outcome.session_id, "status": "time_limit_exceeded"},
                )
                return
            raise RuntimeError(
                f"{outcome.session_id} paused without a waiting question: "
                f"{outcome.interruption or outcome.error}"
            )
        if not outcome.ok:
            raise RuntimeError(f"{outcome.session_id} ended {outcome.status}: {outcome.error}")
        await complete_managed_task(
            app.task_store,
            task,
            worker_id,
            {"session_id": outcome.session_id, "answer": outcome.final_text},
        )

    async def _handle_review_item(app: Any, task: Any, worker_id: str) -> None:
        item_id = task.input["item_id"]
        recipient = _normalize_address(task.input["to"])
        if not recipient:
            raise ValueError("Recipient email address is required.")
        labels = {"item": item_id}
        try:
            async with active_time_limit(
                app.session_store, item_limit_s, sessions=SessionQuery(labels=labels)
            ):
                outcome = await run_once(
                    app,
                    RunRequest(
                        agent_name="reviewer",
                        session_id=f"review-{item_id}",
                        messages=[Message.text("user", task.input["prompt"])],
                        labels=labels,
                    ),
                )
                await _settle_item_outcome(
                    app,
                    task,
                    worker_id,
                    outcome,
                    item_id=item_id,
                    recipient=recipient,
                    labels=labels,
                )
        except ExecutionDeadlineExceeded:
            await complete_managed_task(
                app.task_store,
                task,
                worker_id,
                {"session_id": f"review-{item_id}", "status": "time_limit_exceeded"},
            )

    async def _handle_email_reply(app: Any, task: Any, worker_id: str) -> TaskDeferred | None:
        in_reply_to = task.input["in_reply_to"]
        match = await asyncio.to_thread(_find_question, db_path, in_reply_to)
        if match is None:
            for send_id in await asyncio.to_thread(_questions_without_message_id, db_path):
                proposal = await app.read_tool_call_proposal(send_id)
                if (message_id := _proposal_message_id(proposal)) is not None:
                    await asyncio.to_thread(_store_message_id, db_path, send_id, message_id)
            match = await asyncio.to_thread(_find_question, db_path, in_reply_to)
        if match is None:
            return TaskDeferred(delay_seconds=defer_seconds)
        session_id, input_id, item_id, recipient = match
        if _normalize_address(task.input.get("sender", "")) != recipient:
            await complete_managed_task(
                app.task_store,
                task,
                worker_id,
                {"session_id": session_id, "status": "unexpected_sender"},
            )
            return None
        page = await app.session_store.query_pending_actions(
            PendingActionQuery(session_id=session_id, kind=PendingActionKind.USER_INPUT)
        )
        if not any(action.input_id == input_id for action in page.actions):
            await complete_managed_task(
                app.task_store,
                task,
                worker_id,
                {"session_id": session_id, "status": "already_settled"},
            )
            return None
        try:
            validated = UserInputResponse(
                session_id=session_id,
                input_id=input_id,
                answer=task.input.get("body", ""),
            )
        except ValidationError:
            await complete_managed_task(
                app.task_store,
                task,
                worker_id,
                {"session_id": session_id, "status": "invalid_reply"},
            )
            return None
        queued = await create_task_once(
            app.task_store,
            TaskCreate(
                type="answer-question",
                retry_key=f"answer:{session_id}:{input_id}",
                restartable=True,
                retry_budget=TaskRetryBudget(max_attempts=1, max_elapsed_seconds=None),
                input={
                    "session_id": session_id,
                    "input_id": input_id,
                    "item_id": item_id,
                    "recipient": recipient,
                    "body": validated.answer,
                },
            ),
        )
        if queued.task is None:
            result = {"session_id": session_id, "status": "answer_task_deleted"}
        elif queued.task.status is TaskStatus.COMPLETED:
            result = {
                "session_id": session_id,
                "status": "already_settled",
                "answer_task_id": queued.task.id,
            }
        elif queued.task.status in (TaskStatus.FAILED, TaskStatus.CANCELLED):
            result = {
                "session_id": session_id,
                "status": f"answer_task_{queued.task.status.value}",
                "answer_task_id": queued.task.id,
            }
        elif queued.created:
            result = {
                "session_id": session_id,
                "status": "queued_answer",
                "answer_task_id": queued.task.id,
            }
        else:
            result = {
                "session_id": session_id,
                "status": "answer_already_queued",
                "answer_task_id": queued.task.id,
            }
        await complete_managed_task(app.task_store, task, worker_id, result)
        return None

    async def _handle_answer_question(app: Any, task: Any, worker_id: str) -> None:
        session_id = task.input["session_id"]
        input_id = task.input["input_id"]
        item_id = task.input["item_id"]
        recipient = task.input["recipient"]
        labels = {"item": item_id}
        try:
            async with active_time_limit(
                app.session_store, item_limit_s, sessions=SessionQuery(labels=labels)
            ) as deadline:
                page = await app.session_store.query_pending_actions(
                    PendingActionQuery(session_id=session_id, kind=PendingActionKind.USER_INPUT)
                )
                if any(action.input_id == input_id for action in page.actions):
                    view = await app.inspect_human_review(session_id, context=QUESTION_REVIEWER)
                    if (
                        view.kind != "user_input"
                        or view.interaction_id != input_id
                        or view.reference is None
                    ):
                        await complete_managed_task(
                            app.task_store,
                            task,
                            worker_id,
                            {"session_id": session_id, "status": "already_settled"},
                        )
                        return
                    response = UserInputResponse(
                        session_id=session_id,
                        input_id=input_id,
                        answer=task.input["body"],
                        review_reference=view.reference,
                        execution_deadline=deadline,
                    )
                    async with contextlib.aclosing(app.resolve_user_input(response)) as stream:
                        events = [event async for event in stream]
                    outcome = RunOutcome.from_events(events)
                elif task.restart_count > 0:
                    outcome = RunOutcome.from_events(
                        await app.session_store.load_events(session_id)
                    )
                else:
                    await complete_managed_task(
                        app.task_store,
                        task,
                        worker_id,
                        {"session_id": session_id, "status": "already_settled"},
                    )
                    return
                await _settle_item_outcome(
                    app,
                    task,
                    worker_id,
                    outcome,
                    item_id=item_id,
                    recipient=recipient,
                    labels=labels,
                )
        except ExecutionDeadlineExceeded:
            await complete_managed_task(
                app.task_store,
                task,
                worker_id,
                {"session_id": session_id, "status": "time_limit_exceeded"},
            )

    return handle_task
```

Run one worker over all three task types
(`TaskQuery(types=("review-item", "email-reply", "answer-question"))`): when item A
pauses on `ask_user`, its `review-item` task finishes with
`{"paused_session": outcome.session_id}` and the same worker immediately runs item B.

The `email_questions` row is written before `run_tool_call_once` with the normalized
`recipient` and with `message_id` left `NULL` until it is known. A send that waits for
a person's approval has no message id for hours, and Cayu's record of
`ask-{session_id}-{input_id}` already holds the message id in `result.structured` once
the tool runs, so no watcher and no "sent" column is needed: whoever looks up a reply
fills in any missing message ids with `app.read_tool_call_proposal(send_id)`.

Authenticate the incoming reply in the webhook and pass the verified `sender` address
to `enqueue_email_reply`, which queues it once with `create_task_once`, the mail's own
id as `retry_key`, `restartable=True`, and a `TaskRetryBudget` with
`max_elapsed_seconds` (choose `max_wait_seconds` for your service so a reply that
answers no question of ours still ends). `TaskDeferred(delay_seconds=...)` is only for
the short gap between the mail service accepting the message and Cayu storing the tool
result; a handler may return `TaskDeferred` only for a restartable root task with no
session and no managed schedule. When a row matches, `_handle_email_reply` verifies that the normalized sender
matches the question's recorded `recipient` — rejecting an unexpected sender without
settling the question so someone who saw the `Message-ID` cannot hijack the reply —
checks that `input_id` still waits, and validates the reply body through
`UserInputResponse` before calling `create_task_once` so a blank or invalid email does
not consume the `answer:{session_id}:{input_id}` retry key and block a corrected reply.
It then inspects the returned `TaskOnce` rather than assuming a new task was queued,
surfacing an earlier failed, cancelled or deleted `answer-question` task explicitly
instead of reporting `queued_answer`. Handing the continuation to an unbudgeted task
(`max_elapsed_seconds=None`) keeps the reply task's short matching deadline from being
bound onto a multi-day review session that may ask another question later.

`_handle_answer_question` answers with `app.resolve_user_input(...)` only if that exact
`input_id` still waits, and passes the resumed events through `_settle_item_outcome`
just like the initial turn: a follow-up `ask_user` is recorded and emailed once, a
failed session raises instead of being hidden, and a completed session records its
final answer. Duplicate deliveries and second replies after settlement change nothing.

Every session of the item — the review session, every sending session, and each
resumed continuation — runs inside `active_time_limit` with the same `labels`:
`_handle_answer_question` passes the remaining `deadline` yielded by
`active_time_limit` as `UserInputResponse(..., execution_deadline=deadline)` so time
spent in sending sessions is deducted from the item's shared budget (and an already
exhausted item ends cleanly without another model turn), while days spent waiting for
a person's reply or approval do not count. `active_time_limit` leaves out time between
turns and anything sent outside a session.

A deploy that keeps the agent's tools, policies, model and declared
`execution_profile_identity` unchanged resumes waiting questions when their replies
arrive. A deploy that changes any of those — or leaves a custom tool or policy without
a declared identity — causes `resolve_user_input` to raise
`ExecutionProfileMismatchError` at the continuation boundary: a waiting question must
continue under the profile it started with and cannot adopt a changed profile in place.
Keep those identities stable while questions wait, finish or close waiting sessions
before changing the agent's tool set, and see
`cayu guide diagnostics#execution-profile-mismatch`. To stop a whole job while replies
and deliveries may still arrive, add a shared job label to its tasks and sessions and
see [Cancel a whole job](#cancel-a-whole-job).

## Waiting for a webhook

A CI result, a payment or a render job that arrives by webhook, with a deadline, is an
external-event wait, not `ask_user`. Host it in the factory with
`app.host_external_waits(access_policy=..., context=..., scopes={scope: ("payments",)},
sources=(PaymentWebhook(),), delivery_path="/webhooks/waits")`, and park the session
with `hosting.run_to_wait(...)`. Then:

- `cayu serve` serves `POST /webhooks/waits/payments`. Your `ExternalEventSource`
  verifies the sender in `receive(request)` and returns a `ReceivedExternalEvent`
  naming the scope generation, correlation key and delivery ID; the route is outside
  `--auth`.
- `cayu worker` continues the parked session on the event or at the deadline, each
  inside a task, and repairs a task a crash left out.

By default a deadline that passes continues the session with one more model turn,
in which the model reads that nothing came. When nothing is left for the model to
do, register the wait with `ExternalWaitRegistration(..., on_timeout="leave")`:
no model call is made, the session stays interrupted and can be resumed later, and
a late event starts nothing. Cayu keeps its receipt, not its payload. Read the
timeout from the session's `custom.cayu.external_wait.timed_out` event through an
event sink or watcher, or from `outcome.kind == "timeout"` via
`hosting.waits.inspect(...)`; a task that owns the session fails with
`ExternalWaitTimedOut`. If no worker is running, the outcome may not appear until
one services the deadline. A late webhook can set the outcome sooner; wait for
the timeout event before resuming the session (details:
`cayu guide docs/external-event-waits#leave-the-session-at-the-deadline`).

Deep guide, with the full example and status codes:
`cayu guide docs/external-event-waits#run-them-from-cayu-serve-and-cayu-worker`.

## Timers

```python
from datetime import timedelta

from cayu.tasks import TaskCreate, TaskSchedulePolicy


def reminder_task(action, remind_after=timedelta(hours=24), deadline=timedelta(hours=72)):
    paused_at = action.event.event.timestamp  # Fixed, so a retry builds the same task.
    return TaskCreate(
        task_id=f"reminder-{action.attention_id}",
        type="pending-action-timer",
        input={"session_id": action.session.id, "attention_id": action.attention_id},
        available_at=paused_at + remind_after,
        schedule_policy=TaskSchedulePolicy(expires_at=paused_at + deadline),
    )
```

Create it with `await app.create_task(...)`; creating it again returns the same
task. Run due tasks with `run_task_worker(app, app.task_store, handler, ...)`.
The task store, not a process timer, decides when a task is due, so timers
survive restarts, and `expires_at` drops a reminder that would land after the
deadline. The handler checks the action and the session's status before acting;
[a complete worker](#add-timers-and-a-spend-cap-to-a-project) runs as
`cayu worker timers`. Where no process can stay up, `cayu worker timers --until-idle` runs the due timers, exits
and prints one JSON line with `next_available_at`, the time to start it again;
an entrypoint supports the flag by returning `run_task_worker_until_idle(...)`
when `worker_until_idle_requested()` is true. Create a pause's timers from a
runtime hook, in whichever process the session pauses, so the store's next due
time covers them.
Deep guide: `cayu guide docs/task-scheduling`.

For the agent itself to wait, register `SleepUntilTool()`. The session sleeps with
nothing running, and `run_task_worker` continues the same tool call when its wake
task is due; a shell `sleep` holds a worker and is lost on a crash. A session a
worker runs under a task parks that task while it sleeps; return
`TaskHandlerOutcome.SESSION_INTERRUPTED` from the handler, as for any pause. A
subagent sleeps too, and a foreground parent's call waits for it. Rounds that paused
for approval and task-backed runs without a task worker don't sleep: the call
returns an error result instead.
`KnowledgeReviewWaitTool` waits the same way while a person is asked about knowledge
(`KnowledgeChecks(ask_wait=...)`).

Recurring work fits one of two shapes. A scheduled task that starts a new session
per run keeps each run small, but a run knows only what earlier runs wrote to
knowledge. One session that sleeps between runs remembers everything, but its
transcript grows for its whole life. For the second, the agent needs
`AdaptiveCompactionContextPolicy` (or `CheckpointCompactionContextPolicy` with
your own thresholds); a generated project's `policies/context.py` already gives it
the adaptive one for a model the model catalog lists. When a completed session has grown
long, call `await app.roll_over_session(session_id)` (or `cayu session rollover
SESSION_ID`, with `--application NAME` for a Cayu Cloud Agent): it starts a successor fork with only the system prompt, seeded with
the session's compaction summary and the messages after it, and you continue the
successor. The seed must fit below the policy's compaction trigger (for the
adaptive policy, the one it works out from the model's context window); when it
doesn't, the session is compacted first, and when it still doesn't, the rollover
is refused with `SuccessorContextTooLarge` naming the bound.
To start the successor from text your application wrote and checked instead of the
summary, pass `seed=` (`--seed-file PATH` in the CLI).
A failed or interrupted session can be rolled over too, once nothing of it is open: no
approval, question, unfinished tool call or unread message, and no session below it that
hasn't ended. It then has that one successor and never starts again. Close it first
(`app.close_session`) when it was interrupted and still keeps a sandbox, or when nobody knows
whether one of its calls took effect: the successor then starts with the names of those calls,
and `unknown_tool_calls` lists them.
If the session was just interrupted, rolling it over waits for any in-progress background
subagent stop cascade to finish (bounded by the execution deadline), and refuses only if
that cascade failed until it is retried with `interrupt_session(...)`.
Deep guide: `cayu guide docs/session-forks`.

## Recurring work on a schedule

For work that repeats on a cron or an interval, such as a weekly report a person
set up, use a `TaskSeries` instead of a loop or a "last run" table:

```python
from datetime import UTC, datetime

from cayu.tasks import (
    TaskCreate, TaskQuery, TaskRecurrence, TaskSeries, run_task_worker, series_task_handler,
)

weekly_report = TaskSeries(
    series_id="weekly-report",
    recurrence=TaskRecurrence(
        cron="0 9 * * MON", timezone="America/New_York", start_at=datetime.now(UTC)),
    task=TaskCreate(type="weekly-report", input={"team": "orders"}),
)


async def run_reports(app, report_handler, stop=None):
    await app.task_store.save_task_series(weekly_report)  # Saving again keeps what is queued.
    await run_task_worker(app, app.task_store, series_task_handler(app.task_store, report_handler),
                          worker_id="reports", query=TaskQuery(type="weekly-report"), stop=stop)
```

When the schedule comes from your own configuration, use `reconcile_task_series(app.task_store,
[weekly_report], prefix="weekly-")` at start instead: it moves a queued occurrence
that isn't due yet when the timetable or the task changed, and retires series you
no longer list. An occurrence that is already due, claimed or running finishes as
it is: with `SKIP` a worker that first picks it up later than `misfire_grace_seconds`
cancels it without running it, and with `FIRE_ONCE` it runs. The same holds for an
occurrence queued before a pause and still unclaimed when the series resumes. Pass
`withdraw_due=True` to withdraw due unclaimed occurrences whose time isn't on the
new timetable (or whose series was retired), or run `cayu task series skip ID` to
drop one by hand.

`save_task_series` keeps the series in the task store and queues its first
occurrence as an ordinary scheduled task with the id `<series_id>@<UTC time>`.
The `query` keeps this worker to its own task type; without one it claims any
task in the store. The transaction that ends an occurrence (completed, failed or
cancelled) queues the next one. An occurrence whose worker died stays claimed
until abandoned-task recovery settles it, and the series waits for that; see
`cayu guide lost-worker`. `series_task_handler` cancels an occurrence of a
paused or deleted series (`error["code"] == "series_paused"`) without running
the handler. With
`misfire_policy=SKIP` (the default), an occurrence a worker first picks up more
than `misfire_grace_seconds` late is cancelled (`error["code"] == "series_skipped"`)
without running it. `FIRE_ONCE` runs
once for the whole gap: an occurrence already queued runs however late it is and
stands for every one due by the time a worker picks it up. Of those that come due
while it runs, the latest runs after it.
`cayu task series skip ID` cancels the occurrence queued now, with its schedule
revision, and the series goes on with the next one.
`set_task_series_paused(series_id, True)` pauses it, and `cayu task series list`,
`show`, `pause`, `resume` and `delete` manage series from the command line. Each
occurrence's metadata names its series (`task_occurrence(task)` reads it), so
`cayu task list --metadata cayu_series_id=weekly-report` lists the runs.
The web app's Task runs page lists the stored series with their next and last
runs, and pauses and resumes them for `admin` and `developer`.

A late `FIRE_ONCE` occurrence keeps its original task id and time in `task_occurrence(task)`.
Call `occurrence_stands_for(task_store, series, task)` to get the latest scheduled time it
stands for, read from its stored first admission so restarts and retries get the same value:

```python
from cayu.tasks import occurrence_stands_for, task_occurrence


async def report_job_id(task_store, task):
    occurrence = task_occurrence(task)
    if occurrence is None:
        return f"manual-{task.id}"
    series_id, _ = occurrence
    stored = await task_store.load_task_series(series_id)
    if stored is None:
        raise LookupError(f"Series {series_id!r} was deleted.")
    scheduled_at = await occurrence_stands_for(task_store, stored.series, task)
    return f"{series_id}-{scheduled_at:%Y%m%dT%H%M%SZ}"
```

In a time zone with daylight saving, a local time that a spring clock change skips
is omitted that day by default (`skipped_times="drop"`), which keeps rules such as
every half hour from gaining extra runs. For a daily, weekly or monthly schedule
that should still run that day, pass `skipped_times="shift"` to `TaskRecurrence`:
the skipped time moves forward by the size of the gap (so 02:30 runs at 03:30 on a
one-hour jump, once even if the rule already matches 03:30, and stays omitted if
moving it would cross into the next local date). In autumn, a repeated local time
runs once, at its first passing, so a rule that runs several times an hour (such
as `*/30 * * * *`) leaves a longer gap across the repeated hour.

The task store records each run's status and result and the next one queued. Do
not keep a "last ran at" or run-history table of your own. Deep guide:
`cayu guide docs/task-scheduling#recurring-series`.

## Send a scheduled report once

A scheduled run and a "run now" action are two separate tasks. Run both through
one handler wrapped in `series_task_handler` (which passes non-series tasks
through unchanged), and give both the same `concurrency_key` — on the series'
`TaskCreate` template as well as on the "run now" task — so they never run at
the same time:

```python
from datetime import UTC, datetime

from cayu.tasks import (
    TaskCreate,
    TaskQuery,
    TaskRecurrence,
    TaskSeries,
    run_task_worker,
    series_task_handler,
)


def weekly_report_series(channel_id, *, start_at=None):
    return TaskSeries(
        series_id="weekly-report",
        recurrence=TaskRecurrence(
            cron="0 9 * * MON",
            timezone="America/New_York",
            start_at=start_at or datetime.now(UTC),
        ),
        task=TaskCreate(
            type="weekly-report",
            concurrency_key="weekly-report",
            restartable=True,
            input={"channel_id": channel_id},
        ),
    )


async def run_weekly_report_now(app, channel_id):
    return await app.create_task(
        TaskCreate(
            type="weekly-report",
            concurrency_key="weekly-report",
            restartable=True,
            input={"channel_id": channel_id},
        )
    )


async def serve_weekly_reports(app, channel_id, report_handler, *, stop=None):
    await app.task_store.save_task_series(weekly_report_series(channel_id), requeue=True)
    await run_task_worker(
        app,
        app.task_store,
        series_task_handler(app.task_store, report_handler),
        worker_id="weekly-reports",
        query=TaskQuery(type="weekly-report"),
        stop=stop,
    )
```

Passing `requeue=True` replaces a future queued occurrence when the series'
task template or timetable changes (for example, adding `concurrency_key`,
`restartable=True`, or a new `channel_id`); `reconcile_task_series` does the
same for a configured list of series. An occurrence that is already due,
claimed, or running finishes as it is: pass `withdraw_due=True` (with
`requeue=True`) to drop a due unclaimed occurrence whose time left the
timetable, or run `cayu task series skip ID` to drop an already-due occurrence
by hand.

`task_steps(app.task_step_store, task)` keys steps by `task.id`, so a scheduled
run and a "run now" task in the same week would each claim their own step and
post twice. Key the steps by the report's week instead: derive the week from
`task_occurrence(task)` for a scheduled occurrence, and from `task.created_at`
for a "run now" task (which has no occurrence), so a rerun after a restart
computes the exact same week. Claim the send with
`task_steps(app.task_step_store, f"weekly-report-{week}").act_once(f"slack:{channel_id}", ...)`
(`cayu guide lost-worker#claim-an-effect-with-act_once`). The shared
`concurrency_key` keeps the two tasks serialized, because a claim's probe may
decide whether an effect happened only when no other run can still be acting.

Send the message through `slack.post_once`, with `slack.find_post` as the
`reconcile` probe (`cayu guide durable-service-tools#post-to-slack-once`). If a
worker is lost after Slack accepted the post and before `act_once` saves the
step result, the rerun finds the message by its metadata key and saves its `ts`
without posting a second message. When Slack doesn't show the post, the probe
raises `LookupError`, leaving the claim for a person (`TaskStepUnresolved`),
because Slack can't prove that a message wasn't posted:

```python
from zoneinfo import ZoneInfo

from cayu.connectors import slack
from cayu.tasks import complete_managed_task, task_occurrence, task_steps


def report_week(task, *, timezone="America/New_York"):
    occurrence = task_occurrence(task)
    at = occurrence[1] if occurrence is not None else task.created_at
    year, week, _ = at.astimezone(ZoneInfo(timezone)).isocalendar()
    return f"{year}-W{week:02d}"


def make_weekly_report_handler(slack_client, build_report, *, timezone="America/New_York"):
    async def handle_weekly_report(app, task, worker_id):
        channel_id = task.input["channel_id"]
        week = report_week(task, timezone=timezone)
        key = f"acme-reports/weekly-report/{week}"
        steps = task_steps(app.task_step_store, f"weekly-report-{week}")
        text = await steps.run("build-report", lambda: build_report(week))

        async def send(claim):
            return (await slack.post_once(slack_client, channel_id, text, key=key)).ts

        async def find_sent(claim):
            found = await slack.find_post(slack_client, channel_id, key)
            if found is None:
                raise LookupError("Slack doesn't show the post")
            return found.ts

        ts = await steps.act_once(f"slack:{channel_id}", send, reconcile=find_sent)
        await complete_managed_task(
            app.task_store, task, worker_id, {"week": week, "channel_id": channel_id, "ts": ts}
        )

    return handle_weekly_report
```

A GitHub comment goes through `comment_once` instead
(`cayu guide durable-service-tools#write-to-github-once`). A finding that needs
a person's approval before acting goes through `app.propose_tool_call_once(...)`
([Approval without a model turn](#approval-without-a-model-turn)) with the
evidence's digest in the `subject`, so a denial stands until the evidence
changes; keep denials across deleted sessions with `DenialMemory`
([Remember what a person denied](#remember-what-a-person-denied)).

## Event retry policy

Choose the event's completion contract before setting timeouts. A service that
must eventually deliver a result may intentionally retry for hours or days.
A service with a deadline must instead expose a terminal failure when it gives
up. Ordinary root tasks receive a bounded event automatically: three attempts
by default, with no time limit, so the worker's `execution_timeout_s` decides how
long a handler runs. An explicit `retry_budget` selects the workload's limits;
otherwise `retry_policy` supplies them when present. There is no universal time
cap. Two identical jobs can be independent work.

`TaskCreate.event_id` identifies a logical event within its task type and access
scope. A nonblank string `input["event_id"]` supplies that identity when the explicit
field is absent; `retry_key` overrides it. With neither identity, each root is an
independent event. Resubmission must preserve identity: Cayu does not infer it
from equal payloads. Managed schedules, session continuations, child work and
verified-work contracts retain their own contracts; explicit retry keys can
associate scheduled or child queue work with an event.

Prefer submitting an event once and letting `TaskRetryPolicy` own its failed
attempts. Its elapsed budget spans the retry series and the worker enforces it
on the active handler. Pick both limits from the application's requirements:

```python
from cayu.tasks import (
    TaskCreate, TaskQuery, TaskRetryPolicy, TaskRetryAttemptReport,
    TaskRetryAttemptDisposition, run_task_worker,
)


async def submit_event(app, event_id, request, *, max_attempts, deadline_seconds):
    return await app.create_task(TaskCreate(
        task_id=f"delivery-event-{event_id}", type="event-delivery",
        input={"request": request, "event_id": event_id},
        retry_policy=TaskRetryPolicy(
            max_attempts=max_attempts, max_elapsed_seconds=float(deadline_seconds),
        ),
    ))


async def run_event_jobs(app, deliver, *, max_tasks=None):
    async def handle_event(app, task, worker_id):
        result = await deliver(task.input["request"], event_id=task.input["event_id"])
        return TaskRetryAttemptReport(
            idempotency_key=f"delivered-{task.id}",
            disposition=TaskRetryAttemptDisposition.SUCCEEDED,
            result=result,
        )

    await run_task_worker(
        app, app.task_store, handle_event, worker_id="deliveries",
        query=TaskQuery(type="event-delivery"), max_tasks=max_tasks,
    )
```

Supply an async `deliver(request, *, event_id)` that returns a JSON object and
uses the stable event ID to make external effects idempotent. This retry-series
worker returns `TaskRetryAttemptReport`; it must not call `complete_managed_task`
like the ordinary invoice worker below. Classify expected retryable failures
with a retryable report; unexpected exceptions follow the worker's classification.

Retain the event-to-task identity durably and inspect that task's retry series;
do not have a sweeper create a new root after the series has given up. Handlers
must report failed attempts through the task retry APIs (or let the worker
handle their exceptions), not complete failed work as successful.

If the application needs to own resubmission, pass a stable `retry_key` and an
explicit `TaskRetryBudget` on every submission, or use `event_id`. The first
admission fixes policy and deadline. Native successors and resubmissions consume
the same attempt budget; restarting a worker cannot reset the clock. Workers
cancel active handlers when the shared deadline expires, including time spent
waiting for human input. Pending and paused tasks expire during worker maintenance.
Keep a worker running for maintenance; a stopped process cannot enforce a deadline.

Attempt exhaustion becomes durable when the final admitted attempt fails.
Using all slots blocks new submissions without cancelling admitted attempts.
Success closes the event: `create_task` raises `TaskEventAlreadyCompleted` on
duplicate submissions. For a key managed only through `create_task_once`,
`create_task_once` returns the completed task instead (`created=False`). If
multiple attempts were admitted concurrently, it returns the latest admitted
task, which may still be running or queued. Inspect
`task.invocation.event_retry_key` with
`cayu inspect --retry-key KEY` for the policy, deadline, counts and terminal reason.

A declared `max_elapsed_seconds` counts from the event's first admission, queue
time included, and ends a running handler even when the worker's
`execution_timeout_s` is longer. `run_task_worker` logs a warning, once per task
type, when it claims a task whose event budget is shorter than its
`execution_timeout_s`, since that handler can never use its full limit. The
budget still applies; give the tasks a longer `retry_budget` or lower the worker's
limit. Events first admitted by Cayu 0.16.0 without a budget keep the 1,800-second
limit that release gave them; the warning and the cancellation reason say so.

`TaskRetryBudget.unlimited()` explicitly opts out of attempt and elapsed limits;
success deduplication still applies. Cancellation requests do not prove cleanup:
a handler that resists cancellation retains its owner until it finishes. Handler
cleanup must await its owned operations; returning while detached work runs does
not make that work safe. External effects still require idempotency.

`cayu check` warns with `TASK_EVENT_RETRY_POLICY_UNDECLARED` when source declares
a bounded worker and unkeyed, policy-free task creation for the same literal
task type. It is an advisory source check, not proof that the application retries;
dynamic declarations may not be visible. It changes no runtime policy.

## Time limit for worker runs

```python
import asyncio

from cayu import Message, RunRequest, run_to_completion
from cayu.deadlines import ExecutionDeadline
from cayu.sessions import SessionStatus
from cayu.tasks import TaskQuery, complete_managed_task, run_task_worker

JOB_TIMEOUT_S = 300  # The longest one handler call may take: retries and grace included.
JOB_GRACE_S = 30  # Its last 30 seconds, kept for finishing a delivery.
DELIVERED = {}  # Stands in for your outbox and the system you deliver to.


async def handle_job(app, task, worker_id):
    while True:  # Retry until one run works; the time limit ends the loop.
        outcome = await run_to_completion(app, RunRequest(
            agent_name="invoices", messages=[Message.text("user", task.input["request"])],
            execution_deadline=ExecutionDeadline.after(120),  # One attempt.
        ))
        if outcome.status is SessionStatus.INTERRUPTED:
            await complete_managed_task(app.task_store, task, worker_id,
                                        {"paused_session": outcome.session_id})
            return  # Continue this same session when its pending action is resolved.
        if outcome.ok:
            break
        await asyncio.sleep(1)
    DELIVERED.setdefault(task.id, outcome.session_id)  # Keyed, so a repeat is harmless.
    await complete_managed_task(app.task_store, task, worker_id, {"session": outcome.session_id})


async def run_jobs(app, stop=None):
    await run_task_worker(app, app.task_store, handle_job, worker_id="jobs-1",
                          query=TaskQuery(type="invoice-job"), stop=stop,
                          execution_timeout_s=JOB_TIMEOUT_S, execution_grace_s=JOB_GRACE_S)
```

If your application resubmits failed jobs, use the same `event_id` from the first
submission onward. Increment `attempt` so each task has its own ID but shares the
same retry budget:

```python
from cayu.tasks import TaskCreate, TaskRetryBudgetExhausted


async def retry_job(app, event_id, attempt, request):
    try:  # Choose TaskRetryBudget(...) on the first admission and keep it on every retry.
        await app.create_task(TaskCreate(task_id=f"invoice-{event_id}-{attempt}",
            type="invoice-job", input={"request": request}, retry_key=f"invoice-{event_id}"))
    except TaskRetryBudgetExhausted as exhausted:
        return exhausted.state  # Stop submitting; already-admitted attempts may still be active.
```

Runs are unattached (`RunRequest.task_id` is absent). An interruption completes
this launch task with a durable session reference; resolve that session's pending
action, if any, and deliver the result in its continuation owner. Never retry a
pause as a new payment session. Successful runs deliver before completing the task.
Without `execution_timeout_s`, only an event budget with `max_elapsed_seconds`
bounds a hung call. Which limit ends what:

- `execution_timeout_s` is the whole call, grace included: at 270 of 300 seconds
  new runs are refused and `current_handler_time_limit().expired` is true; at 300
  the handler is cancelled and a running session ends `session.interrupted`. An
  unsettled task fails with `ExecutionDeadlineExceeded`, or its `TaskRetryPolicy`
  decides. Grace defaults to 30 s or half the limit; a larger one is refused.
- A run's `execution_deadline` ends that session, here one attempt. Runs
  without one end when new runs are refused.
- `retry_key` ends the event: tasks with one key (the event's ID, not the
  task's) share a `TaskRetryBudget`, by default 3 tasks with no time limit. The
  next is refused with `TaskRetryBudgetExhausted`; the key gives up after the
  last admitted failure or when a declared deadline expires. Choose a different
  budget with `retry_budget=` on the first admission. Inspect the durable reason
  with `cayu inspect --retry-key KEY`.
- `RetryPolicy` ends a model call that keeps hitting rate limits or outages:
  by default, at most 5 attempts. Rate limits and overloads have a 300-second
  retry budget (`max_retry_elapsed_s`), counted from the first attempt, with
  each delay capped at 60 seconds (`max_delay_s`). Other retryable failures use
  7.5 to 9.5 seconds of ordinary backoff in total; `Retry-After` can extend it.
  A policy whose own delays add up to more than 300 seconds keeps them, unless
  it sets `max_retry_elapsed_s`.
  These are configurable retry limits, not a deadline that cancels a model call.
  Choose them for the provider and workload before retrying whole sessions;
  see `cayu guide providers#provider-retries`.
- After `cayu task cancel` (or `cancel_task`) the task's handler starts no further
  model call: each call first asks the task store, one small read. A call already
  under way finishes, and so do its tool calls. The run then ends `session.interrupted`
  with reason `task_cancellation_requested`, and the handler gets that outcome. A
  handler that calls a provider itself, without Cayu, asks the signal below.
- The same cancel ends a running handler early: at the
  worker's next heartbeat `current_task_cancellation().requested` is true and new
  runs are refused with `TaskCancellationRequested`; after the grace period the
  handler is cancelled and a running session ends `session.interrupted`. The
  task settles `cancelled` with the operator's reason once the handler stops.
  Watch the signal (`await current_task_cancellation().wait()`), which a time limit
  sets too (`.reason` tells them apart), to stop a
  subprocess or thread; `run_task_worker(interrupt_on_cancel=False)` only signals.
- A worker that can't renew a task's lease retries while the lease lasts and
  logs each failure (`lease renewal failed`). If the lease runs out, or
  another worker's maintenance fences the claim, it cancels the handler at once,
  with no grace period (`interrupt_on_cancel=False` only signals). Once the
  handler stops, a restartable task returns to `pending` (counted toward its
  restart cap, with no single-worker declaration needed); any other task, or
  one someone asked to cancel or that reached its cap, settles `cancelled`.
  `run_task_worker` then stops with `TaskClaimLost`.

A delivery still running at the limit is cancelled and may or may not have
happened, so make it idempotent. Don't catch `asyncio.CancelledError`: a
handler that keeps running keeps its task claimed until it returns, and only then
does the task fail or its next attempt get scheduled. A run that pauses for a person returns;
settling gives a run without its own `execution_deadline` back the time it had
left, within its original event deadline. An explicit session deadline can be
replaced, but replacement cannot extend the enclosing event deadline. Without
`run_task_worker`, wrap the handler in `async with HandlerTimeLimit(300, grace_s=30):`
and fail the task on `ExecutionDeadlineExceeded`. The timer worker below sets
no limit, so the sessions it continues inline follow their own deadlines.

### A different limit per task type or input

`execution_timeout_s` is one limit for every task the worker runs. When one worker
runs a 90-second check and an hours-long import, set it to the longest one's limit and
give each kind of work its own inside the handler:

```python
from cayu.deadlines import HandlerTimeLimit
from cayu.tasks import TaskRetryAttemptDisposition, TaskRetryAttemptReport

LIMITS_S = {"site-check": 300, "catalog-import": 4 * 3600}  # By task.type.


async def handle_by_type(app, task, worker_id):
    async with HandlerTimeLimit(LIMITS_S[task.type]):
        result = await do_work(app, task)
    if task.retry_series is not None:  # Created with a TaskRetryPolicy.
        return TaskRetryAttemptReport(
            idempotency_key=f"done-{task.id}", result=result,
            disposition=TaskRetryAttemptDisposition.SUCCEEDED,
        )
    await complete_managed_task(app.task_store, task, worker_id, result)
```

Choose the limit from anything the handler can read, such as `task.input["kind"]` when
one task type runs several kinds of work. The shorter limit works like the worker's:
new runs are refused in its grace period and the block is cancelled at its end. When
it ends the handler, the task fails with the same record as for the worker's limit
(`ExecutionDeadlineExceeded`, `scope` `task_handler`, the limit and the sessions
started in the block), and a `TaskRetryPolicy` gets a retryable attempt. Catch
`ExecutionDeadlineExceeded` around the block to settle the task yourself. The
worker's own limit still bounds the whole call.

### One time limit across retries, without a person's wait

A run's deadline ends with its session, and `max_elapsed_seconds` counts the days a
person may take to answer. To give one item a total time at work, however many sessions
it takes, wrap each attempt in `active_time_limit`:

```python
from cayu import Message, RunRequest, run_to_completion
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.sessions import SessionQuery, active_time_limit

ITEM_LIMIT_S = 1800  # All attempts at one item together.


async def attempt_item(app, item_id, request):
    labels = {"item": item_id}  # On every attempt; the limit finds them by it.
    try:
        async with active_time_limit(app.session_store, ITEM_LIMIT_S,
                                     sessions=SessionQuery(labels=labels)):
            return await run_to_completion(app, RunRequest(
                agent_name="invoices", messages=[Message.text("user", request)], labels=labels))
    except ExecutionDeadlineExceeded:
        return None  # Nothing left: give the item up.
```

It adds up the active time each turn recorded in the earlier sessions, which leaves out
every pause, so it survives a restart. The new session gets the rest and ends
`session.interrupted` when that runs out. If it pauses for a person, answering gives it
back the time it had left; waiting for a webhook or a timer doesn't extend its deadline.
Leave `execution_deadline` off the run, since a run's own deadline replaces this one. The
worker's limits still apply. To continue a session whose time is up, with
`deliver_outside_content` for example, call it inside `active_time_limit` as well; outside
it, no run starts. Run one attempt at an item at a time; two at once each get the whole
remainder. Deleting a session deletes its time. `active_seconds(store, query)` returns the
time used so far.

Once the limit has ended an attempt, entering `active_time_limit` raises, so the next
attempt isn't started. The recorded time alone would leave a little each time, because
starting a session takes time that no turn records.

## Spend cap

```python
from decimal import Decimal

from cayu import Message, RunRequest
from cayu.budgets import BudgetLimit, default_price_book

spend_cap = BudgetLimit(
    scope="session", max_estimated_cost=Decimal("5"), pricing=default_price_book()
)
request = RunRequest(
    agent_name="invoices",
    messages=[Message.text("user", "Pay invoice INV-7.")],
    budget_limits=(spend_cap,),
)
```

Cayu checks the cap around each model call with its bundled, dated price book.
At the cap the session stops `interrupted` with `session.limit_reached`, and
that step's tool calls never run. Spend from every process that ran the
session counts. Unpriced models are refused unless the limit sets
`allow_unpriced=True`. Deep guide: `cayu guide references#cost-control`.

## Cancel a whole job

Give every task and session of one job the same label. `cancel_tasks` reads the
matching unfinished tasks and cancels those, so a task created after that read
is not cancelled and nothing in Cayu remembers that the whole job was stopped.
A reply arriving for a paused question can also resume a session or queue more
work, and a reply already being answered runs outside any task. Cancel a whole
job in four steps:

1. Commit `"cancelling"` on the application's own job row. Every route or
   handler that submits items, accepts replies or queues a continuation checks
   that status before adding work. A handler also checks it when starting an
   item, so a task created between the check and the commit finds the job
   cancelled and does nothing.
2. Run one pass: call `cancel_tasks` for the job's label, then inspect open
   sessions with that label. Close `interrupted` and `pending` sessions with
   `app.close_session(...)`. Once no task is left running, call
   `app.interrupt_session(InterruptSessionRequest(...))` for each `running`
   session so the next pass can close it. Count `running` and `interrupting`
   sessions as still open.
3. If the pass settled a task or closed or interrupted a session, run another
   pass. If a pass finds no unfinished task and no open session, mark the job
   `"cancelled"`. If something remains that a pass can't end (a task still
   stopping, one in `result.refused`, or a session that can't be closed or is
   still `interrupting`), return it instead of looping until it is gone: the
   job stays `"cancelling"`, and the application calls `cancel_job` again later
   or shows the person what is in the way.
4. On application startup, call the same function for each job still marked
   `"cancelling"`.

```python
from cayu import Message, RunRequest, run_to_completion
from cayu.approvals import UserInputResponse
from cayu.sessions import (
    InterruptSessionRequest,
    PendingActionKind,
    PendingActionQuery,
    SessionOrder,
    SessionQuery,
    SessionStatus,
    SessionStatusConflict,
)
from cayu.tasks import (
    TaskCreate,
    TaskQuery,
    complete_managed_task,
    current_task_cancellation,
)
from cayu.tasks.bulk_cancellation import cancel_tasks

JOBS = {}  # Stands in for your jobs table (job_id -> "active" | "cancelling" | "cancelled").


def job_cancelling(job_id):
    return JOBS.get(job_id) in {"cancelling", "cancelled"}


async def submit_item(app, job_id, item_id, request):
    if job_cancelling(job_id):
        return None
    JOBS.setdefault(job_id, "active")
    return await app.create_task(
        TaskCreate(
            task_id=f"{job_id}-{item_id}",
            type="invoice-job",
            input={"job_id": job_id, "request": request},
            labels={"job": job_id},
        )
    )


async def accept_reply(app, job_id, session_id, reply_text):
    if job_cancelling(job_id):
        return False
    page = await app.session_store.query_pending_actions(
        PendingActionQuery(session_id=session_id, kind=PendingActionKind.USER_INPUT)
    )
    if not page.actions:
        return False
    reply = UserInputResponse(
        session_id=session_id,
        input_id=page.actions[0].input_id,
        answer=reply_text,
    )
    async for _ in app.resolve_user_input(reply):
        pass
    return True


async def handle_job_item(app, task, worker_id, post_result):
    job_id = task.input["job_id"]
    cancel = current_task_cancellation()
    if cancel is not None and cancel.requested:
        return
    if job_cancelling(job_id):
        await complete_managed_task(app.task_store, task, worker_id, {"skipped": "cancelled"})
        return
    outcome = await run_to_completion(
        app,
        RunRequest(
            agent_name="invoices",
            messages=[Message.text("user", task.input["request"])],
            labels={"job": job_id},
        ),
    )
    if cancel is not None and cancel.requested:
        return
    if outcome.status is SessionStatus.INTERRUPTED:
        await complete_managed_task(
            app.task_store, task, worker_id, {"paused_session": outcome.session_id}
        )
        return
    if not outcome.ok:
        raise RuntimeError(f"Item {task.id} ended {outcome.status}: {outcome.error}")
    if job_cancelling(job_id):
        await complete_managed_task(app.task_store, task, worker_id, {"skipped": "cancelled"})
        return
    await post_result(task.id, outcome.final_text)  # Finish a post under way before returning.
    if cancel is not None and cancel.requested:
        return
    await complete_managed_task(app.task_store, task, worker_id, {"session": outcome.session_id})


_OPEN_SESSION_STATUSES = frozenset(
    {
        SessionStatus.INTERRUPTED,
        SessionStatus.PENDING,
        SessionStatus.RUNNING,
        SessionStatus.INTERRUPTING,
    }
)


async def _open_job_sessions(app, job):
    # Page once without a status filter so a session changing status during the scan
    # (for example RUNNING -> INTERRUPTED) cannot be missed between per-status queries.
    query = SessionQuery(labels=job, order_by=SessionOrder.CREATED_AT_ASC)
    open_sessions = {}
    while True:
        page = await app.session_store.list_sessions(query)
        for session in page.sessions:
            if session.status in _OPEN_SESSION_STATUSES:
                open_sessions[session.id] = session
        if page.next_cursor is None:
            return open_sessions
        query = query.model_copy(update={"cursor": page.next_cursor})


async def cancel_job(app, job_id, reason, *, wait_seconds=30):
    if JOBS.get(job_id) != "cancelled":
        JOBS[job_id] = "cancelling"  # Commit this before cancelling tasks or sessions.
    job = {"job": job_id}
    settled = []
    while True:
        result = await cancel_tasks(
            app.task_store,
            TaskQuery(labels=job),
            error={"code": "job_cancelled", "message": reason},
            wait_seconds=wait_seconds,
        )
        settled.extend(result.settled)
        progressed = bool(result.settled)

        open_sessions = await _open_job_sessions(app, job)
        still_open = {}
        for session in open_sessions.values():
            if session.status in {SessionStatus.INTERRUPTED, SessionStatus.PENDING}:
                if session.parent_session_id in open_sessions:
                    continue  # Closing its parent closes a waiting subagent.
                try:
                    await app.close_session(session.id, reason=reason)
                except KeyError:
                    progressed = True
                except SessionStatusConflict as conflict:
                    still_open[session.id] = str(conflict)
                else:
                    progressed = True
            elif session.status is SessionStatus.RUNNING:
                if result.stopping or result.has_more:
                    still_open[session.id] = "running"
                    continue
                parent = open_sessions.get(session.parent_session_id)
                if parent is not None and parent.status is SessionStatus.RUNNING:
                    still_open[session.id] = "running"
                    continue  # Interrupting its parent cascades to the child.
                try:
                    async for _ in app.interrupt_session(
                        InterruptSessionRequest(session_id=session.id, reason=reason)
                    ):
                        pass
                except TimeoutError:
                    still_open[session.id] = "interrupting"
                except KeyError:
                    progressed = True
                except ValueError as conflict:
                    current = await app.session_store.load(session.id)
                    if current is None or current.status is not SessionStatus.RUNNING:
                        progressed = True
                    else:
                        still_open[session.id] = str(conflict)
                else:
                    progressed = True
                    still_open[session.id] = "interrupted"
            else:  # SessionStatus.INTERRUPTING
                still_open[session.id] = "interrupting"

        if progressed:
            continue
        if result.done and not still_open:
            JOBS[job_id] = "cancelled"
        return result.model_copy(update={"settled": tuple(dict.fromkeys(settled))}), still_open


async def resume_cancelling_jobs(app, reason="Job cancelled.", *, wait_seconds=30):
    pending = {}
    for job_id, status in list(JOBS.items()):
        if status == "cancelling":
            pending[job_id] = await cancel_job(app, job_id, reason, wait_seconds=wait_seconds)
    return pending
```

To let a delivery that is already under way finish, the handler reads
`current_task_cancellation().requested`, starts nothing new, and awaits the
post before it returns. Once a task's cancellation is stored, no further model
call starts inside its handler; other code in a running handler hears of the
cancellation at the worker's next heartbeat. The worker gives the handler its
grace period (`execution_grace_s`) and then cancels it. For a post that may
take longer than any grace period, run the worker with
`run_task_worker(..., interrupt_on_cancel=False)` so it only signals the
handler and waits for it to return.

Queued items are cancelled at once. A running one is asked to stop, as `cayu task cancel`
does, and is in `result.stopping` if its worker hadn't stopped it when the wait ended: call
again until `result.done`. `result.refused` says why a task can't be cancelled here (one
with a managed schedule, for instance), and `has_more` that over 1,000 matched, so call
again. `still_open` has the sessions that couldn't be closed or are still stopping and why:
one asleep on `sleep_until`, for instance, has to be interrupted first, and one running in
another process stays `interrupting` until that process stops it. Returning what is left
keeps `cancel_job` from looping forever when a session or managed schedule needs another step.
An item that finished first keeps its result. `cayu task cancel --label job=JOB_ID
--wait 30` cancels the tasks from a terminal, but leaves paused and running sessions. A task's labels
also decide which scoped members see it and which knowledge it reads, so check your access
rules before you add one. For a full webhook-driven worker that combines an outbox, `run_once`,
`task_steps` and in-flight cancellation, see
`cayu guide lost-worker#from-a-webhook-to-a-posted-result`.

## Reuse finished sessions on a rerun

A job made of several sessions loses the finished ones when its worker dies,
unless the rerun can find them. Name each session after its piece of work and
run it with `run_once`: a session that already finished returns its stored
outcome without a model call, so the rerun pays only for what never finished.

```python
from cayu import Message, RunRequest
from cayu.sessions import run_once


async def review_invoices(app, task):
    notes = {}
    for invoice_id in task.input["invoice_ids"]:
        request = RunRequest(
            agent_name="invoices", session_id=f"{task.id}-{invoice_id}",
            messages=[Message.text("user", f"Summarize {invoice_id}.")],
        )
        outcome = await run_once(app, request, attempts=3)  # Finished: no model call.
        if not outcome.ok:
            raise RuntimeError(f"{invoice_id}: {outcome.session_id} ended {outcome.status}.")
        notes[invoice_id] = outcome.final_text
    return notes
```

`attempts` is how many sessions the work may use in all, over every call (one by
default). You get the first that completed, or the last that didn't, so check
`outcome.ok`. Another attempt starts only if the last one ended by itself and
received nothing but this request. It is then closed for good: it can be read or
forked, not resumed. `run_once` raises `RunOnceMismatch` when the stored session
was run by another agent or with another structured-output spec, and
`RunOnceSessionNotFinished` when it is still running somewhere, or nothing proves
that its worker is gone: ask again later. `cayu guide lost-worker` has each
case. A session deleted with `app.delete_session(...)` raises `RunOnceSessionDeleted`: its work may have been done, so
decide yourself whether to do it under a new id. Messages are not compared:
give each distinct piece of work its own session id.

When the agent uses the model provider's hosted web search, the transcript of
`outcome.session_id` keeps the search calls, sources and citations too, so a
rerun reads them back without searching again; see
`cayu guide providers#search-the-web-with-the-providers-own-tool`.

## Restart tests

```python
import asyncio

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.testing import RestartHarness


def build_app(*, provider, session_store, task_store):
    app = CayuApp(session_store=session_store, task_store=task_store)
    app.register_provider(provider, default=True)
    agent = AgentSpec(name="invoices", model="scripted-model")
    app.register_agent(agent, tools=[PayInvoice(), ask_user], tool_policy=approval_policy)
    return app


def test_payment_survives_restart(tmp_path):
    pay = ModelStreamEvent.tool_call(name="pay_invoice", arguments={"invoice_id": "INV-7"})
    script = [[pay, ModelStreamEvent.completed()], [ModelStreamEvent.completed()]]
    say = [Message.text("user", "Pay INV-7.")]
    run = RunRequest(agent_name="invoices", session_id="inv-7", messages=say)

    async def scenario():
        async with RestartHarness(build_app, store_dir=tmp_path, model_script=script) as h:
            paused = await h.run(run)
            await h.restart()
            assert (await h.approve(paused.pending_approvals[0], actor="ops")).completed
            await h.assert_tool_ran_once("inv-7", "pay_invoice")

    asyncio.run(scenario())
```

Write one test per pause point: an approval, a question answered with
`h.answer_user_input(...)`, and a timer. With no clock control, a timer test
moves the task to now with `app.reschedule_task(...)` and runs the worker once, as
`tests/test_restart.py` below does. More: `cayu guide restart-tests`.

## Add timers and a spend cap to a project

These files go into a default `cayu new NAME` project, which already has the
approvals, questions and tasks they use. Each block's first line names its file.

`operations/timers.py` reminds a person about each pending approval or question after a
day and closes it after three: an approval is denied, and a question gets a "no reply"
answer. An approval also expires by itself at that time, so nobody can grant it later
while the worker is down. Give the policy that expiry in `policies/tools.py`; the timers
read the same constant:

```diff
--- policies/tools.py
+++ policies/tools.py
 """Tool exposure and authorization policy for registered specialists."""
 
+from datetime import timedelta
+
 from cayu.tools import (
 ...
+# How long an approval or a question waits for a person. An approval resolved later is denied.
+PENDING_FOR = timedelta(hours=72)
+
 _TOOL_POLICY_IDENTITY = ExecutionProfileBehaviorIdentity(
 ...
             decision=ToolPolicyDecision.REQUIRE_APPROVAL,
+            expires_in_seconds=PENDING_FOR.total_seconds(),
```

```python
# operations/timers.py
"""Remind a person about a pending approval or question, and close it at its deadline."""

import asyncio
import logging
import os
import socket
from contextlib import aclosing, suppress
from datetime import UTC, datetime, timedelta

from cayu import CayuApp, EventType
from cayu.approvals import (
    ResolutionActor,
    ResolutionActorSource,
    ToolApprovalDecision,
    ToolApprovalRequest,
    UserInputResponse,
)
from cayu.observability import RuntimeHook, RuntimeHookContext
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    EventQuery,
    PendingActionKind,
    PendingActionQuery,
    PendingActionRecord,
    SessionStore,
)
from cayu.tasks import (
    Task,
    TaskCreate,
    TaskQuery,
    TaskSchedulePolicy,
    TaskWorkerIdleResult,
    complete_managed_task,
    run_task_worker,
    run_task_worker_until_idle,
    worker_until_idle_requested,
)

from policies.tools import PENDING_FOR

TIMER = "pending-action-timer"
REMIND_AFTER = timedelta(hours=24)
NO_REPLY = "No reply arrived before the deadline."
# How often a worker that keeps running looks for new pauses.
CHECK_EVERY = timedelta(minutes=1)

logger = logging.getLogger(__name__)


async def pending_actions(
    sessions: SessionStore, session_id: str | None = None
) -> list[PendingActionRecord]:
    """The open approvals and questions of one session, or of every session."""

    waits = (PendingActionKind.TOOL_APPROVAL, PendingActionKind.USER_INPUT)
    found: list[PendingActionRecord] = []
    cursor: str | None = None
    while True:
        page = await sessions.query_pending_actions(
            PendingActionQuery(session_id=session_id, cursor=cursor, limit=200)
        )
        found += [a for a in page.actions if a.kind in waits and a.attention_id]
        cursor = page.next_cursor
        if cursor is None:
            return found


def timer_task(action: PendingActionRecord, timer: str) -> TaskCreate:
    """A reminder or deadline. A retry builds the same task, so it is created once."""

    paused_at = action.event.event.timestamp
    deadline = paused_at + PENDING_FOR
    reminder = timer == "reminder"
    return TaskCreate(
        task_id=f"{timer}-{action.attention_id}",
        type=TIMER,
        title=f"{timer.capitalize()}: {action.title}",
        input={
            "session_id": action.session.id,
            "attention_id": action.attention_id,
            "timer": timer,
        },
        available_at=paused_at + REMIND_AFTER if reminder else deadline,
        # A reminder still waiting at the deadline is dropped, not sent late.
        schedule_policy=TaskSchedulePolicy(expires_at=deadline if reminder else None),
    )


class PauseTimers(RuntimeHook):
    """Create a pause's timers in whichever process the session pauses."""

    def __init__(self, sessions: SessionStore) -> None:
        self._sessions = sessions

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="operations.timers.pause-timers",
            behavior_version="1",
            implementation_version="1",
        )

    async def after_session_interrupted(self, context: RuntimeHookContext) -> None:
        failure: Exception | None = None
        for action in await pending_actions(self._sessions, context.session.id):
            # One failed write leaves the other timer, which still starts the worker.
            for timer in ("deadline", "reminder"):
                try:
                    await context.create_task(timer_task(action, timer))
                except Exception as exc:
                    failure = exc
        if failure is not None:
            raise failure


async def add_missing_timers(app: CayuApp, since: datetime | None = None) -> None:
    """Create the timers that open pauses lack, such as after a failed hook.

    Cayu runs a pause's hook once, so a timer it failed to create is created here.
    Without ``since`` this reads every open pause. With it, it first asks the store
    which sessions paused since then, and reads only those.
    """

    assert app.task_store is not None
    sessions = app.session_store
    targets: set[str | None] = {None}
    if since is not None:
        targets, after = set(), None
        while records := await sessions.query_events(
            EventQuery(
                event_types=(EventType.SESSION_INTERRUPTED,),
                since=since,
                after_sequence=after,
            )
        ):
            targets |= {record.event.session_id for record in records}
            after = records[-1].sequence
    for session_id in targets:
        for action in await pending_actions(sessions, session_id):
            for request in (timer_task(action, t) for t in ("deadline", "reminder")):
                assert request.task_id is not None
                if await app.task_store.load_task(request.task_id) is None:
                    await app.create_task(request)


async def watch_pauses(app: CayuApp, stop: asyncio.Event, since: datetime) -> None:
    """Give new pauses the timers they lack, until the worker stops."""

    while not stop.is_set():
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), CHECK_EVERY.total_seconds())
            return
        started = datetime.now(UTC)
        try:
            # Look one interval further back, for a pause that was still being saved.
            await add_missing_timers(app, since - CHECK_EVERY)
        except Exception:
            logger.exception("Could not add missing timers; trying again.")
        else:
            since = started


async def send_reminder(action: PendingActionRecord) -> None:
    """Replace the log line with your email or chat sender."""

    logger.info("Reminder: %s (session %s)", action.title, action.session.id)


async def close_at_deadline(app: CayuApp, action: PendingActionRecord) -> None:
    """Deny the approval or answer the question, and let the session run on."""

    actor = ResolutionActor(subject="timers", source=ResolutionActorSource.SYSTEM)
    if action.kind is PendingActionKind.TOOL_APPROVAL:
        assert action.approval_id and action.round_id and action.tool_call_id
        stream = app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=action.session.id,
                approval_id=action.approval_id,
                tool_round_id=action.round_id,
                tool_call_id=action.tool_call_id,
                decision=ToolApprovalDecision.DENY,
                reason="No decision before the deadline.",
                resolved_by=actor,
            )
        )
    else:
        assert action.input_id
        stream = app.resolve_user_input(
            UserInputResponse(
                session_id=action.session.id,
                input_id=action.input_id,
                answer=NO_REPLY,
                resolved_by=actor,
            )
        )
    async with aclosing(stream) as events:
        async for _ in events:
            pass


async def handle_timer(app: CayuApp, task: Task, worker_id: str) -> None:
    """Run one due timer. A pause someone already resolved needs nothing."""

    outcome = "already_resolved"
    for action in await pending_actions(app.session_store, task.input["session_id"]):
        if action.attention_id != task.input["attention_id"]:
            continue
        if task.input.get("timer", "reminder") == "reminder":
            await send_reminder(action)
            outcome = "reminded"
        else:
            await close_at_deadline(app, action)
            outcome = "closed"
    assert app.task_store is not None
    await complete_managed_task(app.task_store, task, worker_id, {"outcome": outcome})


async def run_timer_worker(
    app: CayuApp, stop: asyncio.Event
) -> int | TaskWorkerIdleResult:
    """`cayu worker timers`; with `--until-idle` it runs what is due and exits."""

    assert app.task_store is not None
    started = datetime.now(UTC)
    await add_missing_timers(app)

    def timers(run):
        return run(
            app,
            app.task_store,
            handle_timer,
            worker_id=f"timers-{socket.gethostname()}-{os.getpid()}",
            query=TaskQuery(type=TIMER),
            # A deadline runs the rest of its session's turn, so let others run beside it.
            concurrency=4,
            # A timer never hands its task to a session, so there is none to look for.
            recover_interrupted_handoffs=False,
            stop=stop,
        )

    if worker_until_idle_requested():
        return await timers(run_task_worker_until_idle)
    watch = asyncio.create_task(watch_pauses(app, stop, started))
    try:
        return await timers(run_task_worker)
    finally:
        watch.cancel()
```

Register the hook in `app.py`, so a pause creates its timers in whichever process the
session pauses:

```diff
--- app.py
+++ app.py
 from operations.completion import register_verified_work
+from operations.timers import PauseTimers
 ...
         app = CayuApp(
             config=runtime.config,
+            runtime_hooks=(PauseTimers(stores.session_store),),
```

Declare the worker in `pyproject.toml`:

```toml
[tool.cayu.workers]
timers = "operations.timers:run_timer_worker"

# The default SQLite store has one writer at a time, so one process is enough.
[tool.cayu.worker_processes]
timers = 1
```

`uv run --no-sync cayu worker timers` keeps running. With `--until-idle` it runs the
timers that are due, exits and prints when the next one is; `cayu cloud init` writes
that form, and Cayu Cloud starts it only then.

The hook creates a pause's timers. The worker adds any that are missing, because the
hook failed or its process died: when it starts it reads every open pause once, and
while it runs it asks the store once a minute which sessions paused since, one indexed
read that returns nothing when none did. A worker run until idle looks only when it
starts, so a pause whose two timers both failed waits for its next start.

The policy and the hook are part of the execution profile, so add them before sessions
wait on people. If the worker dies while a session it continued is running, `cayu serve`
and `cayu worker` end that run once it has no live owner, and your application resumes
the session, as [Waiting for an outside reply](#waiting-for-an-outside-reply) describes.

The spend cap replaces the empty budget module:

```python
# policies/budgets.py
"""Token, cost, time, and operation budget policy extension seam."""

from decimal import Decimal

from cayu.budgets import BudgetLimit, PriceBook, default_price_book

SESSION_SPEND_CAP_USD = "5.00"


def session_spend_cap(pricing: PriceBook | None = None) -> BudgetLimit:
    """Cap one session's estimated model spend, in every process that runs it.

    A model the price book doesn't list is refused rather than run unpriced.
    """

    return BudgetLimit(
        scope="session",
        max_estimated_cost=Decimal(SESSION_SPEND_CAP_USD),
        pricing=default_price_book() if pricing is None else pricing,
    )
```

Pass `budget_limits=(session_spend_cap(),)` on every `RunRequest` your code starts, and
the same cap on a `ResumeRequest`. Sessions started without it, such as from `run.py` or
the web app, have no cap; a `BudgetPolicy` on `CayuApp` caps an agent or the whole
application instead. The bundled price book has no prices for models served through the
Cayu Gateway, so pass `session_spend_cap(await GatewayPrices(provider).priced())` there
(`cayu guide providers`). Those prices change, so keep the price book a session started
with, such as in its metadata, and build the cap of its `ResumeRequest` from that one: a
resume with a different cap is refused.

These tests prove both across a restart. `RestartHarness` stops the app and builds a new
one on the same stores:

```python
# tests/test_restart.py
"""A paused question and its timers survive a restart."""

import asyncio
from datetime import UTC, datetime

from cayu import Message, RunRequest
from cayu.providers import ModelStreamEvent
from cayu.tasks import (
    TaskQuery,
    TaskRescheduleRequest,
    TaskSchedulePolicy,
    run_task_worker,
)
from cayu.testing import RestartHarness

from agents.agent import AGENT
from app import build_app
from operations.timers import TIMER, handle_timer

SCRIPT = [
    [
        ModelStreamEvent.tool_call(
            name="ask_user", arguments={"question": "Which order?"}
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ],
    [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()],
]
REQUEST = RunRequest(
    agent_name=AGENT.name,
    session_id="order",
    messages=[Message.text("user", "Check my order.")],
)


def test_a_reply_after_a_restart_continues_the_session(tmp_path) -> None:
    async def scenario() -> None:
        async with RestartHarness(
            build_app, store_dir=tmp_path, model_script=SCRIPT
        ) as harness:
            paused = await harness.run(REQUEST)
            [question] = paused.pending_user_inputs

            await harness.restart()
            done = await harness.answer_user_input(question, "Order 7.")

            assert done.completed and done.final_text == "Done."

    asyncio.run(scenario())


def test_the_deadline_closes_the_question_after_a_restart(tmp_path) -> None:
    async def scenario() -> None:
        async with RestartHarness(
            build_app, store_dir=tmp_path, model_script=SCRIPT
        ) as harness:
            await harness.run(REQUEST)
            await harness.restart()

            # The pause created both timers, and the task store kept them.
            app = harness.app
            assert app.task_store is not None
            timers = await app.task_store.list_tasks(TaskQuery(type=TIMER))
            by_timer = {task.input["timer"]: task for task in timers}
            assert sorted(by_timer) == ["deadline", "reminder"]

            # The harness has no clock control, so move the deadline to now.
            deadline = by_timer["deadline"]
            assert deadline.schedule is not None
            await app.reschedule_task(
                TaskRescheduleRequest(
                    task_id=deadline.id,
                    operation_id="test-expire-now",
                    expected_revision=deadline.schedule.revision,
                    available_at=datetime.now(UTC),
                    policy=TaskSchedulePolicy(),
                )
            )
            await run_task_worker(
                app,
                app.task_store,
                handle_timer,
                worker_id="test-timers",
                query=TaskQuery(type=TIMER),
                max_tasks=1,
            )

            settled = await app.task_store.load_task(deadline.id)
            assert settled is not None and settled.result == {"outcome": "closed"}
            assert await harness.pending_actions("order") == ()
            session = await app.session_store.load("order")
            assert session is not None and session.status.value == "completed"

    asyncio.run(scenario())
```

```python
# tests/test_spend_cap.py
"""The session's spend cap counts every process and stops the next step."""

import asyncio
from decimal import Decimal

from cayu import EventType, Message, RunRequest
from cayu.budgets import ModelPrice, PriceBook
from cayu.providers import ModelStreamEvent
from cayu.sessions import SessionStatus
from cayu.testing import RestartHarness

from agents.agent import AGENT
from app import build_app
from configuration import configured_model
from policies.budgets import SESSION_SPEND_CAP_USD, session_spend_cap

# Each turn costs $3 at this price: $20 per million tokens, 150,000 tokens.
PRICES = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="scripted",
            model=configured_model(),
            match="exact",
            input_per_million=Decimal("20"),
            output_per_million=Decimal("20"),
        ),
    )
)
ASK = [
    ModelStreamEvent.tool_call(name="ask_user", arguments={"question": "Which order?"}),
    ModelStreamEvent.completed(
        {
            "finish_reason": "tool_calls",
            "usage": {"input_tokens": 100_000, "output_tokens": 50_000},
        }
    ),
]


def test_the_cap_counts_spend_from_before_a_restart(tmp_path) -> None:
    request = RunRequest(
        agent_name=AGENT.name,
        session_id="capped",
        messages=[Message.text("user", "Check my order.")],
        budget_limits=(session_spend_cap(PRICES),),
    )

    async def scenario() -> None:
        async with RestartHarness(
            build_app, store_dir=tmp_path, model_script=[ASK, ASK]
        ) as harness:
            paused = await harness.run(request)
            [question] = paused.pending_user_inputs
            await harness.restart()

            # $3 before the restart and $3 after it pass the $5 cap.
            stopped = await harness.answer_user_input(question, "Order 7.")

            assert stopped.status is SessionStatus.INTERRUPTED
            [reached] = [
                e for e in stopped.events if e.type == EventType.SESSION_LIMIT_REACHED
            ]
            assert Decimal(str(reached.payload["maximum"])) == Decimal(
                SESSION_SPEND_CAP_USD
            )
            # The step that reached the cap asked again, but its tool never ran.
            assert stopped.pending_user_inputs == ()

    asyncio.run(scenario())
```

Then run `uv run --no-sync pytest` and `uv run --no-sync cayu check --fail-on warning`.
