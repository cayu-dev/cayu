# An Agent's own email

`cayu.connectors.email` lets an Agent send mail as its own address, and take, list and read the
mail it received. The hosting service keeps the address, the mail, the list of senders allowed to
write to it and the sending limits. The Agent calls it through a connection slot and holds no mail
credential. It needs a Cayu Cloud that serves agent email; for a test or a laptop there is
[a fake](#testing-with-a-fake-email).

```python
from cayu.approvals import ToolArgumentReview
from cayu.connectors import email

app.register_agent(
    spec,
    tools=email.tools(include_writes=True),
    tool_policy=email.approval_policy(),
)
review = ToolArgumentReview(email.review_fields())
```

Registering the tools declares the slot `email` for the connector `agent-email`, with the scopes
the chosen tools need: `mail:read`, and `mail:send` for `email_send`. The declaration is what gives
the Agent its address, so nobody binds this slot. An application that uses only the client declares
the slot itself:

```python
app.require_connection("email", connectors=("agent-email",), scopes=("mail:send", "mail:read"))
```

Each part works alone: the client without the tools, the tools without the approval policy.

## Tools

`email.tools(client=None, slot="email", *, include_writes=False)`. The last two come only with
`include_writes=True`.

| Tool | Does | Effect | Needs approval |
| --- | --- | --- | --- |
| `email_take_mail` | Confirms the ids in `confirm`, then answers the waiting mail, oldest first, with its new text | idempotent | No |
| `email_list_mail` | Mail sent and received, newest first, without its text, by `direction`, `state`, `thread_id` or `search`; paged with `limit` and `cursor` | none | No |
| `email_read_mail` | One message by `message_id`: its new text, or with `full_text` all of it | none | No |
| `email_send` | Sends `text` to `to`, with `subject`, `cc`, `html`, `attachments` and `in_reply_to` | external | Yes |
| `email_propose_sender` | Asks a person to let an `address` write to the Agent, with a `reason` | idempotent | No: a person decides it |

- **Taking mail.** A message waits until a session confirms it. `email_take_mail` never confirms
  what it is answering, since a run can stop before the answer is kept: the model confirms on its
  next call, and until then the mail comes back. A message another session confirmed first has the
  outcome `already_picked_up` and is left to that session. When the confirm succeeds and reading the
  waiting mail then fails, the error still holds each outcome in `confirmed`. Nothing polls: the tool
  asks when the model calls it.
- **Untrusted content.** Anyone allowed to write decides what a mail says, so the three reading
  tools declare `untrusted_content_source`. Name them as taint sources of a `TaintAwareToolPolicy`
  to guard the Agent's external tools; `cayu check` reports them otherwise. `sender_proven` says
  whether the sending address was proven. A mail is never a person's approval or answer.
- **Approval.** `email.approval_policy(inner)` asks before each send, naming its recipients
  (`Send an email to ana@example.com, with a copy to ben@example.com.`), and leaves every other
  decision to `inner`. `email.review_fields()` shows the approver every argument. An attachment is
  shown as its path, and the file is read when the message is sent, after the approval.
- **Attachments** are paths in the session's workspace. They are read no further than the limits
  the service answers in its settings, in as many reads as the workspace needs, and a message over
  them is refused unsent. A file that holds
  one of the session's secrets is sent with the secret redacted, as every tool reads it, and is refused
  when it can't be read whole that way.
- **Session.** A send and a confirm name the calling session and its store's identity
  (`ToolContext.session_store_identity()`), which is how a reply finds the session again. No
  argument can set it.
- **Small answers.** An answer holds as many whole messages as fit in about 60 KiB. The mail left
  out of `email_take_mail` still waits (`more: true`), and `email_list_mail` ends its page earlier,
  with a `next_cursor` that starts after it. A single message that doesn't fit is cut, with
  `shortened: true` and each text's whole size in `new_text_bytes` or `text_bytes`. Code reads the
  rest, and attachments, with `read_content`.

### A send happens once

`email_send` is `external`: Cayu never runs a call of it again on its own. The message is sent under
a key that is a digest of the call's idempotency key, and the service records it under that key
before it hands the message over. When the answer is lost, the tool makes the same send again under
the same key, which answers the message already recorded or sends it for the first time, never
twice. If that settles nothing, it does so once more 25 seconds later, the longest the service works
on one call.

An answer whose `error` is `send_unconfirmed` or `send_unknown` has `ambiguous: true`: the message
may have gone, and a new call, which has another key, could deliver it twice. After any other error
the call sent nothing, so the model may correct what was refused and call `email_send` again.

When a restart leaves the call unknown, the tool's reconciler looks the same key up
(`reconcile_tool_effect` with `lookup=True`) and completes the call if the message was sent. Finding
nothing proves nothing, since a send still on its way can be recorded afterwards, so the call then
stays unknown for a person to settle, or for a later lookup; see the
[tool-effects guide](../src/cayu/guides/tool-effects.md#register-a-reconciler).

## From code

`email.EmailClient(client=None, slot="email")` makes the same calls from a workflow or a task
handler, with no model in between. Answers are the service's JSON, so a field added later is there
too.

```python
client = email.EmailClient()
answer = await client.send(
    ["ana@example.com"],
    "Your report",
    "It is attached.",
    key=f"weekly-report:{week}",
    attachments=[email.EmailAttachment("report.pdf", "application/pdf", report)],
)
page = await client.waiting()
```

| Method | Answers |
| --- | --- |
| `settings()` | The address, display name, allowed senders, sending state and limits |
| `send(to, subject, text, *, key, cc=(), html=None, attachments=(), in_reply_to=None, session=None)` | `{"replayed", "message"}` |
| `find_send(key)` | The message recorded under `key`, or None when there is none yet |
| `waiting(*, limit=None, cursor=None)` | `{"items", "next_cursor"}`, oldest first |
| `confirm(messages, session)` | Each message's outcome |
| `list_messages(*, direction=None, state=None, thread_id=None, search=None, limit=None, cursor=None)` | `{"items", "next_cursor"}`, newest first |
| `read_message(message_id, *, include_text=False)` | One message |
| `read_content(message_id, part, *, offset=0)` | An `EmailContent`: the bytes of `new_text`, `text`, `html` or an attachment's id; go on from `next_offset` |
| `propose_sender(address, reason=None)` | The proposal, with its `state` |

- **The key.** `key` is required. The same key with the same message sends nothing more and answers
  the message as it stands, with `replayed` true; with another message it is refused
  (`send_key_reused`). Name the thing that must be sent once, not the attempt.
- **A session** is `{"id", "store_id"}`, the store's identity being
  `await app.session_store.read_store_identity()`. Confirm mail once it is part of what the session
  keeps, not when it is fetched.
- **Errors.** A failure raises `email.EmailError`: `code` is the refusal's, `detail` what else it
  held (`field`, `maximum`, `recipients`, `resets_at`, and `refused_by` with who can change it), and
  `retry_after` the seconds to wait. A refusal means that the refused call sent nothing, for a code
  this release doesn't know too; an earlier call with the same key may have. Only a send whose
  answer was lost is `ambiguous`: send it again with the same key and the same message, which is
  safe however often.
- **Never change the key** of a send that went unanswered, also when a repeat of it is then refused:
  the message could go twice. A send refused the first time sent nothing, so its message may go
  under any key. `find_send` answering None doesn't prove that nothing was sent, since a send still on its
  way can be recorded afterwards.
- **States.** A sent message is `sending`, `sent` or `unknown`: it may have gone, and is never sent
  again. Treat a state you don't know as one that proves nothing.

| Code | What it says |
| --- | --- |
| `connection_unbound`, `mail_not_declared` | The running release doesn't declare email on the slot |
| `mail_off` | This Cayu Cloud has no mail; its operator turns it on |
| `scope_not_allowed` | The slot's declaration lacks the scope the call needs |
| `mail_invalid` | The argument `detail["field"]` names is missing or malformed |
| `mail_over_limit`, `request_too_large` | The message has too many recipients or is too large |
| `mail_sending_paused` | Sending is paused, for `detail["reason"]` |
| `recipient_suppressed` | A recipient bounced or complained before; nothing went to the others either |
| `mail_daily_cap_reached` | The day's messages are used up, until `detail["resets_at"]` |
| `mail_rejected` | The message was refused for good, for `detail["reason"]` |
| `mail_unavailable` | A temporary failure: repeat it with the same key |
| `mail_message_not_found` | The Agent has no such message |
| `send_key_reused` | An earlier call with this key sent another message, `detail["message_id"]` |
| `senders_in_code` | The allowed senders are written in the application's code, so none can be proposed |

## Events

A Cayu Cloud that serves agent email sends the Agent an event when something happens to its mail,
through the same slot. A handler makes each one a task:

```python
from cayu.tasks.creation import TaskCreate

app.on_connection_event(
    "email", events=["mail.new"], task=TaskCreate(type="read-mail", assigned_agent_name="desk")
)
```

| Event | What happened |
| --- | --- |
| `mail.new` | A mail arrived and waits to be taken |
| `mail.reply` | A mail arrived that answers one a session sent |
| `mail.bounced` | A recipient won't get a message the Agent sent |
| `mail.complained` | A recipient reported a message the Agent sent as unwanted |

`mail` takes all four. The slot declares the events its handlers name, and only those are sent, so an
Agent without a handler for `mail.new` isn't woken: the mail waits until a session takes it. An
event is delivered as every
[event through a connection](cayu-cloud.md#webhooks-cayu-cloud-verifies) is, one task for each however often it is sent.
It says what happened and to which message, never a subject, an address or text: its JSON is the
`body` of the task's input, with the `event`, its `event_id` and the `message`'s `id`, which
`read_message` reads. Answering an event with an error leaves its mail waiting.

## Testing with a fake email

`cayu.connectors.email.testing.FakeEmail` is a connection client that answers every call from
memory, with the service's refusals, and sends nothing. Give it where a client goes:

```python
from cayu.connectors import email
from cayu.connectors.email.testing import Call, FakeEmail, SentEmail

fake = FakeEmail(senders=["ana@example.com"])
message_id = await fake.receive("ana@example.com", "Is Tuesday good?", subject="Meeting")
await run_desk(email.tools(fake, include_writes=True))  # or fake.client()
[sent] = fake.sent
assert sent.to == ("ana@example.com",) and sent.in_reply_to == message_id
```

- **Arriving mail.** `await receive(sender, text, *, subject, new_text, html, attachments,
  in_reply_to, sender_proven, automatic, ...)` puts in a mail and answers its id. It is let in as
  the service would: from a proven sender on `senders`, or a proven sender answering mail that was
  sent to them. Any other is in `held` until `await release(id)`. Received mail waits to be taken;
  no event is delivered to the application's handlers.
- **Sent mail.** `sent` holds each `SentEmail` as it was given, attachments included, and
  `message(id)` is any message as it stands. `bounce(id, recipient)` marks a recipient bounced, or
  with `complained=True` complained, and later sends to them are refused. `send_state = "unknown"`
  makes sends end in that state.
- **Refusals.** Set what causes one: `daily_cap`, `paused`, `suppressed`, `max_recipients`,
  `max_message_bytes`, `scopes`, `declared`, `mail_on`, `senders_in_code`. For any other,
  `refuse(code, method, path, status=, detail=, retry_after=, times=)` refuses the next matching
  calls (`method` and `path` are globs).
- **Lost answers.** `lose_answer(carried_out=True)` sends the next message and loses the answer;
  with `carried_out=False` it never arrives.
- **Proposals** are in `proposals`; `decide(address, allow=True)` settles one as an admin does.
- **Recording.** `requests` holds every `Call`, those refused included.
