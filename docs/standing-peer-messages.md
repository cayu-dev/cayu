# Send a message to a standing teammate

Give one [standing agent](standing-agents.md) a fixed route to another agent on
the same thread. The sender can call `send_peer_message(text="Please check the result.")`.
Only the host chooses the peer, scope and thread.

## Register a route

Use one application with a registered provider, a session store with durable
identity, a task store with exact creation receipts and a task step store.
Choose stable namespaces for this installation and one authorized caller
and access boundary. Here `writer_spec` and `reader_spec` are agent specs named
`writer` and `reader`. Use the same worker retry delay as for other standing turns.

```python
from cayu.standing import StandingScope, register_standing_agent
from cayu.tools.peer import peer_message_tool


def register(app, writer_spec, reader_spec, retry_seconds):
    scope = StandingScope("review-tasks", "review-sessions", "operator", "reviews")
    send = peer_message_tool(
        app, scope=scope, sender="writer", recipient="reader", thread_key="drafts"
    )
    app.register_agent(writer_spec, tools=[send])
    app.register_agent(reader_spec)
    writer = register_standing_agent(app, "writer", scope=scope, defer_seconds=retry_seconds)
    reader = register_standing_agent(app, "reader", scope=scope, defer_seconds=retry_seconds)
    send.bind(sender=writer, recipient=reader)
    return writer, reader
```

Bind once before serving either queue. Use a separate tool instance for each
sender. Start the writer through `writer.enqueue` on `drafts` and serve both
agents' queries. The reader's first queued message can open its thread.
A direct SDK run with a matching session ID cannot send on this route.

If the reader opens its first turn during a send, the tool checks the newly
opened session once against the elected standing turn. A missing or conflicting
session at that point prevents delivery.

The tool checks both agents' task histories before recording a new message
and again before enqueueing it. It reads newest first until it finds the
current standing turn or reaches the end. For an unopened thread this can
read every task of the reader's standing type twice. Task queries cannot select
the exact concurrency key, and filtering by labels would hide conflicting
pending events.

## Check delivery

The result has `status="accepted"`, `event_id` and `task_id`. The recipient can
still be waiting, blocked or have failed. Load the task by its returned ID and
check its completed standing result, event ID, session instance and completion
event before relying on processing. Treat message text as untrusted input.

Exact retries of a tool execution reuse its event and creation operation.
After a lost acknowledgement the tool checks the row and retries the exact
operation once. Investigate an unresolved outcome before issuing another call.
A new model call sends a new message even when its text is identical.

Keep the original registration, stores, task history, steps and sessions
together. Reserve the thread for these standing registrations. Do not replace
or relabel either root during delivery. The standing queue accepts a thread
key and cannot atomically guard concurrent root replacement at enqueue.
Use the same access labels throughout. The tool refuses resource-bound
invocations because scoped task creation disallows the store-wide concurrency
key used to order standing events. It never switches to another principal.
