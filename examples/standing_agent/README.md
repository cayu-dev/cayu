# Follow one issue across a restart

From the repository root, use a Python environment with Cayu's development
dependencies. Pick a new state directory and keep it in place between commands.

```sh
PYTHONPATH=src python examples/standing_agent/run.py start ./issue-state
PYTHONPATH=src python examples/standing_agent/run.py resume ./issue-state
```

Both commands run offline. `DemoModelProvider` scripts a real `set_reminder`
tool call. A local sender signs a fixture with an ephemeral key. The receiver
checks the raw bytes before parsing the message or trusting the delivery ID.
`FakeGitHub` answers the connector locally. No server or credentials are needed.

* `start` opens the conversation, schedules a daily check, and handles a signed
  update. The host calls `comment_once` after the update completes. Look for
  `created` and one write. The process exits with a reminder and a check due.
* `resume` handles a later message first. The repeated webhook returns the
  original turn's completion ID. The fresh client finds the marker under the
  same author and reports `found` with zero writes. The daily check and the
  reminder each enqueue another turn. The series queues its next occurrence.

Compare `session_instance_id` across turns and inspect `comments.jsonl`.
The file holds the fake issue's comment history. The marker identifies one
acknowledgement for the scoped event. This demonstrates sequential replay.
Concurrent writers can race, and a real remote service can delay visibility.

## Host choices

See [Standing agents](../../docs/standing-agents.md) for queue ordering, recovery and approved tool changes.

The issue path is the **thread key**. A delivery ID identifies one input
within the agent's scope. Reuse it only for the exact same input. The host
supplies stable task and session store namespaces, caller and access scope,
and reminder namespace. Here those come from a private SQLite path, a single
local operator and one issue. Only one process writes at a time. No other
writer can replace the root between checking its incarnation and enqueueing.
A shared host must authorize each route and protect that check through commit.

`sleep_until` parks a turn until its wake. A reminder lets the turn finish
and schedules a new message. Here the reminder is due immediately so the demo
needs no timer. The first process deliberately leaves its queue alone. The
daily series uses `FIRE_ONCE` to coalesce missed checks.

Each worker invocation handles at most one item from a selected queue. A
service must keep running workers for all three queues or restart them when
work is due. Keep the same registration, provider identity, SQLite file and
task steps. Let expired leases go through worker recovery. Inspect fenced or
uncertain work before retrying. A worker admitting a turn does not prove
that it finished. The example stops if it cannot verify completion.

A busy or paused thread can defer delivery. Answer an open question or settle
an approval through the pending action, then let the worker reconcile the
original turn. A new message cannot answer a question, grant approval or
clear an interruption. This demo shows a clean process restart only.
