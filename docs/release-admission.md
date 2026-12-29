# Drain a release across processes

Use one shared admission database and scope per deployment. Every worker,
server and recovery process in the deployment needs this configuration.
Give each release a distinct ID and each process a unique incarnation ID
that its supervisor can match to a confirmed exit. A restarted process
gets a new ID.

```python
from cayu import CayuApp
from cayu.runtime.release_admission import ReleaseAdmission

gate = ReleaseAdmission(
    database_url, backend="postgres", scope="service",
    release=release_id, process=process_instance,
)
app = CayuApp(release_admission=gate)
```

For SQLite, use a shared persistent file path and `backend="sqlite"`.
Use a direct PostgreSQL DSN with the same schema on every connection.
The controller calls `gate.initialize()` once with permission to create
the optional `release_admissions` and `release_holders` tables. A fresh
scope accepts nothing. Initialization never selects a release.

## Controller

The deployment controller owns selection. Keep the revision returned by
each operation. Refuse stale commands even if the release name matches
again. These calls do blocking database work, so use a thread in async code.

```python
revision = old.accept(revision=old.status().revision)
paused = old.drain(revision=revision)
status = old.status()
# After inspecting outstanding work, choose the replacement.
selected = replacement.accept(revision=paused)
```

To cancel the deployment while paused, call `old.accept(revision=paused)`
instead. To switch without a pause, select the replacement with the current
revision. That transaction also begins draining the old release. A process
whose worker loop exited needs to start its loop again when reselected.

Every new admitted application operation and worker step locks the same
selection row as a drain. SQLite uses a write transaction. A successful
admission records a unique ticket before the operation starts. Work already
inside the operation can finish, including nested calls, result publication,
tool reconciliation and lease cleanup. A child that entered before the
parent finished keeps the ticket until it finishes. Independent worker polls
require fresh tickets. New application calls raise
`ApplicationAdmissionsSealed` while draining. Queuing remains available.
Direct calls to low-level stores do not pass through the application gate.

`status()` reports the selected release, revision, this release's state
(`accepting`, `draining` or `finished`) and its outstanding tickets,
processes and operation names. Finished means no admitted operations remain
for this unselected release. Use normal application shutdown to drain
local cleanup before terminating a process. A deployment deadline does
not erase tickets or authorize replay of an effect.

A crashed process or ambiguous commit can leave a ticket. After confirming
that the exact process has stopped, call
`old.reconcile(holder, process_stopped=True)` for each of its observed
holders. This retires only that ticket. Task and session recovery still
settle their own records. Never infer process death from a lost connection,
a missed heartbeat or a deadline.

Cloud drain polling and operating system signals can still request local
shutdown. They do not change the stored selection. Have the controller
start the shared drain before waiting for processes to exit.

When the final ticket deletion loses its database connection, the operation
keeps its original result. The process records the finished ticket locally,
logs a warning and retries deletion on its next admission or status check.
Call `gate.retry_cleanup()` on that same instance to retry explicitly.
Another process continues to see the holder until the deletion succeeds.

A replacement server can start before it is selected. Settings and model
configuration can load and previously requested interruptions can settle.
Configured startup recovery waits for selection before scanning a page.
Registered watchers wait between polls while unselected. A watcher already
delivering an event keeps its ticket through settlement even if its caller
stops waiting.
