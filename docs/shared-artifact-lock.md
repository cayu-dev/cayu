# Order local artifact writes across machines

The default file lock protects processes sharing one kernel and temporary
directory. On a shared mount, use the same explicit store ID, PostgreSQL
database and schema in every process. Stop old writers before enabling the
lock. Check that the root is complete and the mount shows each client's own
writes immediately. An inconsistent root cannot supply the initial inventory.

```python
from cayu.artifacts import LocalArtifactStore
from cayu.artifacts.locking import PostgresArtifactLock

lock = PostgresArtifactLock(database_url)
lock.initialize()
store = LocalArtifactStore(root, store_id="shared-files", shared_lock=lock)
```

Run `initialize()` once as the schema owner. It creates the optional
`artifact_publication_locks` table. Give the application SELECT, INSERT and
UPDATE access. Keep this table as long as the root is in service. An application
with restricted access omits the initialization call. Budget one additional
connection per active lock instance, separate from the application pool.
Connect directly or use session pooling. Transaction pooling cannot keep
the advisory lock across the owner commit. Reuse one instance per process. File operations run on their own threads.

The lock serializes publication, pins, deletion and session closure. It
checks a digest of the unfiltered inventory, pin names and closure records
against the last writer's observation. A stale mount can therefore refuse
a mutation until its view catches up. Each operation scans the root before
and after work. For large inventories, prefer an object store. Ordinary
reads can still see the mount's cached view.

A database disconnect during a file operation leaves a durable owner.
Competing mutations fail until recovery, even if the transaction has ended.
If this happens, stop all writers, verify the old process can no longer
mutate the volume, inspect the root and its claims, and verify every mount
has converged. Repair any incomplete operation before recording that inspected
inventory. Never use this to accept a stale listing.

```python
lock.reconcile(store.id, store.ownership_fingerprint, writers_stopped=True)
```

A custom `ArtifactLock` supplies a synchronous `hold(store_id, fingerprint)`
context manager. It must exclude other owners until all file operations
have stopped, reject stale views and retain exclusion on ambiguous failure.
