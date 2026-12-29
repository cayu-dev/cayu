"""Cross-backend schema versioning + migration model.

Backend-agnostic core: the revision history, the additive/breaking compatibility
model, and the validate/plan logic. Backend adapters (SQLite, Postgres) own the
DDL execution, the ``cayu_schema_migrations`` table CRUD, and the coordination lock;
they read this module's revision list and reuse :func:`validate` / :func:`pending`.

Compatibility model:

- Every revision is ``additive`` (forward-compatible — only adds tables/columns/
  indexes; older binaries keep working because the stores select explicit columns)
  or ``breaking`` (rename/drop/retype/semantic change).
- Each revision records a ``compatible_from`` floor: the oldest app revision that
  can still operate against a database at that revision. An additive revision
  inherits the prior revision's floor; a breaking revision raises it.
- The floor rises no higher than :data:`ROLLBACK_REVISION`, the newest revision the
  previous minor release shipped, so redeploying that release rolls a deploy back.
  A change older binaries can't keep up with ships with the floor unchanged, and a
  breaking revision in the next minor release raises the floor to it. A revision
  whose data older readers would misread at once raises the floor at once and
  names why in ``floor_exception``.
- ``validate`` passes iff ``app_latest >= db.compatible_from`` (binary new enough
  for the DB) and ``db.revision >= app_min_supported`` (DB not ancient).

Any change that adds or modifies a SQLite storage revision must regenerate the
packaged schema snapshot by running ``uv run python scripts/generate_sqlite_schema.py``.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from cayu.storage._accounting_schema import INTERRUPTED_ACCOUNTING_REVISION
from cayu.storage._artifact_index_schema import ARTIFACT_INDEX_REVISION
from cayu.storage._budget_amount_schema import BUDGET_AMOUNT_REVISION
from cayu.storage._budget_set_amount_schema import SET_BUDGET_AMOUNT_REVISION
from cayu.storage._cost_checkpoint_schema import COST_CHECKPOINT_REVISION
from cayu.storage._dispatch_order_schema import DISPATCH_ORDER_REVISION
from cayu.storage._eval_view_summary_schema import EVAL_VIEW_SUMMARIES_REVISION
from cayu.storage._event_chain_schema import EVENT_CHAIN_REVISION
from cayu.storage._event_watcher_schema import EVENT_WATCHER_QUERY_REVISION
from cayu.storage._external_content_schema import EXTERNAL_CONTENT_REVISION
from cayu.storage._failed_session_look_schema import FAILED_SESSION_LOOK_REVISION
from cayu.storage._interrupted_session_work_schema import INTERRUPTED_SESSION_WORK_REVISION
from cayu.storage._kept_external_run_schema import KEPT_EXTERNAL_RUNS_REVISION
from cayu.storage._knowledge_erasure_schema import KNOWLEDGE_ERASURE_REVISION
from cayu.storage._knowledge_evidence_schema import CONTRADICTING_EVIDENCE_REVISION
from cayu.storage._knowledge_lookup_schema import KNOWLEDGE_LOOKUP_TOTALS_REVISION
from cayu.storage._knowledge_maintenance_erasure_schema import (
    KNOWLEDGE_MAINTENANCE_ERASURE_REVISION,
)
from cayu.storage._knowledge_session_index_schema import KNOWLEDGE_SESSION_INDEX_REVISION
from cayu.storage._knowledge_validity_schema import (
    KNOWLEDGE_CHECK_RENEWALS_REVISION,
    KNOWLEDGE_CONFIRMER_REVISION,
    KNOWLEDGE_VALIDITY_REVISION,
)
from cayu.storage._notice_schema import (
    EARLIER_NOTICES_REVISION,
    NOTICE_DETAILS_REVISION,
    NOTICE_REVISION,
    NOTICE_TEXT_AUDIENCE_REVISION,
)
from cayu.storage._recall_delivery_entry_schema import RECALL_DELIVERY_ENTRY_REVISION
from cayu.storage._redundant_index_schema import REDUNDANT_INDEX_REVISION
from cayu.storage._request_charge_schema import CHARGE_BY_HAND_REVISION, REQUEST_CHARGE_REVISION
from cayu.storage._schema_errors import SchemaError
from cayu.storage._session_list_index_schema import (
    ENVIRONMENT_ACTIVITY_INDEX_REVISION,
    SESSION_LIST_INDEX_REVISION,
)
from cayu.storage._session_summary_schema import SESSION_SUMMARY_REVISION
from cayu.storage._single_worker_schema import SINGLE_WORKER_REVISION
from cayu.storage._task_first_start_schema import TASK_FIRST_START_REVISION
from cayu.storage._task_index_schema import TASK_INDEX_REVISION
from cayu.storage._task_progress_schema import TASK_PROGRESS_NOTE_REVISION, TASK_PROGRESS_REVISION
from cayu.storage._task_series_schema import TASK_SERIES_REVISION
from cayu.storage._task_worker_stop_schema import TASK_WORKER_STOP_REVISION
from cayu.storage._tool_call_preauthorization_schema import TOOL_CALL_PREAUTHORIZATION_REVISION
from cayu.storage._trace_event_schema import TRACE_EVENTS_REVISION
from cayu.storage._usage_projection_schema import (
    HOSTED_SEARCH_BILLING_REVISION,
    USAGE_PROJECTION_REVISION,
)
from cayu.storage._workspace_claims import WORKSPACE_CLAIMS_REVISION

# Prefix for every Cayu-owned table, so Cayu state never collides with an app's own
# tables in a shared database.
TABLE_PREFIX = "cayu_"

#: Name of the migration-bookkeeping table (already prefixed).
MIGRATIONS_TABLE = f"{TABLE_PREFIX}schema_migrations"


class RevisionKind(StrEnum):
    """Whether a revision keeps older binaries working (additive) or not (breaking)."""

    ADDITIVE = "additive"
    BREAKING = "breaking"


class SchemaMode(StrEnum):
    """How a store reconciles its code schema with the database at startup."""

    #: Create the baseline schema if the database is empty; otherwise validate.
    #: Default for SQLite / in-memory (dev, tests, local).
    CREATE = "create"
    #: Check compatibility only; never run DDL. Default for production Postgres.
    VALIDATE = "validate"
    #: Apply pending forward revisions under the backend lock, then validate.
    #: The explicit deploy step.
    MIGRATE = "migrate"


@dataclass(frozen=True)
class Revision:
    """One schema revision in the append-only history."""

    revision: int
    kind: RevisionKind
    #: Oldest app revision that can operate against a DB at this revision.
    compatible_from: int
    #: Why this revision raises the floor above :data:`ROLLBACK_REVISION`, so the
    #: previous minor release can't open a migrated database. Empty for every
    #: revision that keeps the one-minor rollback.
    floor_exception: str = ""


# Append-only migration history. Greenfield baseline = revision 1 (the full current
# schema). Future schema changes append a Revision here; an additive one keeps
# ``compatible_from`` at the prior value, a breaking one raises it, no higher than
# ROLLBACK_REVISION unless it names a floor_exception.
REVISIONS: tuple[Revision, ...] = (
    Revision(revision=1, kind=RevisionKind.BREAKING, compatible_from=1),
    # Revisions 2-6 are purely additive (new tables/columns/indexes only): they
    # add cayu_session_labels (2), cayu_event_watcher_state (3), the task
    # worker/lease columns (4), the task status_reason/payload columns (5), and
    # the knowledge tables (6). Older binaries keep working because the stores
    # select explicit columns, so each inherits revision 1's floor rather than
    # raising it.
    Revision(revision=2, kind=RevisionKind.ADDITIVE, compatible_from=1),
    Revision(revision=3, kind=RevisionKind.ADDITIVE, compatible_from=1),
    Revision(revision=4, kind=RevisionKind.ADDITIVE, compatible_from=1),
    Revision(revision=5, kind=RevisionKind.ADDITIVE, compatible_from=1),
    Revision(revision=6, kind=RevisionKind.ADDITIVE, compatible_from=1),
    Revision(revision=7, kind=RevisionKind.ADDITIVE, compatible_from=1),
    # Budget ledger DDL moves into the migration machinery and the table is
    # renamed to the cayu_ prefix (breaking: rename + ownership change).
    Revision(revision=8, kind=RevisionKind.BREAKING, compatible_from=8),
    # Drop the redundant cayu_events.event_json column: the full serialized Event
    # duplicated the individual indexed columns plus payload_json (write
    # amplification + unbounded growth). The store now reconstructs Events from
    # those columns, so an older binary that still SELECTs event_json can no
    # longer read the table (breaking: floor rises to itself).
    Revision(revision=9, kind=RevisionKind.BREAKING, compatible_from=9),
    # Add cayu_sessions.event_seq, a per-session monotonic counter, so the
    # Postgres append path reserves session_order values with a single
    # UPDATE ... RETURNING instead of a SELECT ... FOR UPDATE + COALESCE(MAX())
    # scan on the hottest write path. How session_order is assigned is now
    # welded to that counter: a pre-10 binary appending via MAX() would leave
    # the counter stale, so a rev-10 binary must not share the database with one
    # (breaking: floor rises to itself). SQLite is single-connection-serialized
    # and keeps MAX(); the revision carries no SQLite DDL.
    Revision(revision=10, kind=RevisionKind.BREAKING, compatible_from=10),
    # Add cayu_event_watcher_dead_letters: a durable, replayable record per event
    # that exhausted its delivery attempts, replacing the lossy single
    # dead_lettered_count counter + overwritten last_error on the watcher state.
    # Purely additive (new table only) — older binaries never touch it and keep
    # working, so the floor stays at revision 10's compatible_from.
    Revision(revision=11, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Add cayu_knowledge_embeddings.embedding_space_version (Postgres/pgvector only; SQLite has no
    # embeddings table, so this revision carries no SQLite DDL). Purely additive (a nullable-with-
    # default column), so the floor stays at revision 10's compatible_from and older binaries keep
    # working.
    Revision(revision=12, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Add cayu_events.insert_xid so Postgres cross-session event consumers can
    # avoid advancing an after_sequence cursor past events inserted by still-open
    # transactions. This is a Postgres-only additive DDL revision; SQLite has no
    # DDL for it and older SQLite DBs remain compatible with this binary.
    Revision(revision=13, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Activity timestamps and run epochs are additive columns. New SessionStore
    # implementations still require this revision before use, while older binaries
    # can continue operating against the expanded schema.
    Revision(revision=14, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Index durable interruption-cascade markers so server startup discovers
    # recoverable roots without scanning every historical interrupted session.
    Revision(revision=15, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Index a session's durable global event sequence so newest-first history
    # pages and exclusive before_sequence cursors do not scan other sessions.
    Revision(revision=16, kind=RevisionKind.ADDITIVE, compatible_from=10),
    # Persist bounded-query metadata beside checkpoint state and relevant event
    # rows, then index checkpoints and normalized event identifiers. The deploy
    # migration backfills explicit readiness markers in resumable committed
    # batches. Every checkpoint and event writer must maintain that metadata
    # atomically, so pre-17 binaries must not write against a revision-17 database.
    Revision(revision=17, kind=RevisionKind.BREAKING, compatible_from=17),
    # Normalize terminal durable-operation records out of checkpoint state.
    # Completion now atomically updates the checkpoint, appends events, and
    # writes the replay record, so older writers must not share this schema.
    Revision(revision=18, kind=RevisionKind.BREAKING, compatible_from=18),
    # Durable queued session input adds a runtime-required table and changes the
    # session terminalization contract. A pre-19 worker can otherwise complete a
    # session after a revision-19 process accepts queued input, permanently
    # stranding that input. Raise the compatibility floor so mixed-version
    # session workers cannot share a revision-19 database.
    Revision(revision=19, kind=RevisionKind.BREAKING, compatible_from=19),
    # Persist one delivery handoff beside every new runtime event so budget and
    # sink fan-out can resume after a process loss. Revision-20 writers insert
    # it in the event transaction; older writers ignore the new table and keep
    # their existing live fan-out, so the schema remains additive and preserves
    # revision 19's compatibility floor.
    Revision(revision=20, kind=RevisionKind.ADDITIVE, compatible_from=19),
    # Budget reservations now persist the provider billing identity used for
    # admission, and model.completed usage payloads add billing/cache dimensions
    # that pre-21 readers reject. The SQL is additive, but the durable event
    # contract is not safe for mixed-version readers, so raise the compatibility
    # floor and block rolling deploys or app-only rollbacks across this revision.
    Revision(revision=21, kind=RevisionKind.BREAKING, compatible_from=21),
    # MCP manifest authorization now depends on a store-atomic accepted
    # baseline. Pre-22 workers do not maintain that state, so mixed-version
    # session workers could silently bypass drift policy.
    Revision(revision=22, kind=RevisionKind.BREAKING, compatible_from=22),
    # Execution-unit identities make budget reservations attributable to one
    # exact effective limit, logical model step, and provider attempt. Reservation
    # ids also become permanent ledger-wide reconciliation keys: a non-cascading
    # ownership registry claims each id before publication, while a unique event
    # index prevents concurrent sessions from publishing the same id. All writers
    # must maintain these invariants, so mixed-version workers are unsafe.
    Revision(revision=23, kind=RevisionKind.BREAKING, compatible_from=23),
    # Add the composite direct-child traversal index used by bounded workflow
    # topology reads. The index is purely additive and older revision-23
    # binaries continue to operate against the expanded schema.
    Revision(revision=24, kind=RevisionKind.ADDITIVE, compatible_from=23),
    # Budget dispatch fencing and the terminal-settlement outbox change when an
    # expired reservation may release capacity. Every writer must persist the
    # dispatch fence and atomically materialize terminal audit evidence, so a
    # pre-25 worker must not share this ledger.
    Revision(revision=25, kind=RevisionKind.BREAKING, compatible_from=25),
    # Add durable interaction attribution, database-owned transcript ordinals,
    # bounded latest-lifecycle projection, deferred admission, and replay-safe
    # queue/transition records. This prerelease contract intentionally does not
    # migrate populated pre-interaction session databases.
    Revision(revision=26, kind=RevisionKind.BREAKING, compatible_from=26),
    # Add composite session/task and parent-task traversal indexes used by
    # bounded task-topology reads. Both indexes are additive; revision-26
    # writers continue to maintain every indexed source column.
    Revision(revision=27, kind=RevisionKind.ADDITIVE, compatible_from=26),
    # Public authority aliases become durable, indexed store state. Every
    # process that can publish an alias must register it before exposure;
    # pre-28 writers do not maintain that reverse index, so mixed-version
    # workers could publish aliases that no revision-28 worker can resolve.
    Revision(revision=28, kind=RevisionKind.BREAKING, compatible_from=28),
    # Add partial workflow-journal indexes for attempt-fenced step replay and
    # attempt-marker lookup. Existing writers already persist every indexed
    # field, so the revision remains additive for revision-28 binaries.
    Revision(revision=29, kind=RevisionKind.ADDITIVE, compatible_from=28),
    # Rebuild the PostgreSQL direct-child session index with bytewise identifier
    # collation so its keyset order matches memory, SQLite, and Python validation.
    # The indexed source columns and write contract are unchanged.
    Revision(revision=30, kind=RevisionKind.ADDITIVE, compatible_from=28),
    # Runtime-attested fresh-input markers add a private event-payload field and
    # an explicit SQL proof bit. Pre-31 readers do not remove that marker at the
    # public projection boundary, so they must not share a revision-31 database.
    Revision(revision=31, kind=RevisionKind.BREAKING, compatible_from=31),
    # Add the embedded eval catalog, immutable published results, and fenced run
    # lifecycle tables. Existing stores neither read nor write these new tables,
    # so the revision is additive; revision-32 EvalStore requires these tables.
    Revision(revision=32, kind=RevisionKind.ADDITIVE, compatible_from=31),
    # Add target-leading eval run catalog and claim indexes. Existing writers
    # already maintain target_key and every lifecycle column in these indexes.
    Revision(revision=33, kind=RevisionKind.ADDITIVE, compatible_from=31),
    # Persist the optional task availability gate and index eligible queue
    # selection. Pre-34 task workers ignore the gate and could claim future work
    # early, so they must not share a revision-34 database.
    Revision(revision=34, kind=RevisionKind.BREAKING, compatible_from=34),
    # Model-authored knowledge publication now commits an immutable operation
    # receipt beside its entry and chunks. Pre-35 workers can still compensate
    # ambiguous writes by deleting a shared deterministic entry id, so they must
    # not share a database with revision-35 knowledge writers.
    Revision(revision=35, kind=RevisionKind.BREAKING, compatible_from=35),
    # Every session now persists its immutable root invocation origin and immediate
    # execution source. Pre-36 writers cannot populate the required value, so they
    # must not share a revision-36 database.
    Revision(revision=36, kind=RevisionKind.BREAKING, compatible_from=36),
    # SQLite knowledge chunks now own a stable integer key shared with their FTS5
    # rows. Pre-37 SQLite writers do not preserve that relationship, so a mixed
    # deployment could strand stale search rows after an update or deletion. The
    # Postgres ledger advances without DDL, but the cross-backend compatibility
    # floor still prevents unsafe old SQLite writers from sharing a migrated DB.
    Revision(revision=37, kind=RevisionKind.BREAKING, compatible_from=37),
    # Add an immutable receipt table for the opt-in idempotent task
    # terminalization operation. Older task writers keep using the legacy
    # completion/failure methods and never claim replay safety, so the new table
    # does not change their write contract.
    Revision(revision=38, kind=RevisionKind.ADDITIVE, compatible_from=37),
    # Every task now persists immutable root invocation provenance. Pre-39 task
    # writers cannot populate the required value, so mixed-version task workers
    # are unsafe and populated historical task tables require a clean rebuild.
    Revision(revision=39, kind=RevisionKind.BREAKING, compatible_from=39),
    # Index the two live checkpoint markers that own queued-dispatch terminal
    # handoff reconciliation. Revision-40 workers also persist a new profiled
    # queued-dispatch task payload that older workers cannot interpret. Operators
    # must quiesce revision-39 and older producers/workers and settle their tasks
    # before migration; the compatibility floor prevents later old-binary startup
    # or rollback, but cannot revoke an already-running worker's cached schema.
    Revision(revision=40, kind=RevisionKind.BREAKING, compatible_from=40),
    # Knowledge publication receipts now retain the immutable authorization
    # projection of their entry. Without it, a receipt cannot be safely replayed
    # after hard deletion. Existing receipts are deliberately not inferred or
    # backfilled; populated receipt tables require an operator-approved rebuild.
    Revision(revision=41, kind=RevisionKind.BREAKING, compatible_from=41),
    # Replace mutable knowledge rows and replace-in-place chunks with stable
    # logical identities, immutable numbered revisions, revision-bound chunks,
    # and CAS publication receipts. This prerelease contract intentionally
    # refuses populated pre-revision knowledge databases instead of maintaining
    # a backfill or dual read/write path.
    Revision(revision=42, kind=RevisionKind.BREAKING, compatible_from=42),
    # Every canonical knowledge mutation now writes revision-bound evidence and
    # one metadata-only ordered change in the same transaction. Pre-43 writers
    # do not maintain that outbox, so mixed-version knowledge writers are unsafe.
    # The DDL is additive and preserves revision-42 knowledge; no historical
    # changes are fabricated during migration.
    Revision(revision=43, kind=RevisionKind.BREAKING, compatible_from=43),
    # Derived knowledge projections now use complete immutable embedding
    # identities and independently sequenced, CAS-fenced readiness events.
    # Canonical revision-43 knowledge is preserved, while pre-identity vector
    # rows are rebuildable derived data and are deliberately discarded.
    Revision(revision=44, kind=RevisionKind.BREAKING, compatible_from=44),
    # Retry-series workers persist cumulative authority on every attempt and
    # atomically create delayed successors with an immutable settlement receipt.
    # Older task workers would ignore that authority and could renew the series.
    Revision(revision=45, kind=RevisionKind.BREAKING, compatible_from=45),
    # Session stores now promise indexed, narrative-only transcript search.
    # Revision 46 installs the SQLite triggers/FTS table and PostgreSQL
    # application-computed projection/GIN index required to uphold that public
    # capability. Populated transcript tables must be recreated: the transition
    # deliberately has no historical projection backfill or compatibility path.
    Revision(revision=46, kind=RevisionKind.BREAKING, compatible_from=46),
    # Add an origin-aware immutable eval-result index plus actor-attributed,
    # idempotent baseline CAS records. Every fresh-result writer must maintain
    # the index atomically; pre-47 EvalStore workers would publish unindexed
    # results, so mixed-version writers are unsafe.
    Revision(revision=47, kind=RevisionKind.BREAKING, compatible_from=47),
    # Captured-only eval cases deliberately carry no runnable input. Their
    # catalog rows therefore record zero messages, while corpus-v1 fresh cases
    # retain the existing one-to-sixteen bound. Older EvalStore writers cannot
    # publish this representation, so mixed-version writers are unsafe.
    Revision(revision=48, kind=RevisionKind.BREAKING, compatible_from=48),
    # Revision 49 persists the complete verified-work authority lifecycle in
    # task stores. Pre-49 task workers ignore contract bindings and could
    # complete contracted work through an ordinary terminalization entrance,
    # so mixed-version task workers are unsafe even though existing ordinary
    # tasks remain valid.
    Revision(revision=49, kind=RevisionKind.BREAKING, compatible_from=49),
    # Revision 50 persists the authenticated eval invocation projection and bounded
    # execution contractions needed to recreate the same runtime authority after
    # a durable worker restart. Pre-50 workers would silently lose that contract,
    # so mixed-version eval workers are unsafe.
    Revision(revision=50, kind=RevisionKind.BREAKING, compatible_from=50),
    # Add bounded recall receipts, exact context-exposure lifecycle records,
    # and per-item exposure evidence. Revision-50 writers do not touch these
    # tables, so they remain compatible until runtime wiring
    # makes pre-dispatch evidence mandatory in a later breaking revision.
    Revision(revision=51, kind=RevisionKind.ADDITIVE, compatible_from=50),
    # Add first-class interaction-scoped targeted tool grants and their permanent
    # digest-only use bindings. Older session writers cannot preserve fork-reset,
    # pruning, export, or lifecycle evidence, so mixed-version operation is unsafe.
    # Populated pre-grant session stores must be recreated rather than carrying
    # incomplete pre-grant fork evidence or a permanent compatibility path.
    Revision(revision=52, kind=RevisionKind.BREAKING, compatible_from=52),
    # Revision 53 adds an independent immutable scenario-v2 document catalog.
    # Revision-52 writers do not touch this table, so mixed-version processes
    # remain safe while scenario-aware EvalStore implementations require the
    # new additive object.
    Revision(revision=53, kind=RevisionKind.ADDITIVE, compatible_from=52),
    # Runtime-attested resume and queued-input markers extend the private
    # input_contract payload to event types that pre-54 readers would expose as
    # ordinary public payload. Exact model-facing file digests also gain an
    # independent durable provenance bit. Mixed-version readers and session
    # writers are therefore unsafe.
    Revision(revision=54, kind=RevisionKind.BREAKING, compatible_from=54),
    # Rejected retry-cancellation reconciliation requests now bind their
    # idempotency keys durably without mutating the fenced task. Revision-54
    # task workers do not maintain that registry, so mixed-version task writers
    # could accept changed evidence under a previously rejected key.
    Revision(revision=55, kind=RevisionKind.BREAKING, compatible_from=55),
    # Controlled scenario runs persist their resumable execution cursor and any
    # operator approval against the fenced eval-run claim. Revision-55 writers
    # ignore the nullable column, so this is an additive compatibility step;
    # scenario-aware EvalStore implementations require revision 56 explicitly.
    Revision(revision=56, kind=RevisionKind.ADDITIVE, compatible_from=55),
    # Typed queued user messages retain multimodal artifact references across
    # durable delivery. Pre-57 workers would ignore that payload and deliver
    # only its text projection, so mixed-version session workers are unsafe.
    Revision(revision=57, kind=RevisionKind.BREAKING, compatible_from=57),
    # Completion-verifier claims and decisions now require a proposal-scoped
    # immutable verifier profile prepared before dispatch. Older task workers
    # cannot maintain that authority chain, so mixed-version operation is unsafe.
    Revision(revision=58, kind=RevisionKind.BREAKING, compatible_from=58),
    # Every verified-work contract now binds the exact application-owned result
    # resolver needed to reconstruct accepted result content. Existing contract
    # rows cannot acquire that authority by inference, so populated pre-59
    # verified-work registries are a clean prerelease break.
    Revision(revision=59, kind=RevisionKind.BREAKING, compatible_from=59),
    # Exact cross-entry knowledge lineage adds immutable revision-bound
    # relations, idempotent publication receipts, and relation events to the
    # canonical knowledge outbox. Populated pre-60 knowledge stores are
    # deliberately not rewritten or backfilled in this prerelease transition.
    Revision(revision=60, kind=RevisionKind.BREAKING, compatible_from=60),
    # Contract-bound execution now requires one durable admission intent and an
    # immutable history of process-aware execution claims before any governed
    # session work may begin. Pre-61 task workers do not maintain those fences,
    # so mixed-version task execution is unsafe.
    Revision(revision=61, kind=RevisionKind.BREAKING, compatible_from=61),
    # Deferred interaction input now carries an authenticated complete initial
    # transcript projection in addition to its source-only fallback, and
    # continuation receipts bind the exact predecessor admission. Pre-62
    # workers do not preserve those payload/authority fields and cannot share
    # the migrated store safely.
    Revision(revision=62, kind=RevisionKind.BREAKING, compatible_from=62),
    # Reviewed maintenance decisions bind exact proposals to atomic replacement,
    # archival, lineage, outbox, and receipt commits. Populated pre-63 knowledge
    # stores are deliberately not rewritten or backfilled.
    Revision(revision=63, kind=RevisionKind.BREAKING, compatible_from=63),
    # Add immutable authored-suite documents for Evals V3. Pre-64 writers do
    # not touch this independent catalog, so mixed-version processes remain
    # safe while suite-authoring EvalStore implementations require revision 64.
    Revision(revision=64, kind=RevisionKind.ADDITIVE, compatible_from=63),
    # Canonical knowledge-entry payload sizes make bounded reads enforceable
    # before entry content crosses the storage boundary. Existing populated
    # prerelease knowledge rows are deliberately not measured or backfilled.
    Revision(revision=65, kind=RevisionKind.BREAKING, compatible_from=65),
    # General local execution attempts add a durable tree-ownership fence to
    # task claiming and lease reclamation. Pre-66 task workers do not consult
    # that fence, so mixed-version task execution is unsafe.
    Revision(revision=66, kind=RevisionKind.BREAKING, compatible_from=66),
    # Accepted maintenance plans now publish an immutable pending replacement,
    # exact review proposal, and replay receipt in one transaction. Existing
    # prerelease knowledge rows are deliberately not inferred or backfilled.
    Revision(revision=67, kind=RevisionKind.BREAKING, compatible_from=67),
    # Add immutable fixed-evidence judge-calibration reports. Existing writers
    # do not touch this independent catalog, so revision-67 processes remain
    # compatible while calibration-aware EvalStore implementations require 68.
    Revision(revision=68, kind=RevisionKind.ADDITIVE, compatible_from=67),
    # Durable agent work contexts and per-agent/task recall checkpoints are new
    # independent authoritative records. Pre-69 binaries never read or write
    # these tables, so the transition is additive and needs no inferred data or
    # compatibility path.
    Revision(revision=69, kind=RevisionKind.ADDITIVE, compatible_from=67),
    # Interrupted-task worker release receipts are independent exact-operation
    # evidence. Older writers do not touch the table, so this remains additive.
    Revision(revision=70, kind=RevisionKind.ADDITIVE, compatible_from=67),
    # Checkpoint-aware recall delivery now stages the exact materialized result
    # and advances its checkpoint in one commit, then fences every delivery
    # claim and terminal handoff. Pre-71 checkpoint writers do not maintain
    # that atomic stage, so mixed-version operation is unsafe. Existing
    # checkpoints remain valid frontiers; no delivery records are inferred.
    Revision(revision=71, kind=RevisionKind.BREAKING, compatible_from=71),
    # Corpus execution may now persist per-run concurrency above 32 through the
    # shared signed-32-bit portable representation maximum. Widening the durable
    # eval-run constraint lets newer writers persist values that older binaries
    # reject, so mixed-version operation is unsafe.
    Revision(revision=72, kind=RevisionKind.BREAKING, compatible_from=72),
    # Idle-task recall subscriptions bind processing results to their exact
    # retrieval input and add scheduler-wake authority beside revision 71.
    # Mixed pre-73 processing-result writers would publish the old contract,
    # so this is a clean break. No subscription or wake state is inferred.
    Revision(revision=73, kind=RevisionKind.BREAKING, compatible_from=73),
    # Eval workers now checkpoint each terminal trial before aggregate
    # publication and reuse those slots after lease recovery. Authored-suite
    # launch parts also use durable concurrency lanes so their shared ceiling
    # holds across coordinators without serializing independent work. Pre-74
    # workers do not consult the recovery or lane fences, so mixed-version eval
    # execution is unsafe.
    Revision(revision=74, kind=RevisionKind.BREAKING, compatible_from=74),
    # High-level knowledge activation now records exact application authority
    # atomically beside generated publication or reviewed approval. Populated
    # pre-75 knowledge stores are rejected rather than assigned inferred
    # governance history; older writers do not maintain the new invariant.
    Revision(revision=75, kind=RevisionKind.BREAKING, compatible_from=75),
    # Interrupted attached-task continuation now carries a durable, consumable
    # handoff generation on the task row. Pre-76 task workers neither publish nor
    # consume that fence and could reauthorize an ABA workerless snapshot, so
    # mixed-version task execution is unsafe.
    Revision(revision=76, kind=RevisionKind.BREAKING, compatible_from=76),
    # Evaluated maintenance proposals may now retain exact automatic routing
    # authority. Existing reviewed records are intentionally left untouched;
    # no automatic authority is inferred from historical data.
    Revision(revision=77, kind=RevisionKind.BREAKING, compatible_from=77),
    # Semantic-watch evaluations now retain exact application-policy routing
    # authority. Historical observations are intentionally not evaluated or
    # inferred, and older writers do not maintain the receipt invariant.
    Revision(revision=78, kind=RevisionKind.BREAKING, compatible_from=78),
    # Direct-child lifecycle composition now reads a database-maintained
    # canonical priority projection. Every session/event writer must maintain
    # that projection, so pre-79 workers cannot safely share the database.
    Revision(revision=79, kind=RevisionKind.BREAKING, compatible_from=79),
    # Optional closed eval failure diagnostics; historical failures remain valid.
    Revision(revision=80, kind=RevisionKind.ADDITIVE, compatible_from=79),
    # Watcher acknowledgements now use immutable claim receipts and lease fences.
    # Older writers neither enforce expiry nor preserve these settlements.
    Revision(revision=81, kind=RevisionKind.BREAKING, compatible_from=81),
    # Transactional accounting invalidation requires all writers to participate.
    Revision(revision=82, kind=RevisionKind.BREAKING, compatible_from=82),
    # All queue writers must enforce freshness and immutable terminal outcomes.
    Revision(revision=83, kind=RevisionKind.BREAKING, compatible_from=83),
    # Verified-task settlement retires contract bindings through durable receipts.
    # Older writers neither preserve retirement nor retain executable source settings.
    Revision(revision=84, kind=RevisionKind.BREAKING, compatible_from=84),
    # Session closure now requires every writer to preserve an exact erase
    # receipt; pre-85 workers can delete the session without that boundary.
    Revision(revision=85, kind=RevisionKind.BREAKING, compatible_from=85),
    # Payload-free delivery health and stable operational pagination indexes.
    Revision(revision=86, kind=RevisionKind.ADDITIVE, compatible_from=85),
    # Child-session detach now requires durable lineage tombstones and an
    # atomic store-owned parent-edge update.
    Revision(revision=87, kind=RevisionKind.BREAKING, compatible_from=87),
    # Closure claims fence session and dependent-task admission. Every writer
    # must participate before destructive closure is admitted.
    Revision(revision=88, kind=RevisionKind.BREAKING, compatible_from=88),
    # Auxiliary usage is required by every accounting reader and writer.
    Revision(revision=89, kind=RevisionKind.BREAKING, compatible_from=89),
    # Every task writer must preserve schedule revisions and admission policy.
    Revision(revision=90, kind=RevisionKind.BREAKING, compatible_from=90),
    # Every task writer must enforce immutable dependency readiness.
    Revision(revision=91, kind=RevisionKind.BREAKING, compatible_from=91),
    # Group-aware writers must atomically settle policies with member outcomes.
    Revision(revision=92, kind=RevisionKind.BREAKING, compatible_from=92),
    Revision(revision=93, kind=RevisionKind.ADDITIVE, compatible_from=92),
    # Collaboration writers must enforce elected namespaces and lifecycle fences.
    Revision(revision=94, kind=RevisionKind.BREAKING, compatible_from=94),
    # Collaboration writers must preserve mandatory request-control reservations.
    Revision(revision=95, kind=RevisionKind.BREAKING, compatible_from=95),
    # Group writers must preserve execution obligations until quiescence.
    # Participant-owned inert sessions require a native creation-key index and
    # immutable binding/receipt records in every durable session backend.
    Revision(revision=96, kind=RevisionKind.BREAKING, compatible_from=96),
    # Context-view manifests and selection pins require native durable records
    # so publication/readback and exact selection survive restart.
    Revision(revision=97, kind=RevisionKind.BREAKING, compatible_from=97),
    # Context-view ownership transitions and replay receipts require a native
    # fenced operation namespace in every durable session backend.
    Revision(revision=98, kind=RevisionKind.BREAKING, compatible_from=98),
    # Ownership transitions require durable lifecycle evidence independent of
    # the mutable selection receipt.
    Revision(revision=99, kind=RevisionKind.BREAKING, compatible_from=99),
    # Common-root budget bindings are durably registered before admission.
    Revision(revision=100, kind=RevisionKind.ADDITIVE, compatible_from=99),
    Revision(revision=101, kind=RevisionKind.ADDITIVE, compatible_from=99),
    # Repair databases that applied revision 96 before participant bindings were added.
    Revision(revision=102, kind=RevisionKind.ADDITIVE, compatible_from=99),
    # Every recipient creator must honor durable future-target exclusion.
    Revision(revision=103, kind=RevisionKind.BREAKING, compatible_from=103),
    # Peer append and exposure receipts are durable session-owned records;
    # every writer must preserve their exact replay and pending-recovery state.
    Revision(revision=104, kind=RevisionKind.BREAKING, compatible_from=104),
    # Clarification records retain input/service responsibilities which older
    # request and session writers cannot preserve or settle.
    Revision(revision=105, kind=RevisionKind.BREAKING, compatible_from=105),
    # Prepared recipient admissions carry native target, profile, sponsor and
    # lifecycle evidence that prior request writers cannot preserve or settle.
    Revision(revision=106, kind=RevisionKind.BREAKING, compatible_from=106),
    # Durable planning responsibilities must survive request control and pruning.
    Revision(revision=107, kind=RevisionKind.BREAKING, compatible_from=107),
    # Every context-view selector must honor exact native exclusion decisions.
    Revision(revision=108, kind=RevisionKind.BREAKING, compatible_from=108),
    # Session-scoped producer accounting recovery uses a bounded indexed scan.
    Revision(revision=109, kind=RevisionKind.ADDITIVE, compatible_from=108),
    # Native producer cleanup receipts outlive the producing session.
    Revision(revision=110, kind=RevisionKind.BREAKING, compatible_from=110),
    # Wait writers maintain restart discovery; participant scans retain native identity ordering.
    Revision(revision=111, kind=RevisionKind.BREAKING, compatible_from=111),
    # Runtime-owned product operation stores add one independent authority table.
    # Older writers never read or write it, so the revision is additive; product
    # stores require it explicitly.
    Revision(revision=112, kind=RevisionKind.ADDITIVE, compatible_from=111),
    # Liveness is observational: older writers remain compatible and have an
    # unknown owner until an instrumented run publishes execution presence.
    Revision(revision=113, kind=RevisionKind.ADDITIVE, compatible_from=111),
    # Application-default policy state and pending report ownership.
    Revision(revision=114, kind=RevisionKind.ADDITIVE, compatible_from=111),
    # External waits retain session continuation responsibilities. All writers
    # must preserve the receiving records and their deletion fences.
    Revision(revision=115, kind=RevisionKind.BREAKING, compatible_from=115),
    # Provider-backed completion verifiers record each provider attempt in a
    # new table that older binaries never read or write.
    Revision(revision=116, kind=RevisionKind.ADDITIVE, compatible_from=115),
    # Independent completion evaluations record each evaluator run and its
    # receipt in a new table that older binaries never read or write.
    Revision(revision=117, kind=RevisionKind.ADDITIVE, compatible_from=115),
    # Storage-retention audit runs and entries are new tables that older
    # binaries never read or write. Retention applies require them.
    Revision(revision=118, kind=RevisionKind.ADDITIVE, compatible_from=115),
    # Tool authorization grants and their use evidence are new tables that
    # older binaries never read or write. Grant stores require them.
    Revision(revision=119, kind=RevisionKind.ADDITIVE, compatible_from=115),
    # PostgreSQL agent snapshot manifests, bindings, pins and lifecycle records
    # are new tables that older binaries never read or write. The PostgreSQL
    # snapshot store requires them; SQLite snapshot stores keep their own tables.
    Revision(revision=120, kind=RevisionKind.ADDITIVE, compatible_from=115),
    # Writers must preserve restart policy and claim-only reattachment authority.
    Revision(revision=121, kind=RevisionKind.BREAKING, compatible_from=121),
    # Retired sessions must remain fenced after a restart detaches their task.
    Revision(revision=122, kind=RevisionKind.BREAKING, compatible_from=122),
    # Provisional task retention must honor durable invocation epoch floors.
    Revision(revision=123, kind=RevisionKind.BREAKING, compatible_from=123),
    # Every task claimant must honor durable concurrency keys.
    Revision(revision=124, kind=RevisionKind.BREAKING, compatible_from=124),
    # A store identity row the database creates once with a random value, so a
    # reader can tell this database from another. Older binaries never read it.
    Revision(revision=125, kind=RevisionKind.ADDITIVE, compatible_from=124),
    # Exact continuation claim replay must retain its selected operation binding.
    Revision(revision=126, kind=RevisionKind.BREAKING, compatible_from=126),
    # Exact creation receipts survive task deletion; writers must not reuse fenced IDs.
    Revision(revision=127, kind=RevisionKind.BREAKING, compatible_from=127),
    # Retry-key budgets add one table that older binaries never read or write
    # (they cannot create retry-keyed tasks). Task stores require it.
    Revision(revision=128, kind=RevisionKind.ADDITIVE, compatible_from=127),
    # Transcript rows record their stored message size so bounded reads never
    # measure message bodies, and session lists index the root session tree.
    # The size is filled for writers that omit it, so older binaries keep
    # working; session stores require this revision.
    Revision(revision=129, kind=RevisionKind.ADDITIVE, compatible_from=127),
    # Atomic session additions retain exact replay and nonportable source provenance.
    Revision(revision=130, kind=RevisionKind.ADDITIVE, compatible_from=127),
    # Bind authored child publication to its exact parent independently of portable content.
    Revision(revision=131, kind=RevisionKind.ADDITIVE, compatible_from=127),
    Revision(revision=132, kind=RevisionKind.ADDITIVE, compatible_from=127),
    # Every worker must preserve and enforce the durable event execution budget.
    Revision(revision=133, kind=RevisionKind.BREAKING, compatible_from=133),
    # A transcript tool result may be stored once, in its tool event, and
    # referenced from the transcript. Older binaries cannot read the reference.
    Revision(revision=134, kind=RevisionKind.BREAKING, compatible_from=134),
    # A task's own cap on restarts after worker loss, and the record of those
    # restarts. Terminalization receipts embed task snapshots that carry the new
    # fields, which older Task models reject, so older binaries must not open it.
    Revision(revision=135, kind=RevisionKind.BREAKING, compatible_from=135),
    # Saved task step results are a new table that older binaries never read
    # or write. Only the optional task step stores require it.
    Revision(revision=136, kind=RevisionKind.ADDITIVE, compatible_from=135),
    # A parked interrupted-task handoff is continued only by its own bound
    # trigger; every continuation claimant must leave it out of its scan.
    Revision(revision=137, kind=RevisionKind.BREAKING, compatible_from=137),
    # Eval run trials that several workers claim are a new table that older
    # binaries never read or write: an older owner never opens a run's trials,
    # and opening them again under a later owner fences the earlier claims.
    # Eval stores require it.
    Revision(revision=138, kind=RevisionKind.ADDITIVE, compatible_from=137),
    # Retry-key JSON records whether the original budget was implicit. Older
    # readers forbid unknown fields and must refuse before touching task state.
    Revision(revision=139, kind=RevisionKind.BREAKING, compatible_from=139),
    # A Postgres function that raises when the public authority alias
    # configuration differs from the caller's keyring, so a single-statement
    # write can carry the session store's alias check on the server. Older
    # binaries never call it. Postgres session stores require it.
    Revision(revision=140, kind=RevisionKind.ADDITIVE, compatible_from=139),
    # A partial index that counts each session's model steps and tool calls.
    # Older binaries never use it and keep working beside it.
    Revision(revision=141, kind=RevisionKind.ADDITIVE, compatible_from=139),
    # Task claims are fenced by a durable generation that claim, release, reclaim,
    # handoff and restart advance and heartbeats keep. An older worker would claim
    # without advancing it, and older Task models reject receipts that carry it.
    Revision(revision=142, kind=RevisionKind.BREAKING, compatible_from=142),
    # A completed run records what it still owes as a version-2 terminal decision
    # in its checkpoint, installed with its version-5 completion receipt, and
    # recovery lists those decisions from a partial index. Older binaries reject
    # both records, so they must not open it.
    Revision(revision=143, kind=RevisionKind.BREAKING, compatible_from=143),
    # Checkpoint ledger references require the separate receipt ledger table.
    Revision(revision=144, kind=RevisionKind.BREAKING, compatible_from=144),
    # A failed or interrupted run also records what it still owes as a version-2
    # terminal decision, installed with its transition receipt. Older binaries
    # reject both records, so they must not open it. No schema change.
    Revision(revision=145, kind=RevisionKind.BREAKING, compatible_from=145),
    # A task group's execution obligation records the claim generation that
    # started it, and settlement matches that generation instead of the worker
    # name. The migration copies each member's current generation into its
    # retained obligations. Older binaries reject the field and would match a
    # later claim under the same worker name, so they must not open it.
    Revision(revision=146, kind=RevisionKind.BREAKING, compatible_from=146),
    # Each Postgres transaction that inserts events reserves its sequence range
    # with a statement trigger, and cross-session event readers bound their
    # pages by those reservations instead of the transaction-id horizon, which
    # did not order sequences. The trigger also covers older binaries'
    # writes, so they keep working beside it. Postgres session stores require it.
    Revision(revision=147, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # The Postgres event sequence trigger and the readers' bound run with their
    # caller's rights. They now pin their search_path and call the high-water
    # helper by schema, so another role's function or operator cannot run in
    # their place. Postgres session stores require it.
    Revision(revision=148, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # Usage rollups and tool usage totals read cayu_usage_events, a narrow copy
    # of the aggregated events with only the payload members they read. Triggers
    # on cayu_events maintain it for every writer, older binaries included, and
    # the migration copies retained events. Session stores require it.
    Revision(revision=149, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # cayu_public_authority_alias_key_first_uses records when each alias key
    # was first used, so a store that requires its keyring can say since when.
    # Older binaries ignore the table and record no time for keys they add.
    # Session stores require it.
    Revision(revision=150, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # Task lists filter, sort, page and count in SQL: cayu_tasks gains a generated
    # is_internal column and list indexes, and triggers keep cayu_task_counts and
    # the cayu_task_prerequisites edges in step with every writer, older binaries
    # included. The migration counts and copies existing tasks. Task stores
    # require it.
    Revision(revision=TASK_INDEX_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # Knowledge lookup counts read cayu_knowledge_lookup_totals, folded from
    # cayu_knowledge_lookups, a narrow copy of each lookup's returned entries
    # (PostgreSQL also queues deleted ones in cayu_knowledge_lookup_removals until
    # commit), and knowledge lists drive from cayu_knowledge_entry_order. Triggers on the
    # event and knowledge tables maintain them for every writer, older binaries
    # included, and the migration copies what is retained. SQLite inbox counts
    # read a covering index over checkpoint pending-action flags. Session and
    # knowledge stores require it.
    Revision(
        revision=KNOWLEDGE_LOOKUP_TOTALS_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146
    ),
    # Artifact lists, searches and counts read cayu_artifact_index, which the
    # artifact store commit hook writes and triggers on cayu_sessions keep
    # titled. Older binaries never read it; their artifact writes are drift that
    # `cayu artifact reindex` repairs. Session stores require it.
    Revision(revision=ARTIFACT_INDEX_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # The session trace and event-head pages read cayu_trace_events, a copy of
    # each event's payload size and the few payload members the trace reads.
    # Triggers on cayu_events maintain it for every writer, older binaries
    # included, and the migration copies retained events. Session stores
    # require it.
    Revision(revision=TRACE_EVENTS_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # cayu_session_summaries keeps one row per session: copies of its list
    # columns, kept by triggers on every source of its overview for every writer,
    # older binaries included, and the overview the reference reader derived,
    # served while the stamps it was derived from are unchanged. The migration
    # adds a row for every retained session. Session stores require it.
    Revision(revision=SESSION_SUMMARY_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # The Evals pages read summary tables instead of whole results, corpora and
    # trial checkpoints: a suite catalog and trial checkpoint summaries kept by
    # triggers, result summaries and case outcomes written with each result,
    # and a record of result comparisons. Older binaries ignore the tables; a
    # result they publish has no summary, and readers derive it. Eval stores
    # require it.
    Revision(
        revision=EVAL_VIEW_SUMMARIES_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146
    ),
    # Usage and Tools read stored totals: cayu_session_usage, cayu_usage_hourly
    # and cayu_tool_usage, kept by triggers on cayu_usage_events in the same
    # transaction as each event, for every writer. cayu_usage_events also copies
    # each event's agent and environment names. The migration fills them from
    # the retained events. Session stores require it.
    Revision(revision=USAGE_PROJECTION_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # Session lists sort and page by keyset on indexes over cayu_sessions'
    # update, creation and activity times, alone and after agent, environment
    # and parent. PostgreSQL builds them concurrently. Session stores require it.
    Revision(revision=SESSION_LIST_INDEX_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # The Environments page counts sessions and finds the latest activity per
    # environment from a covering index on cayu_sessions. PostgreSQL builds it
    # concurrently. Session stores require it.
    Revision(
        revision=ENVIRONMENT_ACTIVITY_INDEX_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=146,
    ),
    # Task progress counters are a new table that older binaries never read or
    # write. Only the optional task progress stores require it.
    Revision(revision=TASK_PROGRESS_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=146),
    # Recurring task series: one row per series with its definition, paused state
    # and the occurrence queued last. Breaking: every writer that ends an occurrence
    # must queue the next one in the same transaction, which older binaries don't.
    Revision(
        revision=TASK_SERIES_REVISION,
        kind=RevisionKind.BREAKING,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_tool_call_preauthorizations holds the exact tool calls a person
    # authorized for a task before its sessions ran. Older binaries never read
    # or write it. Preauthorization stores require it. The floor stays at
    # revision 161's.
    Revision(
        revision=TOOL_CALL_PREAUTHORIZATION_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_notices holds the notices an application raises and resolves by key.
    # Older binaries never read or write it. Notice stores require it. The floor
    # stays at revision 161's.
    Revision(
        revision=NOTICE_REVISION, kind=RevisionKind.ADDITIVE, compatible_from=TASK_SERIES_REVISION
    ),
    # Drop indexes whose keys another index on the same table already leads
    # with, unique where they are unique, and the PostgreSQL insert_xid index
    # no query reads (_redundant_index_schema). No binary from the floor on
    # names them in a query or a schema check, and every lookup they served
    # reads an index that stays, so older binaries keep working and the floor
    # stays at revision 161's. Rolling the application
    # back leaves the database at this revision without those indexes; nothing
    # recreates them, and older binaries read the indexes that stay.
    Revision(
        revision=REDUNDANT_INDEX_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Each stored event carries cayu_events.chain_hash, over the previous one's
    # and its own content, and cayu_event_chains keeps each session's chain
    # start and, by trigger, its latest hash. Older binaries keep working; the
    # events they write carry no hash, and verification reports them as
    # outside the chain. The floor stays at revision 161's. Session stores
    # require it.
    Revision(
        revision=EVENT_CHAIN_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Knowledge revisions may say what they rest on and until when they hold, in
    # cayu_knowledge_revision_validity, and a revision's latest confirmation is a
    # row in cayu_knowledge_confirmations. Tables of their own, because older
    # binaries check the knowledge tables' exact shape. Older binaries also validate
    # activation receipts strictly, so the entry an activation request (and its
    # receipt) carries never includes these fields; the revision's publication
    # digest binds them instead. With both, older binaries keep working and ignore
    # the new data; an entry they rewrite loses its basis. The floor stays at
    # revision 161's. Knowledge stores require it.
    Revision(
        revision=KNOWLEDGE_VALIDITY_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_knowledge_confirmations.confirmed_by_json says who or what made a
    # revision's latest confirmation: a person, the registered checks (by id) or
    # whoever else names itself. Nullable, and NULL for every confirmation recorded
    # before it. No release shipped revision 166, so no released binary writes
    # confirmations without it. The floor stays at revision 161's. Knowledge stores
    # require it.
    Revision(
        revision=KNOWLEDGE_CONFIRMER_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_knowledge_check_renewals keeps, by revision, when each registered check last
    # found it still correct on its own, apart from confirmations. A table of its own,
    # because older binaries check the knowledge tables' exact shape; they never read it,
    # so they keep working, and a check they run counts from the confirmation alone. The
    # floor stays at revision 161's. Knowledge stores require it.
    Revision(
        revision=KNOWLEDGE_CHECK_RENEWALS_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_notices.text_audience says who a notice's text may be shown to, bound to a
    # digest of that text. Nullable, and NULL for every notice raised before it. Older
    # binaries name their columns, never read it and keep working; a notice they raise
    # again with other text leaves an audience bound to the old text, which then reads
    # as "can't tell" (notice_text_audience). The floor stays at revision 161's. Notice
    # stores require it.
    Revision(
        revision=NOTICE_TEXT_AUDIENCE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # A hosted call says how many searches its provider billed and which hosted tool
    # ran. The usage triggers copy both and count by them, and an index finds hosted
    # calls by tool. Stored totals stay as they are: events from before carry neither
    # and count as they did. Older binaries write events without them and read the same
    # tables, so they keep working, except that they count a call with a billed count as
    # one when they read it from its event: a usage series whose buckets split an hour
    # holding such a call is refused there, because it disagrees with the stored totals.
    # The floor stays at revision 161's. Session stores require it.
    Revision(
        revision=HOSTED_SEARCH_BILLING_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_task_single_workers keeps what a worker that declares it is the only one in its
    # scope says of itself, so another process can say how a fenced task will be settled. A
    # table of its own that settles nothing: older binaries never read it and keep working,
    # and a worker they start leaves the row a newer one wrote, which then informs people
    # wrongly until a newer worker starts. The floor stays at revision 161's. Task stores
    # require it.
    Revision(
        revision=SINGLE_WORKER_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_task_worker_stops keeps which held tasks' workers were asked to stop, so a restart
    # after a deploy or a pause isn't counted as one after a crash. A table of its own: older
    # binaries never read it and count every restart, as before. The floor stays at revision
    # 161's. Task stores require it.
    Revision(
        revision=TASK_WORKER_STOP_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_task_progress.note says what a running task is on. Nullable, and NULL until a
    # handler says. Older binaries name their columns, never read it and keep working; a
    # count they report leaves the note as it was. The floor stays at revision 161's.
    # Task progress stores require it.
    Revision(
        revision=TASK_PROGRESS_NOTE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_tasks.first_started_at keeps when a task's work first started once a restart or a
    # deferral has cleared started_at. Nullable, and NULL until then. Older binaries name
    # their columns, never read it and keep working; a restart they make leaves it as it was.
    # Task JSON in receipts leaves it out, so they read those too. The floor stays at
    # revision 161's. Task stores require it.
    Revision(
        revision=TASK_FIRST_START_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_external_contents keeps text too large for the record that names it. A table of
    # its own: older binaries never read it and keep working, and the foreign key erases a
    # session's text when they delete the session. They cannot read a record that names
    # text kept there, which no older binary writes. The floor stays at revision 161's.
    # Session stores require it.
    Revision(
        revision=EXTERNAL_CONTENT_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_notices.details_json keeps a notice's role, agent, link and fields, and
    # cayu_notices.role projects the role for its index. Nullable, and NULL for every notice
    # raised before them. Older binaries name their columns, never read these and keep
    # working. One that raises a notice again leaves them as they were until a newer one
    # raises it, so every worker is updated before they are used. The floor stays at
    # revision 161's. Notice stores require it.
    Revision(
        revision=NOTICE_DETAILS_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_knowledge_contradicting_evidence keeps evidence that contradicts a knowledge
    # revision. A table of its own, because older binaries check the evidence table's
    # exact shape, roles included. They also validate activation receipts strictly, so
    # the request a receipt carries never includes this role; the publication digest
    # binds it instead. Older binaries never read the table and keep working, and the
    # foreign key removes its rows when they delete an entry. A revision they write
    # doesn't carry the contradicting evidence on, and their retention doesn't see what
    # only it names. The floor stays at revision 161's. Knowledge stores require it.
    Revision(
        revision=CONTRADICTING_EVIDENCE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_event_watcher_state.queries_json keeps what a watcher waits for, and the row is there
    # before the watcher's first delivery. Nullable: older binaries name their columns or read
    # them by name, never this one, and keep working. Their retention keeps every session with
    # an event after the lowest cursor, so it deletes less, not more. The floor stays at
    # revision 161's. Session stores and event watcher stores require it.
    Revision(
        revision=EVENT_WATCHER_QUERY_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_notice_occurrences keeps each occurrence of a notice that a later one replaced.
    # A table of its own: older binaries never read it and keep working. One that raises a
    # notice again replaces the occurrence without keeping it, as before. The floor stays
    # at revision 161's. Notice stores require it.
    Revision(
        revision=EARLIER_NOTICES_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_knowledge_erasures keeps who erased a knowledge entry for good, and why, by the
    # change that records it. A table of its own, because older binaries check the change
    # table's exact shape; they never read it and keep working, and an entry they erase has
    # nobody named. cayu_notice_erasures holds one number, the highest occurrence of any
    # erased notice; an older binary starts a new notice at 1, as it always did. The floor
    # stays at revision 161's. Knowledge and notice stores require it.
    Revision(
        revision=KNOWLEDGE_ERASURE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_budget_managed_amounts keeps what Cayu Cloud last answered for an application's
    # limit that reserves. A table of its own: older binaries never read it and keep the
    # amount they started with. The floor stays at revision 161's. Budget ledgers require it.
    Revision(
        revision=BUDGET_AMOUNT_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Claims give out only the earliest unfinished dispatch of a session, and find it on this
    # index over cayu_tasks. PostgreSQL builds it concurrently. Task stores require it. An
    # older binary doesn't use it, and claims a session's dispatches as it did before.
    Revision(
        revision=DISPATCH_ORDER_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_knowledge_maintenance_erasures keeps that a maintenance proposal existed after it
    # was erased with its replacement. Older binaries never read it and keep working: they
    # refuse to erase a published replacement, as before, and triggers refuse their retry of
    # an erased proposal. The floor stays at revision 161's. Knowledge stores require it.
    Revision(
        revision=KNOWLEDGE_MAINTENANCE_ERASURE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_budget_request_charges keeps the calls whose charge a provider settles after its
    # answer, and the charge once it is read. A table of its own: older binaries never read
    # it and count such a call in full, as its settlement says. The floor stays at revision
    # 161's. Budget ledgers require it.
    Revision(
        revision=REQUEST_CHARGE_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Who said by hand what such a call was charged, and why: two nullable columns that
    # older binaries never read. The floor stays at revision 161's. Budget ledgers require it.
    Revision(
        revision=CHARGE_BY_HAND_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # The cost indexes and deletion trigger include interrupted attempts. Old
    # session readers can still use the same indexes with their narrower predicate.
    Revision(
        revision=INTERRUPTED_ACCOUNTING_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_budget_set_amounts keeps the amounts a self-hosted application sets for its
    # reserving limits, keyed by application name and limit name. A table of its own:
    # older binaries never read or write it and keep the code's amounts. The floor stays
    # at revision 161's. Budget ledgers require it.
    Revision(
        revision=SET_BUDGET_AMOUNT_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Two partial indexes over cayu_sessions find the sessions that a knowledge recheck or a
    # proposed merge ran for an entry, for an erasure's preview. PostgreSQL builds them
    # concurrently. Session stores require them. An older binary doesn't use them.
    Revision(
        revision=KNOWLEDGE_SESSION_INDEX_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Staged recall deliveries are found by the knowledge entries whose text they repeat, so
    # that an erasure reaches them: an index on PostgreSQL, a table that a trigger keeps on
    # SQLite. Work-context stores require it. What an older binary stages is found too.
    Revision(
        revision=RECALL_DELIVERY_ENTRY_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_workspace_claims and cayu_workspace_claim_places keep which session has a
    # workspace. Older binaries neither take nor respect a claim, and keep working. The floor
    # stays at revision 161's. Session stores require it.
    Revision(
        revision=WORKSPACE_CLAIMS_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_sessions.failure_look says which failed sessions a sweep found to owe nothing.
    # Triggers clear it with every change, so the writes of older binaries, which never read
    # it, clear it too. The floor stays at revision 161's. Session stores require it.
    Revision(
        revision=FAILED_SESSION_LOOK_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # Partial indexes on cayu_checkpoints and cayu_session_operations let recovery sweeps
    # find interrupted sessions with actionable work without loading ordinary paused
    # checkpoints. Purely additive; older binaries maintain both indexes automatically.
    Revision(
        revision=INTERRUPTED_SESSION_WORK_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_cost_checkpoints keeps durable aggregate cost totals per scope, price book,
    # and budget window so repeated budget checks across turns and processes only
    # reprice events since the last checkpoint. Older binaries never read or write it.
    Revision(
        revision=COST_CHECKPOINT_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
    # cayu_kept_external_runs keeps durable sandbox locators, verification material,
    # and controller epochs for external-agent runs that outlive their controller
    # container. Older binaries never read or write it.
    Revision(
        revision=KEPT_EXTERNAL_RUNS_REVISION,
        kind=RevisionKind.ADDITIVE,
        compatible_from=TASK_SERIES_REVISION,
    ),
)

#: The previous minor release line and the newest revision it shipped. A revision
#: added after it sets ``compatible_from`` no higher than ``ROLLBACK_REVISION``
#: unless it names a ``floor_exception``, so redeploying that release rolls a
#: deploy back. Preparing a minor release moves both to the line before it (a
#: change that raises the floor sooner moves them itself, and the next release is
#: then a minor), and ``scripts/verify_release_state.py`` checks the line against
#: the release version.
ROLLBACK_RELEASE = "0.36"
ROLLBACK_REVISION = 183

#: The revision an empty database is initialized to.
BASELINE_REVISION = REVISIONS[0].revision
#: The newest revision this binary knows how to produce.
LATEST_REVISION = REVISIONS[-1].revision
#: The oldest DB revision this binary can still operate against. Equals the
#: ``compatible_from`` of the latest revision (older DBs must ``migrate``).
MIN_SUPPORTED_REVISION = REVISIONS[-1].compatible_from

#: Sentinel revision for an empty / uninitialized database.
UNINITIALIZED = 0


class SchemaUninitialized(SchemaError):
    """The database has no Cayu schema yet (needs create/migrate)."""


class SchemaTooOld(SchemaError):
    """The database is older than this binary supports (needs migrate)."""


class SchemaTooNew(SchemaError):
    """The database was migrated past what this binary understands (upgrade the app)."""


class UnsupportedDatabaseEncoding(SchemaError):
    """The database encoding is not UTF-8 (recreate the database with UTF8)."""


@dataclass(frozen=True)
class SchemaState:
    """The schema state read from a database."""

    #: Current revision, or :data:`UNINITIALIZED` (0) when no Cayu schema exists.
    revision: int
    #: ``compatible_from`` floor recorded for the current revision.
    compatible_from: int


def validate_migration_input(state: SchemaState) -> tuple[Revision, ...]:
    """Return the exact forward path after validating the recorded input state.

    Migration must not interpret an unknown revision or a forged compatibility
    floor as an ordinary no-op.  Callers use this before acquiring mutation
    authority so the complete ordered path is fixed before any schema write.
    """

    if state.revision == UNINITIALIZED:
        if state.compatible_from != 0:
            raise SchemaError(
                "Uninitialized Cayu schema has a nonzero compatibility floor; "
                "restore a known-good database before migrating."
            )
        return REVISIONS
    try:
        recorded = revision(state.revision)
    except ValueError:
        raise SchemaError(
            f"Database records unknown schema revision {state.revision}; this build "
            f"supports an exact migration path only through revision {LATEST_REVISION}."
        ) from None
    if state.compatible_from != recorded.compatible_from:
        raise SchemaError(
            f"Database schema revision {state.revision} records compatible_from "
            f"{state.compatible_from}, expected {recorded.compatible_from}; restore a "
            "known-good database before migrating."
        )
    return pending(state.revision)


def revision(number: int) -> Revision:
    """Look up a known revision by number."""
    for rev in REVISIONS:
        if rev.revision == number:
            return rev
    raise ValueError(f"Unknown schema revision: {number}")


def pending(current: int) -> tuple[Revision, ...]:
    """Revisions newer than ``current`` that a ``migrate`` would apply, in order."""
    return tuple(rev for rev in REVISIONS if rev.revision > current)


def validate(
    state: SchemaState,
    *,
    app_latest: int = LATEST_REVISION,
    app_min_supported: int = MIN_SUPPORTED_REVISION,
) -> None:
    """Fail fast unless this binary can safely operate against ``state``.

    Raises :class:`SchemaUninitialized`, :class:`SchemaTooOld`, or
    :class:`SchemaTooNew` with an actionable message; returns ``None`` on success.
    """
    if state.revision == UNINITIALIZED:
        raise SchemaUninitialized(
            "Cayu schema is not initialized. Run `cayu storage migrate` "
            "(or create the store with schema_mode=create on an empty database)."
        )
    if app_latest < state.compatible_from:
        raise SchemaTooNew(
            f"Database is at schema revision {state.revision}, which requires an app "
            f"that understands revision >= {state.compatible_from}; this build supports "
            f"up to {app_latest}. Upgrade the application."
        )
    if state.revision < app_min_supported:
        raise SchemaTooOld(
            f"Database is at schema revision {state.revision}; this build requires "
            f">= {app_min_supported}. Run `cayu storage migrate` before starting."
        )


@dataclass(frozen=True)
class RevisionCommitted:
    """One schema revision whose migration transaction has committed."""

    revision: int
    kind: RevisionKind
    #: When the backend reported the commit, in UTC.
    committed_at: datetime
    #: Revisions still pending after this one, up to :data:`LATEST_REVISION`.
    remaining: int


#: Called once per committed revision, in commit order, on the migrating thread.
MigrationProgressCallback = Callable[[RevisionCommitted], None]

_progress_callback: contextvars.ContextVar[MigrationProgressCallback | None] = (
    contextvars.ContextVar("cayu_migration_progress", default=None)
)


@contextlib.contextmanager
def observe_migration_progress(callback: MigrationProgressCallback) -> Iterator[None]:
    """Call ``callback`` for each revision a migration commits inside this block.

    Both backends report every revision right after its transaction commits,
    including the baseline of an empty database. The scope is a context
    variable, so it follows ``asyncio.run`` and ``asyncio.to_thread`` and
    nests: the innermost observer wins. An exception raised by ``callback``
    propagates and stops the migration after the revision it reported; that
    revision stays committed and a rerun resumes from it.
    """

    token = _progress_callback.set(callback)
    try:
        yield
    finally:
        _progress_callback.reset(token)


def _has_progress_observer() -> bool:
    """Return whether a migration progress observer is active in this context."""

    return _progress_callback.get() is not None


def report_revision_committed(rev: Revision) -> None:
    """Tell the active progress observer, if any, that ``rev`` has committed.

    Backend adapters call this after the commit that records ``rev``; it is a
    no-op when no :func:`observe_migration_progress` block is active.
    """

    callback = _progress_callback.get()
    if callback is None:
        return
    callback(
        RevisionCommitted(
            revision=rev.revision,
            kind=rev.kind,
            committed_at=datetime.now(UTC),
            remaining=len(pending(rev.revision)),
        )
    )


__all__ = [
    "BASELINE_REVISION",
    "LATEST_REVISION",
    "MIGRATIONS_TABLE",
    "MIN_SUPPORTED_REVISION",
    "REVISIONS",
    "ROLLBACK_RELEASE",
    "ROLLBACK_REVISION",
    "TABLE_PREFIX",
    "UNINITIALIZED",
    "MigrationProgressCallback",
    "Revision",
    "RevisionCommitted",
    "RevisionKind",
    "SchemaError",
    "SchemaMode",
    "SchemaState",
    "SchemaTooNew",
    "SchemaTooOld",
    "SchemaUninitialized",
    "UnsupportedDatabaseEncoding",
    "observe_migration_progress",
    "pending",
    "report_revision_committed",
    "revision",
    "validate",
    "validate_migration_input",
]
