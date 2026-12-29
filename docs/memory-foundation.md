# Memory foundation contracts

This document records Cayu's v5.1 long-term-memory foundations, immutable
knowledge revisions, and the bounded cross-source recall layer built on them.
Context composition, curation, admission, and exposure evidence remain separate
layers. Automatic recall now publishes its exact retrieval/admission receipt and
tracks every provider-facing use through the durable exposure lifecycle.

## Knowledge and memory are different layers

**Knowledge** is durable canonical semantic material: entries, chunks, source
identity, lifecycle, immutable revisions, and revision-bound source evidence.
**Memory** is the larger recall system that can retrieve permitted
knowledge, transcript episodes, artifact-derived documents, and other typed
sources, fuse them, select a bounded context contribution, and record exposure.

The current `KnowledgeStore` is therefore one memory source. `SessionStore`
transcript search is another. The WRRF types in `cayu.memory.retrieval` are
source-neutral and do not turn transcripts or artifacts into knowledge.

## Durable agent work context and recall checkpoints

`AgentWorkContext` is the application's immutable, revisioned description of
what one stable task is currently about: its goal, scope identities, optional
workflow position, and bounded entity, artifact, repository-path, code-symbol,
and planned-action identities. It is application/runtime-owned state. It is not
prompt text, a model-authored plan, a `TaskStore` replacement, or another
workflow engine. Cayu never makes it provider-visible by itself.

`AgentWorkContextStore` deliberately remains a narrow independent boundary.
Its in-memory, SQLite, and PostgreSQL implementations retain exact historical
revisions and one indexed current pointer. Creation and append use
compare-and-swap; a stale concurrent writer cannot overwrite the winner.
Publication operation IDs provide exact replay receipts. Publishing
semantically identical content records a no-change receipt without inventing a
new revision. The API exposes exact current, revision, receipt, and checkpoint
reads only; it has no unbounded task-list operation. Storage revision 69 adds
only empty authoritative tables and does not infer, copy, or backfill context
from tasks, sessions, transcripts, or knowledge.

The PostgreSQL implementation accepts caller-owned pools only when they retain
the built-in transactional connection and cursor behavior. Autocommit pools,
behavior-changing callbacks, subclasses, and configuration drift fail before
mutation authority is acquired, preserving atomic history/head/receipt writes
and transaction-scoped advisory locks.

`AgentRecallCheckpoint` is a separate compare-and-swap record for one exact
agent, task, knowledge namespace, and access-policy fingerprint. It binds the
work-context revision and hash, the captured knowledge-change and
semantic-index-readiness high-water marks, and the last safely processed
sequence within each captured frontier. Its meaning is intentionally narrow:
the named processor completed that bounded freshness range against that exact
work context. It is not evidence of relevance, attention, provider exposure,
notification consumption, task completion, or side-effect authority.

For an unchanged work context, a checkpoint may advance monotonically through
the future delta-processing lane, but neither processed sequence may exceed
the high-water mark captured from its owning durable source, and captured
high-water marks never regress for the same checkpoint key. Advancement binds
only the task's current work-context revision and hash; PostgreSQL shares that
task fence among checkpoint writers and excludes concurrent context
publication while the binding is committed. A changed work-context hash
requires a full-index processing result before the checkpoint can move; an old
delta cursor is never silently inherited in a way that would make older
knowledge ineligible. Changing the access-policy fingerprint creates a distinct
checkpoint key. The compare-and-swap revision and processed sequences establish
ordering; `updated_at` is attributable event time and is not used as concurrency
authority because distributed worker clocks may skew.
Checkpoint advancement happens only after processing, so a crash or
cancellation beforehand leaves the prior frontier available for an idempotent
retry.

`AgentRecallProcessor` is the provider-neutral coordinator over those facts.
Given one exact agent, durable work context, namespace, access scope, prior
checkpoint, and `RecallSituation`, it selects one of three explicit paths:

- no checkpoint or a changed work context runs full-index knowledge recall;
- an unchanged context with newer source frontiers runs bounded delta recall;
- an unchanged context with no newer frontier returns an explicit no-work
  result without running retrieval.

The request requires an exact single-namespace `KnowledgeAccessScope` matching
the checkpoint namespace. A multi-namespace or privileged scope would couple
independent namespace frontiers and make unrelated changes trigger empty delta
work; callers must derive the narrow principal-authorized scope first.

Full-index recall is also evaluated inside the captured store frontier. Current
revisions materialized after its knowledge high-water mark, semantic projections
published after its readiness high-water mark, and relation lineage published
after the knowledge frontier are excluded from that result and remain eligible
for the next delta. Attached lineage resolves endpoint revision, lifecycle
status, and currentness at that same knowledge frontier while still requiring
live endpoint authorization, so a concurrent revision can neither leak future
metadata nor bypass a later access revocation. The processor does not
approximate this boundary with wall clock time or move the high-water read after
retrieval, either of which could cross or skip a concurrent commit.

Delta recall derives exact current revision references from only the bounded
change/readiness pages it processed. `KnowledgeStore.search_revisions()`
enforces that identity set together with the captured knowledge and readiness
frontiers inside in-memory, SQLite, and PostgreSQL ranking, including their
embedding variants. It never performs an unrestricted global top-k search and
filters afterward, so a relevant changed revision cannot be hidden by
higher-ranked unchanged records. The paired frontier also excludes semantic
readiness and attached relations published after capture. Its knowledge bound
uses the revision's latest materialization event, so deleting and recreating an
entry with the same ID and revision number cannot impersonate the captured
generation. Stale, retired, deleted, expired, or unauthorized referenced
revisions are omitted by the store's currentness and access boundary. A
relation-only change evaluates its canonical subject revision; a later endpoint
revision remains independently eligible through its own knowledge change.

Every processing result carries the exact work-context identity, captured and
safely processed frontiers, source events, deduplicated eligible revisions,
bounded recall diagnostics, and an optional `AgentRecallCheckpoint` proposal.
The processor never persists the proposal. A caller that will deliver the
materialized result must use `stage_recall_delivery()` so the exact result and
checkpoint compare-and-swap commit together; advancing that checkpoint first
would reopen the crash window this boundary closes. A truncated event page advances only
through its returned ordered prefix. If a retired entry makes an old readiness
event disappear from the current access view, the checkpoint's already proven
high-water mark remains the monotonic floor. A semantic timeout/failure leaves
the readiness cursor retryable even when the lexical knowledge cursor can
safely advance. A failed full-index semantic lane proposes no checkpoint, so a
new or changed work-context basis must retry the complete scan. A delta may
propose only lexical progress when an unfinished readiness frontier still
guarantees another attempt; if no such frontier remains, it likewise withholds
the proposal. Supplying the previously returned `AgentRecallFrontier` for an
unchanged-context delta keeps later observable source events outside that
retry. Exact currentness is deliberately reevaluated: if a referenced revision
became stale, it is omitted and its newer revision remains eligible through the
later change event. Durable replay of an already materialized delivery belongs
to the subsequent staging/delivery layer.

Operational failures from either required freshness read are normalized to an
`AgentRecallProcessingError` with a bounded change/readiness failure code and
the backend exception retained as its cause. Cancellation still propagates
unchanged, and no failure path constructs a checkpoint proposal.

This primitive does not wake agents, inject provider context, claim
`ContextExposure`, acknowledge notifications, or change the public knowledge
tools. Those remain separate scheduling, composition, exposure, and delivery
responsibilities.

### Atomic staged recall delivery

`AgentRecallDelivery` is the bounded, immutable handoff from checkpoint-aware
processing to a downstream delivery worker. It retains the exact serialized
`AgentRecallProcessingResult`, its fingerprint, the exact checkpoint and
checkpoint fingerprint, full-index or delta classification, work-context and
access authority, and staging attribution. Loading it materializes that frozen
result directly; it never re-runs retrieval or follows a newer, retired,
unauthorized, or deleted knowledge revision.

`AgentWorkContextStore.stage_recall_delivery()` commits the delivery and its
proposed checkpoint in one critical section or database transaction. The
delivery carries the explicit expected checkpoint revision. Exact replay returns
the existing record, while a reused delivery ID, operation ID, checkpoint
revision, stale checkpoint, or stale work context fails with a typed conflict.
If any checkpoint, delivery, or state write fails or is cancelled, neither the
stage nor checkpoint is visible.

The queue is scoped by the exact agent, task, namespace, and access-policy key.
`claim_recall_delivery()` returns only the oldest unacknowledged stage for that
key and uses an indexed, hard one-record lookup. A claim contains a worker ID,
attempt, state revision, and bounded lease. Renewal, explicit release for retry,
lease-expiry takeover, and acknowledgement all require the exact current claim;
stale workers cannot release or acknowledge a newer attempt. Claim and release
identities remain reserved after release or takeover so retries cannot silently
acquire a second identity. An exact retry converges only while its original
attempt remains retained, and it can return a claimed state only while that
lease remains live. Expired claimed or renewed replays fail with an expired
conflict; after takeover, claim and release replays fail with a typed superseded
conflict instead of returning the newer worker's claim authority.

Lease time is owned by the store clock. A new stage cannot claim a future
staging time, and release or acknowledgement evidence cannot claim a future
transition time. Caller attribution therefore cannot move the delivery clock
forward, extend a configured lease, or pin the oldest pending stage beyond its
bounded lease.

An acknowledgement records only that a durable downstream boundary accepted the
stage. Its typed reference may point to a `RecallReceipt`, `ContextExposure`, or
application handoff, but it does not create that evidence or claim provider
visibility, model attention, notification consumption, or task completion.
Provider composition and exposure transitions remain owned by their existing
runtime contracts.

A delivery keeps the recalled text, also after it was acknowledged.
[Erasing a knowledge entry](#erasing-an-entry-for-good) erases the deliveries that repeat it.

Storage revision 71 is a clean prerelease break. It installs only empty
delivery, state, claim, and release tables beside the checkpoint authority. It
does not infer or backfill deliveries from existing checkpoints, knowledge,
sessions, transcripts, receipts, or exposures, and there is no legacy read,
dual-write, or compatibility path.

### Idle recall subscriptions

Active runtimes continue to call `AgentRecallProcessor` inline. An idle task can
instead publish an immutable `AgentRecallSubscription` that binds one exact
agent, task, namespace, access-policy fingerprint, current work-context
revision/hash, admission policy, bounded query/facets, priority, minimum
interval, expiry, and active/paused/cancelled status. Updates are immutable
revisions guarded by compare-and-swap. Every declared facet must already belong
to the bound work context, so a subscription can narrow that task's retrieval
input but cannot silently acquire unrelated scope.

Each subscription owns an independent checkpoint stream derived from its
subscription ID and exact retrieval-shaping input. Two subscriptions over the
same agent, task, namespace, and access policy therefore observe the same
change frontier without consuming one another's progress. Schedule- or
policy-only revisions retain the cursor, while changing the query or facets
starts a fresh full-index stream so newly matching older knowledge is not
skipped. A scheduler must pass the claimed subscription's checkpoint key and
stream ID through processing and commit unchanged.

Facets are exact indexed filters, not extra search prose. Add the corresponding
`agent_recall_facet_aspect(field_name, value)` tokens to a knowledge entry's
`aspects` when publishing it. Values within one facet category are ORed, while
different categories are ANDed. A subscription without `query` performs a
bounded metadata-only lookup over those exact groups; unrelated text cannot
produce a match.

No background service is required. An existing application scheduler can claim
the oldest due subscription for the agent/task/namespace/access authority of a
checkpoint key, build its single-namespace situation with
`subscription.recall_situation()`, and then load and process the claimed
subscription's exact stream key. Claims use
store-clock leases, exact replay, renewal, release, expiry takeover, and stale
runner fencing. Paused, cancelled, expired, stale-context, unauthorized, or
already-waiting subscriptions are not due. Priority breaks ties only after the
oldest due time; it does not bypass scope or timing authority.

`commit_recall_subscription_evaluation()` has two successful material outcomes:

- weak or empty admitted material commits the successor checkpoint and an
  immutable silent evaluation receipt, without a delivery or wake;
- relevant non-empty material atomically commits the successor checkpoint,
  exact staged `AgentRecallDelivery`, immutable evaluation receipt, and one
  pending `AgentRecallSubscriptionWake`.

Failure or cancellation publishes none of those records. A pending wake
coalesces another evaluation for that subscription, while later knowledge and
index-readiness frontiers remain eligible after the wake is accepted. The
committed delivery is authoritative; wake recovery never re-runs retrieval to
reconstruct its payload.

The wake has its own scheduler claim/release/acknowledgement lifecycle. Wake
acknowledgement means only that the application scheduler durably accepted a
request to revisit the task. It makes the already staged delivery available to
the normal delivery lifecycle, but does not claim or acknowledge that delivery,
mutate a `TaskStore` record, dispatch a provider call, create a `RecallReceipt`
or `ContextExposure`, assert model attention, or consume a notification. The
runtime must later claim and acknowledge the delivery against its actual
downstream evidence boundary.

Storage revision 73 is a clean prerelease break because processing results now
bind their exact retrieval-shaping input and every subscription has an isolated
checkpoint stream. Every staged delivery must project that processing-result
schema version into a constrained column, so a process running the older
contract cannot insert an unreadable result after migration. Revision 73 is for
fresh schemas only: databases with the older checkpoint shape are rejected and
must be recreated. It installs empty subscription revision/head/publication,
runner claim/release/state, evaluation, and scheduler-wake claim/release/state
tables with bounded indexes. It does not infer or backfill records from tasks,
contexts, checkpoints, deliveries, knowledge, sessions, receipts, exposures,
or notifications, and it adds no compatibility or dual-write path.

The nearby context concepts have different lifetimes and owners:

- `RecallSituation` is ephemeral caller input for one retrieval boundary. Its
  optional `work_context` text may be derived from a durable
  `AgentWorkContext`, but the two are not interchangeable.
- A provider-facing memory focus or future memory delta is a bounded context
  composition outcome. The runtime context composer alone decides its content
  and placement; the durable work-context store does not inject either.
- `TaskStore` and application workflow state retain scheduling, lifecycle, and
  authority. Work-context workflow fields are descriptive foreign identities,
  not control-plane commands.
- `RecallReceipt` records retrieval and admission, while `ContextExposure`
  records what reached a provider boundary, including memory an earlier
  interaction sent and the request still carries (`carried_receipt_ids`).
  Neither fact can be inferred from a recall checkpoint.
- A future notification consumer must keep its own delivery/consumption
  evidence. Advancing a checkpoint does not acknowledge a notification.

## Bounded cross-source recall

`RecallEngine` runs registered `RecallSource` adapters concurrently under
per-source and overall deadlines, validates their independently ranked lanes,
and fuses them with weighted reciprocal-rank fusion. The built-in
`KnowledgeRecallSource` contributes separate lexical and semantic lanes;
`TranscriptRecallSource` contributes a narrative transcript lane. Every source,
channel, candidate list, record representation, and combined result has an
explicit count or byte ceiling.

The lexical knowledge lane is authoritative for the built-in knowledge source.
Its optional semantic lane runs concurrently under its own deadline; an
unsupported, failed, or timed-out semantic lookup is recorded as partial lane
coverage without discarding successful lexical evidence. A source-level lexical
failure still follows the source's required/optional policy.

`RecallEngineConfig.max_result_bytes` bounds the canonical serialized
`RecallResult`, including diagnostics and continuations rather than only the
candidate text. If the metadata-only result cannot fit, recall fails closed.
Sources declare which of their channels accept continuation cursors; supplying
a cursor for a non-pageable channel is rejected instead of silently ignored.
Pageable sources provide the exact frontier after every ranked hit. When fusion
or the result-byte ceiling omits candidates, recall advances a channel only
through its contiguous ranked prefix whose candidates are actually returned.
An omitted candidate is therefore eligible on the next page rather than being
silently skipped.

Callers construct an immutable `RecallSituation` with the current query,
optional bounded recent conversation or work context, an explicit
`KnowledgeAccessScope`, a knowledge namespace, and the exact session IDs that
may be searched. Knowledge filters execute inside `KnowledgeStore`. Transcript
filters execute inside `SessionStore`; missing and inaccessible-by-omission
session IDs are indistinguishable to the search result. Recall never discovers
tenant/session authority or widens the caller's scope.

`RecallResult` contains deterministic fused candidates, exact canonical
identity and revision, a bounded representation, content hash, source-specific
locator, fusion diagnostics, and per-source coverage state. Unsupported or
temporarily omitted optional lanes are not described as complete. A required
source failure fails the recall request; an optional source can be represented
as unavailable without inventing empty complete coverage.

`KnowledgeRecallSource(..., lineage_limit=N)` can additionally attach a
`KnowledgeLineageResult` to the highest-ranked bounded set of exact knowledge
records. `lineage_limit=0` is the default, so applications that do not request
lineage pay no inspection cost. Enrichment never changes a lexical or semantic
rank. It exposes typed exact-revision references: `supersedes`,
`superseded_by`, `derived_from`, `derivation_source_for`, or `contradicts`.
An unresolved current contradiction identifies the other active revision as an
explicit alternative; it never labels either side as the winner. Archived
predecessor text is not recalled or copied into the lineage projection.
Before attachment, the recall adapter revalidates the store page against the
exact bounded query and requires the recalled revision to remain current and
active in the lineage snapshot. An intervening advance fails the source closed
instead of returning a candidate and explanation from conflicting lifecycle
snapshots.
Recall caps enrichment at 100 records, 100 links per record, 64,000 bytes per
lineage page, and a 1 MB configured aggregate reservation. Repeated chunk
records for the same exact revision share one store inspection but each consume a record
slot and only selected records receive the projection. Lower constructor bounds
are recommended for interactive paths; the defaults select at most 10 records
and reserve 8,192 bytes per selected record.

Every fusion implementation has an immutable strategy identity which must match
the caller's versioned fusion configuration and the returned diagnostics. A
custom strategy may rank differently, but cannot claim the built-in WRRF
identity or alter source evidence, channel coverage, or provenance.

Transcript search indexes only `TextPart` content from user and assistant
messages. Thinking, tool calls/results, provider state, and system messages are
not searchable or returned. A canonical case-folded document uses collision-free
hex identities for ordinary terms and fixed-size SHA-256 identities for long
terms to preserve Python word boundaries across the in-memory, SQLite FTS5, and
PostgreSQL GIN-backed implementations. Phrase adjacency and distinct-term
coverage outrank bounded term frequency. SQLite and PostgreSQL intersect opaque
session terms inside their full-text indexes, while memory addresses only the
selected session posting lists. All three use the same explicit scope,
relevance order, pagination, byte, and scan contract. Exceeding the scan
ceiling yields no fabricated partial ranking or continuation; coverage is
reported incomplete so a caller can deliberately raise the bound and retry.
The index version includes the runtime Unicode database used by Python's word
matching and case folding. Durable SQLite and PostgreSQL stores persist that
tokenizer identity and fail startup on a mismatch, naming both Unicode database
versions and the running Python version; operators must use a clean
revision-46 database rather than mixing index writers with different Unicode
semantics. Cayu does not rewrite existing transcript rows or repair this
mismatch.

SQLite session-store reads return caller cancellation and recall deadlines
promptly. Because Python cannot stop an already-running SQLite worker thread
safely, the physical read remains fenced behind its connection lock until it
settles; later reads and shutdown cannot reuse that connection in the meantime.

Recall is retrieval only. `AutomaticRecallPolicy` is a separate calibrated
admission primitive that classifies the fused head as strong memory focus,
bounded preview offers, or silent candidates under explicit count and byte
bounds. `AutomaticRecallContextPolicy` runs that boundary once for a real user
interaction, freezes the redacted provider-neutral contribution through retries,
tool rounds, repair, compaction, and recovery, and expires it at the next real
user message. It never mutates the durable transcript.

Silent automatic recall does not prove that knowledge is absent. Applications
can combine it with [explicit search when evidence is insufficient](knowledge-search-fallback.md),
using existing scoped tools without loosening the admission gate.
Alternatively, [opt-in knowledge offers](knowledge-offers.md) demonstrate bounded
rank-only previews with read/search tools, without changing strong-injection defaults.

Applications whose knowledge store supports bounded change/readiness streams and
frontier-restricted revision search can opt into `MemoryDeltaPolicy`. The base
`MemoryFocus` remains byte-stable. At a later safe model boundary, an accessible
knowledge-frontier advance may append a bounded, separately rendered `MemoryDelta` for an
exact newly relevant revision. Delta ranking uses a derived knowledge-only fusion
configuration, so transcript candidates cannot consume the changed-revision head. An
unchanged frontier performs no recall. Every attempted boundary records a typed
`MemoryDeltaRefreshOutcome`; transiently incomplete semantic recall retains the prior
committed frontier for one bounded later retry, while complete empty, omitted, and appended
outcomes advance it. One provider composition and exposure record binds the base receipt
plus every delta receipt; nothing is written into user or assistant transcript history.

The same delta policy can separately opt into deterministic re-anchoring after the
wrapped context policy demonstrably removes the original automatic-memory projection.
Re-anchoring is not triggered by age, prompt position, or a guess that a model forgot.
It requires an earlier acknowledged or completed `ContextExposure`, an exact exposed
knowledge representation, a fresh strong-match recall against the compacted current
task and current access scope, and confirmation that the referenced revision is still
current. A qualifying revision is rendered as another append-only `MemoryDelta` for
one model step. Later steps must re-establish all of that evidence, and per-item repeat,
boundary-distance, refresh, item, byte, and deterministic estimated-token budgets stop
unbounded repetition. Missing, truncated, contradictory, superseded, deleted, archived,
expired, inaccessible, or stale-index evidence fails closed. Here truncation refers to
exposure history or an individual restored representation; a bounded retrieval head may
be partial and lexical-only stores remain supported. Restoration always applies the
`cayu.query_concepts.v2` relevance gate before the configured score threshold, even when
base admission uses rank-only scoring. Cayu still makes no claim about
provider attention or a precise lost-in-the-middle location. The credential-free
[cross-source example](../examples/cross_source_recall.py) shows retrieval and admission as
explicit separate steps; the checked re-anchor evaluation exercises the complete runtime
composition and exposure path.

## Recall receipts and context-exposure evidence

`RecallReceipt` is an immutable, bounded record of one already-computed recall
and admission operation. It binds the situation, engine/configuration/policy,
access-scope fingerprint, source frontier, honest source coverage, exhaustive
outcome counts, and every admitted or offered representation by canonical
identity, revision, representation ID, content hash, locator, reason, and
fusion rank. It does not store query text, recalled text, prompt text, or
provider payloads. An unavailable or failed source is explicitly incomplete;
it cannot masquerade as an empty complete search.
Locators are a closed union for exact knowledge-entry revisions, knowledge
chunks, and transcript messages. Custom sources retain only a domain-separated
keyed fingerprint of their canonical locator, never the arbitrary locator
object itself. This keeps replay identity exact without turning the evidence
store into a path for credentials, queries, or source-specific private fields.
Private situation, access-scope, configuration, frontier, composition, profile,
policy, tool, and request material is bound through `KeyedEvidenceFingerprint`:
a domain-separated HMAC-SHA-256 digest plus a non-secret key ID. Raw SHA-256 of
low-entropy private material is rejected as a receipt/exposure field because it
would create an offline guessing oracle; HMAC keys never enter the record.

A receipt proves what retrieval inspected and selected. It does **not** prove
that a provider saw the material. `ContextExposure` records that separate fact
as a compare-and-swap lifecycle for one exact model and provider attempt:

- `planned`: context composition selected exact contributors and receipt IDs;
- `prepared`: the provider-neutral request was prepared;
- `dispatch_started`: durable dispatch intent was committed before network I/O;
- `acknowledged`: provider or recovery evidence establishes acknowledgement;
- `completed`: provider or recovery evidence establishes completion; and
- `failed`, `cancelled`, or `indeterminate`: conclusive or explicitly ambiguous
  terminal evidence prevents a guessed success.

Only `acknowledged` or `completed` is positive provider-exposure evidence.
`planned`, `prepared`, and `dispatch_started` must never be counted as “the
model saw this.” A provider request ID is retained only when the adapter can
expose one safely; acknowledgement can still be proven by a bounded internal
evidence reference when no such ID is available.

`RecallItemExposure` links each exact recalled representation in the planned
composition back to its immutable receipt item. Stores reject altered hashes,
locators, identities, duplicate receipt items, cross-interaction links, and
mixed receipt/exposure key identities, or reused model/provider attempt identities.
A receipt records the model step where
recall ran; structured-output repair and other later model steps in the same
interaction may link that frozen receipt through their own distinct exposures.
Lifecycle transitions carry an exact
expected state and revision. Concurrent writers therefore produce one winner
and a typed conflict instead of a lost update; replaying the same transition ID
returns the current durable record.

The `SessionStore` evidence surface provides exact create/load, bounded
session-scoped keyset pages, item lookup, and fenced transition methods.
In-memory, SQLite, and PostgreSQL implementations share one conformance suite.
Every record and page has item-count and serialized-byte bounds, cursors are
bound to their query scope, and page reads use bounded lookahead rather than a
full remaining-row count. Deleting the owning session cascades its receipts,
exposures, and item links. Custom stores advertise the complete surface with
`supports_recall_evidence = True`.

`AutomaticRecallContextPolicy` builds its receipt from the same frozen
`RecallResult` used for admission; it does not rerun retrieval or reconstruct a
frontier later. Receipt persistence succeeds before the automatic-recall
checkpoint can authorize context composition. The checkpoint binds the receipt
ID and exact durable receipt-document digest to the exact rendered manifest
with a purpose-separated HMAC, so substitution fails closed at the provider
boundary without persisting the key.
After context selection,
compaction, pressure handling, tool/structured-output preparation, and provider
request construction have settled, Cayu fingerprints that exact final
`ModelRequest`, creates the attempt's planned/prepared exposure and item links,
and includes the exposure identity in the durable model-completion stage.
Recall items removed completely by later context selection receive no item link;
an altered automatic-memory envelope fails closed instead of being misreported.
`dispatch_started` is committed inside the final pre-network fence sequence,
before the budget dispatch fence. The exact model-stage dispatch receipt remains
the last local durable fence before provider-controlled code. If any required
receipt, exposure, item-link, or transition write fails, the provider is not
called and budget reservations have not been marked dispatched. When optional
provider-backed input counting is enabled, a memory-bearing request crosses this
same fence before the counter receives it and the later model call reuses the
exact prepared dispatch. Recovery closes
an exposure as failed when that final model-stage receipt is absent; a
receipt-bearing synchronous attempt remains conservatively ambiguous.

The first normalized non-error provider response establishes acknowledgement. A
normalized completion records `completed`; an error-only response records `failed`
without claiming positive exposure, while an error after output preserves the
earlier acknowledgement in its history. Typed authentication
rejections and context-overflow exceptions end that attempt as `failed` even
when the adapter raises them before yielding a frame; cancellation and transport
paths record cancellation only when adapter evidence proves it and otherwise
finish as `indeterminate`. Generic retries get distinct model,
provider, and exposure attempt identities while retaining the same composition
fingerprint. Context-overflow recovery rebuilds and fingerprints the replacement
request. Durable background-operation recovery advances the original exposure
with recovery acknowledgement/completion evidence. A local connection or worker
loss after the durable operation acknowledgement leaves that exposure open for
recovery; explicit unavailable recovery closes it as indeterminate. An unrecoverable
synchronous dispatch becomes indeterminate and requires the runtime-owned
`CayuApp.recover_model_completion_stage(...)` operation.

Automatic recall therefore requires a recall-evidence-capable `SessionStore`
and a keyed `RequestFootprintConfig` (`fingerprint_key_id` plus
`fingerprint_key`). Cayu derives a purpose-separated in-memory HMAC key for
memory evidence; the configured secret and derived key never enter checkpoints,
events, receipts, or exposures. Missing evidence capability or key material
fails context construction before recall or provider dispatch. `off` mode does
not require either capability.

Storage revision 51 only creates empty evidence tables and indexes. It does not
scan runtime history, synthesize receipts for past recall, or carry a legacy
reader/writer path. Existing sessions remain unchanged; evidence exists only
for operations that explicitly publish it through this contract.

## Bounded public memory attribution

`runtime_evidence(...)` projects receipts, context exposures, item links, and exposure
lifecycle into the versioned `cayu.memory.attribution.v1` contract. Consumers do not
scan raw events or the private store. `trajectory_from_session(...)` promotes the same
typed section through a read-only path; it does not run application, provider, tool,
environment, hook, or recovery behavior.

Projection completeness and provider exposure are deliberately separate. The section
reports `complete`, `truncated`, `unavailable`, `redacted`, or `contradictory`, while
each exposure retains its own lifecycle, including `indeterminate`. A missing row that
was bounded away is never reported as complete empty success. Count, source-byte, and
projection-byte bounds are global to the report or trajectory rather than multiplied by
session count, and `*_count_at_least` fields state what is known without an unbounded
count query.

Portable receipt, exposure, interaction, and item identities are session-scoped,
domain-separated HMAC aliases. The projection never emits memory or prompt text,
queries, transcript/provider bodies, credentials, embeddings, arbitrary metadata or
source names, raw locators, raw content hashes, or hidden reasoning. If alias key
authority is unavailable while rows exist, the result is explicitly `redacted` and the
private rows are not released. A broken receipt/exposure/item relationship is
`contradictory` and likewise releases no projected records.

## Storage-enforced access

Every built-in knowledge operation requires a `KnowledgeAccessScope`. A store
may bind one scope at construction for a single trusted principal, or a caller
must pass `access_scope=` on each operation. Omission never means global access;
trusted maintenance uses the explicit `KnowledgeAccessScope.privileged()`.

The application—not Cayu—maps authentication, users, organizations, and RBAC to
generic constraints:

- allowed namespaces;
- required labels;
- allowed visibility classes;
- optional allowed source types and source identities;
- allowed lifecycle states; and
- expired-material eligibility.

Query filters can narrow those constraints but cannot widen them. Stores apply
the scope in typed ID reads, chunk reads, list/search candidate selection,
writes, lifecycle changes, deletion, publication receipts, review/indexing, and
embedding jobs. Inaccessible ID reads return no entry/chunks so they do not
become an existence oracle; an attempted inaccessible mutation raises
`KnowledgeAccessDenied`. Chunk identities are global storage identities: every
chunk-writing path authorizes an existing chunk's owning entry before reporting
occupancy. A foreign-scope collision therefore raises `KnowledgeAccessDenied`,
while an authorized collision raises the backend-independent
`KnowledgeChunkConflict` without leaving a partial entry, chunk set, or receipt.

An exact historical entry or chunk read must satisfy the scope twice: against
the requested immutable snapshot and against the logical entry's current
revision. Archiving, deleting, expiring, relabeling, or otherwise restricting a
current revision therefore revokes ordinary access to its history; only an
explicit scope that can read both states can audit it. Mutation authorization is
slightly different by design. A principal that can mutate the current revision
may append an `archived` or `deleted` successor without gaining read access to
that retirement state. Promotion or reactivation into any other state still
requires the destination state and every other destination attribute to satisfy
the scope.

```python
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope, KnowledgeQuery, KnowledgeVisibility

scope = KnowledgeAccessScope.for_namespace(
    "acme-support",
    required_labels={"project": "billing"},
    allowed_visibilities=[KnowledgeVisibility.PROJECT],
    allowed_source_types=["document"],
)
store = InMemoryKnowledgeStore(access_scope=scope)
result = await store.search(
    KnowledgeQuery(text="refund approval", namespace="acme-support")
)
```

An application that keeps several namespaces with their own scopes binds one store
to each. `ApplicationStores.knowledge_store_for(scope)` builds such a store in the
database `open_application_stores` selected, sharing its PostgreSQL pool (see
[Application stores](session-store-targets.md#application-stores)). Parts that
get only the app reach those stores as `app.application_stores`.

Runtime environments and `CayuApp` defensively copy the application scope and
carry it to model tools and automatic knowledge context. Administrative review
routes require the app's explicit scope as well.

### Per-agent scope

Agents on one store share its knowledge unless one is registered with an
`AgentKnowledgeScope`, which narrows the application's scope for that agent:

```python
from cayu.storage import AgentKnowledgeScope

app.register_agent(
    AgentSpec(name="researcher", model="..."),
    tools=[SearchKnowledgeTool(), RememberKnowledgeTool()],
    knowledge_scope=AgentKnowledgeScope(
        namespace="research",
        read_namespaces=["shared"],
        required_labels={"team": "research"},
    ),
)
```

The agent reads `namespace` and `read_namespaces`, sees only entries carrying
every `required_labels` label, and writes only into `namespace`. Registration
refuses a scope naming a namespace the application's scope doesn't allow, or a
label value the application's scope requires otherwise. Visibility, lifecycle
state, source and expiry stay the application's.

The runtime narrows every knowledge operation the agent's sessions make in their
tool calls and context building, inside the store, whatever scope the operation
was given and whichever store it reaches: the knowledge tools, a tool holding a
store of its own, and automatic recall. `remember_knowledge` writes into the
agent's namespace with its labels, and `search_knowledge` and `find_knowledge`
look there when the model names no namespace; point an automatic recall policy's
`knowledge_namespace` at one of the agent's namespaces. Agents sharing a
namespace with different required labels keep separate entries for the same
text.

A child session (a subagent, or a run a tool starts through `ctx.agents`) works
under its coordinator's scope and its own agent's together: every scope narrows
in turn, so an unscoped subagent inherits its coordinator's and a scoped one can
only narrow it further. Its writes land in the innermost scope's namespace, and
must also be one every enclosing scope writes to.

A session's whole effective scope is decided once, when it is created, and
stored on the session itself as data, in the runtime-owned
`cayu:agent_knowledge_scope` metadata entry: the scopes its parent stored, its
parent's own agent's scope, those of the agent work it is created in, and its
own agent's registered scope. Caller metadata can add to it but never remove
it, and later changes to the session's ancestry don't touch it. At run time a
session's scope is that entry narrowed again by its own agent's currently
registered scope, so tightening an agent's scope applies to its existing
sessions, while loosening it doesn't widen sessions created before. A
background or durable subagent run by a worker that registers only that
subagent, a child whose coordinator was deleted, a workflow step and a fork all
keep the scope of the session they came from. A fork (including a rollover
successor, and a fork onto another agent) also takes the source agent's
registered scope at the fork boundary, which covers a source stored before its
agent had a scope; forking requires the source's agent to be registered, so it
can't come out unrestricted where that agent is unknown. A workflow started
outside any agent's session adds none. An entry that can't be read refuses the
session's knowledge operations.
An agent without a scope and outside any scoped session works in the whole
application scope. Work outside an agent's session (application code, curation,
maintenance, review routes, and a task's handler) isn't narrowed. A scope that
shares no namespace with an operation's scope, or requires a label value it
excludes, is refused with `KnowledgeAccessDenied` rather than widened.

Publication receipts retain an immutable authorization projection, so an exact
idempotency replay remains available after hard deletion without depending on a
current entry or leaking a different namespace. Database revision 41 is a clean
break for that projection; existing populated receipt tables are not guessed or
backfilled.

## Revision-bound evidence and atomic changes

`KnowledgeEvidence` records what speaks for or against one exact knowledge revision. Evidence
is immutable, has a global ID, belongs to an exact entry revision, and may bind
to one exact chunk from that revision. Its source identity is deliberately
generic: a source type plus an ID or URI, a source revision or hash, a durable
locator, an `origin`, `supporting` or `contradicting` role, and a `live`, `detached`, or
`retained` disposition. Locator and metadata objects are bounded durable JSON;
they do not become provider-specific columns.

Create, append, and owned publication accept `evidence=` and commit the entry,
chunks, evidence, and metadata-only `KnowledgeChange` atomically. Lifecycle-only
successors (status transitions and tombstones) inherit evidence under new
deterministic evidence IDs and rebind chunk evidence by chunk index. A caller
that materially changes content must supply evidence explicitly; omission means
the new revision has no evidence. Exact publication replay writes nothing, and
the publication request digest covers evidence as well as the entry and chunks.
The historical revision-42-to-43 transition preserved exact empty-evidence
receipt replay. Revision 60 supersedes that upgrade posture: a populated
pre-60 knowledge schema is deliberately not migrated or interpreted.

Corroboration uses the `supporting` role. When `remember_knowledge(same_as=ENTRY_ID)`
records another session as a source of an existing entry, the entry's successor
revision keeps its text and status, carries its evidence forward, and adds one
`supporting` evidence record for that session, with a `cayu:corroboration` metadata
summary whose `source_count` review queues sort by. The tool contract is in
[runtime contracts](runtime-contracts.md); `cayu.knowledge.corroboration` holds the
helpers that read it.

Evidence with the `contradicting` role says that a source disagrees with the revision. It
changes nothing by itself: the entry keeps its status and confidence, and a later revision
carries the evidence on as it does the other roles. An activation request's `evidence`, and
the receipt that keeps it, leave it out. The policy that is asked finds it in
`request.candidate_contradicting`, which is `None` on a request read back from a receipt; a
reviewer reads it from the stored pending revision. A publication routed to review is refused when its evidence, what
contradicts it included, is more than a reviewed decision reads (`ValueError`). A learning
source (`LearningSourceReference`) can't have this role.

`remember_knowledge` takes `supporting` and `contradicting`, lists of what the model saw for
and against a new note. An item is a knowledge entry (`entry_id` and the `revision` read) or
another source (`kind`, `reference` and `fingerprint`). One source can't be on both sides. A
cited entry that the session can't read is refused with the same words as one that doesn't
exist, and nothing is stored. Cayu's own records (sessions, tool calls, artifacts) can't be
cited. Text that is already known as a live entry keeps its evidence as it is, and the answer
says `evidence_recorded: false`. When a contradicting source is among what wasn't recorded, the
answer warns that the entry stands as if nobody had contradicted it, names the source's place
in the call (`contradiction_not_recorded` lists them), and says what the model can do:
`revise_knowledge`, `retire_knowledge` or `flag_knowledge` for a kept entry, whichever the
agent has, or telling the user. With evidence or a confidence of its own, a pending entry
isn't given a new basis by repeating it either, since that revision would drop them.

With `evidence_confidence` in its `RememberKnowledgePolicy` the tool also takes a `confidence`
from 0 to 1, limited by the evidence. The application chooses the numbers; Cayu ships none, and
without them a model can't give a note a confidence:

```python
from cayu.knowledge.evidence_confidence import EvidenceConfidence

policy = RememberKnowledgePolicy(
    # At most 0.3 with no support, 0.6 with one source, 0.9 with two or more,
    # and at most 0.6 once anything contradicts the note.
    evidence_confidence=EvidenceConfidence(levels=(0.3, 0.6, 0.9), contradicted=0.6)
)
tool = RememberKnowledgeTool(policy=policy, counts_as_evidence=is_confirmed)
```

A supporting source counts when it is a kept entry, still at the revision cited (read just
before the note is built: one revised between that and the write still counts), and the
application's own `counts_as_evidence(entry)` says yes. Without that test every such entry
counts, one that the same model wrote and nobody reviewed included. A `kind` and `reference`
are recorded but never raise the confidence, since nothing checks them; anything cited as
contradicting lowers it. The confidence is the one at the time of writing and isn't
recalculated: when a cited entry is changed, archived or deleted later, or the application
changes its numbers, the note keeps the confidence it has. A revision that keeps the text
keeps it too (another title, kind or status, or another session that says the same). One
that rebuilds the text has neither the evidence nor this confidence, which
`confidence_for_new_text(entry)` leaves out; a confidence that the application set itself
carries over. A model's own rewrite of the text is weighed anew
([below](#letting-the-model-revise-or-retire-kept-knowledge)). The entry's `confidence` is the lower number. Its
metadata keeps what was asked for under `cayu:confidence` (`requested`, `highest`, and how
many sources counted), `requested_confidence(entry)` reads it, and the model is told. A
reviewer sees both: `cayu knowledge show` prints `confidence` and `confidence_asked_for`, and
the server's detail route returns the metadata.
The server's routes return the one asked for as `confidence_asked_for`, when the evidence
lowered it, and the dashboard shows it beside `confidence`.

`read_knowledge` returns the revision's evidence as `evidence`, what contradicts it first,
and lists it under "Evidence against it", "Evidence for it" and "Comes from".
`cayu knowledge show ENTRY_ID` prints one row per record. Each gives the role, the source's
type, id, URI and revision, and when it was recorded, never the `locator` or `metadata`.
Evidence of the type `knowledge_revision` names another entry. When the reader may not read
that entry, or it is gone, the record is left out and nothing says so. `read_knowledge` and
the server's detail routes say that evidence comes from a session, not from which one.
`read_knowledge` shows at most `max_bytes` of evidence, and then sets `evidence_truncated`.
A store that can't return evidence leaves `evidence` out of the tool's result.

The databases keep contradicting evidence in a table of its own, which a release from
before the role ignores. After rolling back to one, a revision it writes doesn't carry the
contradicting evidence on (the earlier revision still has it), and its retention doesn't
protect a session or artifact that only contradicting evidence names.

`read_evidence(...)` applies the same current-plus-historical authorization rule
as entry and chunk reads and returns a record/byte-bounded result. Evidence IDs
are global storage identities. An authorized collision raises
`KnowledgeEvidenceConflict`; a foreign-scope collision raises
`KnowledgeAccessDenied` without revealing its owner.

Every successful canonical mutation publishes one ordered `KnowledgeChange` in
the same transaction: create, content revision append, lifecycle transition,
tombstone, hard delete, or expiration. Changes contain identity, revision,
kind, operation ID, sequence, and commit time only—never knowledge text,
evidence locators, or source payloads. Authorization uses immutable before/after
audiences captured with the mutation. A scope that loses access receives the
change so it can remove stale derived state, while a scope that gains access can
materialize the successor. Creation has only an after audience; hard deletion
and expiration have only a before audience. Expiration eligibility is frozen at
publication, and removal signals remain visible to scopes that could have
materialized the entry before expiry, so delayed consumers do not silently lose
cleanup work. For revision-42 entries without a publication audience, revision
43's durable migration timestamp supplies that visibility baseline without
fabricating historical changes.

`read_changes(...)` returns bounded sequence pages with at most
`MAX_KNOWLEDGE_CHANGE_LIMIT` records and an accessible
high-water mark that always comes from committed store state, never from the
caller cursor. A cursor beyond the store's current sequence is rejected; a
cursor may legitimately exceed one scope's accessible high-water, in which case
continuation does not move backwards. After a full scan,
`initialize_change_consumer(...)` binds a
new consumer cursor to the high-water captured before that scan; the operation
is idempotent but cannot reset an active or already-started consumer.
Scope-bound consumers then use `claim_change`, `acknowledge_change`, and
`release_change` for fenced, leased, at-least-once delivery. A consumer ID is
permanently bound to the canonical digest of its access scope; concurrent
workers cannot acknowledge one another's claims, expired or stale claims fail
closed, and exact acknowledgement replays remain idempotent after later cursor
progress. Lease eligibility uses a store-owned clock; PostgreSQL uses its
database clock in production so worker clock skew cannot extend or revive a
claim. SQLite/PostgreSQL cursor and acknowledgement state survives restart.
This change stream is canonical mutation publication, not derived-index
readiness.

`newest_change_sequence()` answers the store's current change sequence, whatever
scope wrote the change, in one indexed read: a cheap way to tell that something
may have changed, never what. The cursor check above already reveals that
sequence to any scope. A store that doesn't override it reads its newest
accessible change through `read_changes`.

### Erasing an entry for good

`delete_entry` keeps the text unless it is given `hard=True`, and flags about an entry quote it
from another store. Recall staged for an agent repeats it from a third.
`erase_knowledge_entry` (`cayu.knowledge.erasure`) removes all of them:

```python
from cayu.knowledge.erasure import erase_knowledge_entry, preview_knowledge_erasure

stores = {"notices": app.notice_store, "work_contexts": app.work_context_store}
preview = await preview_knowledge_erasure(store, "customer-note", **stores)
result = await erase_knowledge_entry(
    store,
    "customer-note",
    expected_revision=preview.revision,  # what whoever decided this saw
    expected_sha256=preview.sha256,
    **stores,
    erased_by="ana",
    reason="The customer asked for it.",
)
```

The entry goes first with every revision, chunk, evidence record and relation, then every flag
about it, settled ones included, then the recall deliveries that repeat it. The stores share no
transaction: if the call is cut short in between, calling it again with the same arguments removes
the flags and deliveries that are left. An entry
that changed since `expected_revision` stays, with its flags, and raises
`KnowledgeRevisionConflict`. So does another entry that was created under the ID after the first
was erased: its revisions start over, so the revision alone could name it, and `expected_sha256`,
the digest of the whole revision, tells the two apart. Two entries with the same ID, revision and
content have the same digest, and here that is right, since erasing either erases the same text.
For an entry that is already gone, `preview.sha256` names the removal that took it, so what a
later entry under the ID left behind isn't erased for it. The digest of an entry that was still
there finishes only an erasure: when the latest entry under the ID expired and was pruned, its
flags stay until you preview it.

A store often sees more than one reviewer looks after. `namespace` and `labels`, on both calls,
limit an erasure to entries in them, and the store checks that in the transaction that deletes.
Only the latest entry under an ID counts: one that was in your namespace before doesn't let you
erase what is under the ID elsewhere now. Entries and maintenance proposals outside the limit
aren't named. Sessions and flags go by the ID alone, so an earlier entry under the same ID can
have some that are named, and its flags go too.

A maintenance proposal repeats the text of the replacement entry it is about, in its plan and
often in its rationale and the reviewer's reason. Erasing that entry erases the proposal, its
governance route and its decision in the same transaction, decided or not. What stays is a
record without text (`read_maintenance_erasures`, also in `result.proposals`): the ids, who
proposed and decided, and when. A retry of the proposal or its decision is refused with
`proposal_erased`; from an older release that still uses the database, the database refuses it.
A decided proposal can outlive a replacement that was pruned as expired, and erasing the pruned
revision erases it too; the scope must see both the proposal and the entry as it was pruned.
A refused erasure changes nothing. The sources stay as an approval left them, archived, and are
listed in `archived_sources`: if the text came from one of them, erase that entry too.

`read_removals(entry_id)` says when an entry was erased or pruned as expired, and who erased it
and why. The change feed says only that it went, because it reaches every reader whose scope
could see the entry. Decide yourself who may read the rest, and don't repeat in `reason` what
you erase. An entry erased by a release from before this record has nobody named.

What stays:

- the sessions that wrote the entry, vouched for it or were shown it, which hold its text; delete
  those too if it must be gone, and a session that is running keeps it in its context. A session
  that an agent's recheck or a proposed merge ran holds it too, and so does a fork of any of these;
- other entries: a proposal to change or retire it (kept, dropped or waiting) is an entry with
  the new text or this one, a merge made from it repeats it, and an entry that cites it or is
  linked to it may quote it;
- flags and maintenance proposals about other entries that quote it;
- recall that a worker already claimed, wherever it put it, and recall deliveries in a store that
  you don't pass as `work_contexts` (then `deliveries` and `deliveries_erased` are `None`);
- the names in `erased_by`, `proposed_by` and `reviewer`, which the application sets: give
  them an identifier, never a text;
- receipts and the change line. They hold no text, but they can hold hashes made from it, and
  someone who can guess a short text can confirm the guess with one;
- exports, backups, logs, and what the model provider keeps.

A model that still has the text may propose it again, since the memory of a rejected entry is
erased with it.

**Staged recall** goes a whole [delivery](#atomic-staged-recall-delivery) at a time, whoever it is
for, because its digest covers everything it carries. The preview counts the deliveries that a
worker has acknowledged apart from those that none has (`deliveries.waiting`), and says how many
of the latter carry other entries too (`waiting_with_other_entries`), whose recall is lost with
them. A worker that claimed a waiting delivery was given its text and may keep a copy, which the
erasure can't reach. Processing the same work context again doesn't bring the other entries back,
since the checkpoint has moved past them. To stage those entries again, publish the task's work context with a change, process
it, and stage the result under a new delivery and operation ID: a changed context reads the whole
index again. For a subscription, publish a revision of it bound to the changed context.

A worker that claims a delivery and finds it erased is refused: renewing, releasing or
acknowledging the claim raises `AgentRecallDeliveryConflict` with `unknown_delivery`
(`AgentRecallSubscriptionConflict` with `unknown_wake` for a subscription's wake, which goes with
its delivery). Drop the work and claim the next one. A claim hands the text over, so renew it right
before you use the text when much time has passed. The checkpoint stays, so the same result can't be
staged a second time. Deliveries are found by the entry's ID alone, since they don't name the
knowledge store: when several stores share one work-context store and an ID, the others' go too.
A delivery staged after the erasure from recall that was read before it stays; erase again to
remove it. `read_recall_deliveries_with_entry(entry_id)` and
`erase_recall_deliveries_with_entry(entry_id)` do the same on the work-context store itself.

`CayuApp(work_context_store=...)` names the store, which the server's routes then use too. An app
on the stores of `open_application_stores` has the one in the same database without being told.
The lookup reads an index, not every delivery. While PostgreSQL has no valid one, as after a
migration that was stopped, it finds the same deliveries by reading the whole table.

`preview_knowledge_erasure(store, entry_id, **stores)` says beforehand what goes: how many
revisions, chunks, evidence records, relations, flags, deliveries and activation receipts (each
receipt repeats the whole entry), and which maintenance proposals, because it is their
replacement. It names the entries, proposals and sessions above that the knowledge store knows of,
and changes nothing. For an entry that is already gone it says what is left: a pruned one leaves
its activation receipts, which erasing it removes. Which sessions wrote such an entry, and what it
was linked to, went with it. A store bound to the default access scope sees active entries only,
and an archived or dropped entry keeps its text too: host code passes `every_status=True` to both
calls to reach those as well. It is refused inside an agent's run.

`SessionStore.knowledge_reader_sessions(entry_id)` names the sessions that were shown the entry:
by a search, a read, a listing or recall, or because a recheck or a proposed merge of it ran them,
with the sessions forked or started from them. It reads every retained lookup, so ask when a
person wants to know, not on a schedule. It can't know of a session whose tool took the store
without recording what it showed (`record_knowledge_lookup`), or of a fork whose parent was
deleted.

From a terminal, `cayu knowledge delete ENTRY_ID --hard` shows all this, with what it can't look
up, asks for the entry's id, and erases it, on a running agent or a local store
(see the [control plane](control-plane.md)).

**Old bytes in the database's files.** `result.old_copies_may_remain` is true for SQLite and
PostgreSQL. On SQLite the erasure overwrites what it deletes and merges the full-text index, but
copies that earlier edits freed stay in the file until it is rewritten (`cayu knowledge delete
ENTRY_ID --hard --sqlite PATH --vacuum`, also after the erasure; see
[reclaiming disk space](storage-retention.md#reclaiming-disk-space) for what it needs), and the
write-ahead log holds old pages until it is checkpointed and written over. On PostgreSQL the
bytes stay in the table's files, also after a plain `VACUUM`, and in the write-ahead log, its
archives and replicas. `VACUUM FULL` rewrites the files; it locks each table while it runs, so it
is the database administrator's step.

**The merge on SQLite** rewrites the whole index in one transaction. Other writers to the same
file wait for it, and fail with `database is locked` once they have waited 5 seconds; readers
don't wait. A large index takes seconds, so on a busy Agent erase when little is written. To
erase several entries, pass `merge_index=False` for all but the last, whose merge covers them
all; until then the index still holds their text.

## Revision-bound cross-entry relations

Four kinds of lineage remain deliberately separate:

- consecutive revisions of one logical `KnowledgeEntry` already have implicit
  same-entry lineage through their revision numbers;
- `KnowledgeEvidence` explains which source material supports one exact
  revision;
- `KnowledgeRelation` records a reviewed semantic statement between exact
  revisions of two different logical entries; and
- recall receipts and `ContextExposure` record retrieval, selection, and actual
  provider-facing use. A relation does not mean that the model saw either entry.

`KnowledgeRevisionRef` is the exact `(entry_id, revision)` endpoint. The closed
`KnowledgeRelationKind` vocabulary is intentionally small: a replacement
`supersedes` its predecessor, a derived record `derived_from` its source, and
`contradicts` is symmetric. Contradictions are stored in one canonical endpoint
order, so concurrent opposite-order publications converge on one semantic
identity. Relations cannot connect two revisions of the same logical entry;
ordinary revision order already represents that case.

```python
from cayu.storage import KnowledgeRelation, KnowledgeRelationKind, KnowledgeRelationQuery, KnowledgeRevisionRef

relation = KnowledgeRelation(
    id="reviewed-replacement-2026-08",
    subject=KnowledgeRevisionRef(entry_id="refund-policy-new", revision=2),
    object=KnowledgeRevisionRef(entry_id="refund-policy-old", revision=4),
    kind=KnowledgeRelationKind.SUPERSEDES,
    created_by="policy-reviewer",
    policy_id="knowledge-maintenance-v1",
)
receipt = await store.publish_relations(
    [relation],
    operation_id="reviewed-replacement-operation",
)
page = await store.read_relations(
    KnowledgeRelationQuery(reference=relation.subject, limit=100)
)
```

`publish_relations(...)` copies and canonicalizes at most 100 records, requires
both exact endpoints and both current logical entries to be authorized, and
commits the relations, one metadata-only `relation_published` change per
relation, and one immutable operation receipt atomically. Exact operation replay
returns the original receipt without writing again. Reusing an operation ID,
relation ID, or semantic tuple for different material fails closed. Relation
changes carry only the subject revision, relation ID, operation ID, sequence,
and commit time; their four immutable endpoint authorities must all authorize
an outbox reader through the exact and publication-time current state of each
endpoint.

`read_relations(...)` is a count- and byte-bounded incoming, outgoing, or
both-direction exact-revision lookup. Stable `(created_at, id)` pagination binds
its cursor to the reference, direction, kind filter, and access scope. Endpoint
authorization is performed in the backend query before hydration. Advancing an
entry never retargets an existing relation. Hard deletion or expiry removes
relations whose exact endpoints no longer exist, while immutable publication
receipts and already-published metadata-only changes remain reconciliation
evidence and never recreate the relation on replay.

`inspect_lineage(...)` is the safer read surface for recall and operator
explanations. It projects only relation identity, semantic role, the exact and
current counterpart references, lifecycle status, current/stale state, the
unresolved-contradiction marker, and creation time. It never returns knowledge
text, relation metadata, actor identity, policy payload, or evidence locators.
Every relation, currentness, counterpart-lifecycle, and unresolved filter is
bound into the stable cursor with the access scope.

Reviewed archival is special only at this reference boundary. An active exact
predecessor may be named after its logical current revision becomes `archived`,
which lets a selected replacement explain what it superseded. Ordinary entry,
chunk, evidence, and raw relation reads remain subject to their existing exact
plus current authorization and therefore do not release archived content. A
deleted, expired, relabeled, foreign-source, or foreign-namespace endpoint is
not widened. The in-memory, SQLite, and PostgreSQL implementations evaluate the
projection in one bounded store snapshot.

```python
from cayu.storage import KnowledgeLineageQuery, KnowledgeRevisionRef

lineage = await store.inspect_lineage(
    KnowledgeLineageQuery(
        reference=KnowledgeRevisionRef(entry_id="refund-policy-new", revision=2),
        limit=20,
    )
)
for link in lineage.links if lineage is not None else ():
    print(link.role, link.counterpart, link.currentness)
```

A relation is not truth, similarity, approval, current-state activation,
ranking weight, or context-placement authority. This slice performs no graph
traversal. Lineage-aware recall reports reviewed relations but cannot create,
approve, activate, archive, rerank, or place knowledge. `ContextExposure`
continues to attribute actual provider-facing use from the unchanged exact
recall locator; a lineage reference is not exposure evidence.

Breaking storage revision 60 installs this final prerelease relation contract.
Fresh databases and completely empty earlier knowledge schemas initialize
directly. Any populated pre-60 canonical, evidence, receipt, outbox, readiness,
embedding, or relation table makes migration fail before DDL. There is no
backfill, metadata fallback, dual write, or legacy relation interpretation.

## Atomic reviewed knowledge maintenance

Revision-bound relations describe lineage but do not change lifecycle by
themselves. `KnowledgeMaintenanceProposal` and `KnowledgeMaintenanceDecision`
provide the separate reviewed authority needed to activate one pending
replacement, archive exact superseded predecessors, and publish the approved
relations as one atomic operation.

A proposal is an immutable, bounded plan. It binds:

- one exact pending replacement revision;
- up to 50 exact current source revisions, each with exactly one `supersedes`,
  `derived_from`, or `contradicts` disposition;
- the relations that bind the replacement's deterministic active successor
  revision (as the subject for directed dispositions, or either endpoint for a
  symmetric contradiction);
- the complete access scope and policy identity used for review; and
- bounded rationale, evidence summary, metadata, proposer identity, timestamp,
  and a canonical fingerprint.

The proposal is supplied by application policy or a future candidate-discovery
component. The store does not search for duplicates, invoke a curator, infer
supersession from similarity, or let model output authorize the mutation. A
decision binds the exact proposal fingerprint and requires a non-model reviewer
identity, safe reason, timestamp, and immutable operation ID.

```python
proposal = KnowledgeMaintenanceProposal(
    id="refund-policy-maintenance-2026-08",
    replacement=KnowledgeRevisionRef(entry_id="refund-policy-new", revision=1),
    sources=[KnowledgeRevisionRef(entry_id="refund-policy-old", revision=3)],
    relations=[
        KnowledgeRelation(
            id="refund-policy-supersession-2026-08",
            subject=KnowledgeRevisionRef(entry_id="refund-policy-new", revision=2),
            object=KnowledgeRevisionRef(entry_id="refund-policy-old", revision=3),
            kind=KnowledgeRelationKind.SUPERSEDES,
            policy_id="knowledge-maintenance-v1",
        )
    ],
    access_scope=review_scope,
    policy_id="knowledge-maintenance-v1",
    rationale="The pending revision replaces the reviewed policy.",
    evidence_summary="The application verified the signed policy artifact.",
)
decision = KnowledgeMaintenanceDecision(
    operation_id="refund-policy-maintenance-operation-2026-08",
    proposal_id=proposal.id,
    proposal_fingerprint=proposal.fingerprint,
    kind=KnowledgeMaintenanceDecisionKind.APPROVE,
    reviewer_type=KnowledgeActorType.USER,
    reviewer="policy-owner",
    reason="The exact proposal and evidence were reviewed.",
)
receipt = await review_workflow.decide_maintenance(proposal, decision)
```

Inside one store transaction, approval reauthorizes every exact reference,
checks that the replacement is still pending and every source is still active
at the reviewed revision, appends the active replacement revision, appends
archived revisions only for `supersedes` sources, publishes every relation,
appends the metadata-only lifecycle and relation changes, and persists the
proposal, decision, and receipt. Any stale revision, authorization denial,
identity conflict, failure, or cancellation leaves all of those records
unchanged. Exact replay returns the original receipt with `replayed=True`.
Maintenance history and exact replay remain authorized by the immutable
pre-transition entries that the reviewer inspected. Archiving a source outside
the review scope's readable statuses therefore neither hides that history nor
grants the reviewer read access to the archived revision.

`derived_from` and `contradicts` sources remain active. In particular,
contradiction records an unresolved reviewed conflict without silently choosing
a winner. Rejection persists immutable review history and changes no source. When
the publisher below made the replacement, the same transaction archives it; an
entry the application created itself stays pending, for the application to settle.

The reviewer's access scope doesn't have to equal the proposal's. It must allow
reading and changing the replacement and every source, one that is only cited
included. A reviewer who may not read one of them gets the answer for an absent
entry.

`KnowledgeReviewWorkflow.keep(...)` and `reject(...)` make this decision for a
published replacement, so the inbox, the knowledge routes and `cayu knowledge` do
too. Repeating a call with the same operation id, reviewer and reason replays it.
A keep after a source changed merges nothing: it closes the proposal and raises
`KnowledgeMergeOutOfDate`, a `ValueError` that says so. None of the identities that
planned, evaluated or published the proposal may keep it.

A published proposal holds a digest of every source, and an approval compares it: an
entry created under the id of a source that was deleted for good isn't that source, though
its revisions start over. Only one restored exactly, creation time included, is.

Normal active recall cannot see the pending replacement before approval. After
approval it sees the replacement only after the predecessor lifecycle and
lineage are committed with it. This storage operation does not rank relations,
run graph traversal, or decide what retrieved memory enters model context;
recall policy and `ContextExposure` remain separate later boundaries.

Breaking storage revision 63 installs the final reviewed-maintenance record.
Fresh databases and completely empty earlier knowledge schemas initialize
directly. A populated pre-63 knowledge schema fails before any DDL or data
change and must be explicitly replaced. There is no backfill, legacy proposal
interpretation, compatibility wrapper, or dual-write path.

## Deterministic maintenance candidate routing

`KnowledgeMaintenanceRouter` is the read-only boundary between explicit
application-produced hints and the later consolidation planner. It does not scan the
whole corpus, discover its own authority, call a model, create a pending replacement,
or change knowledge. The application or a separately owned scheduler submits a bounded
`KnowledgeMaintenanceRoutingRequest` containing exact revision signals and an explicit
`KnowledgeAccessScope`, namespace, label subset, and policy identity.

Signals have a closed meaning:

- `exact_reference` nominates one exact revision directly;
- `duplicate_hint` nominates two revisions for comparison while preserving any raw
  similarity score as diagnostics only;
- `expiry` verifies an entry's exact expiration time against the supplied cutoff;
- `low_usage` verifies that creation, latest revision, and last-use time are all older
  than the supplied cutoff; and
- `contradiction` binds and verifies one exact accessible revision-bound `contradicts`
  relation identity between the two exact revisions; or, naming one revision, cites
  `evidence` (a `KnowledgeContradictionEvidence` with the `source` of the outside data and
  a `summary` of what it shows) instead of a relation. The router can't check outside
  data, so a single-entry contradiction is routed like `exact_reference`: its revision
  must be current, active and in scope.

None of these signals proves equivalence, truth, authority, or supersession. They only
justify spending a later bounded evaluation budget on the candidate set.

```python
from datetime import UTC, datetime

from cayu.knowledge.maintenance import KnowledgeMaintenanceCandidateSignal, KnowledgeMaintenanceRouter, KnowledgeMaintenanceRoutingRequest, KnowledgeMaintenanceSignalKind
from cayu.storage import KnowledgeRevisionRef

now = datetime.now(UTC)
request = KnowledgeMaintenanceRoutingRequest(
    id="refund-maintenance-routing-2026-08",
    policy_id="knowledge-maintenance-v1",
    namespace="acme-support",
    labels={"project": "billing"},
    access_scope=review_scope,
    signals=(
        KnowledgeMaintenanceCandidateSignal(
            id="refund-policy-duplicate-hint",
            kind=KnowledgeMaintenanceSignalKind.DUPLICATE_HINT,
            references=(
                KnowledgeRevisionRef(entry_id="refund-policy-a", revision=3),
                KnowledgeRevisionRef(entry_id="refund-policy-b", revision=2),
            ),
            producer_id="billing-policy-index",
            producer_version="2026-08",
            reason_code="bounded_lexical_duplicate_hint",
            observed_at=now,
            raw_score=8.25,
            score_kind="bm25-diagnostic-v1",
        ),
    ),
    created_at=now,
)
result = await KnowledgeMaintenanceRouter(store).route(request)
```

Before any store read, the router rejects requests that exceed its signal or unique
candidate-read ceilings. It loads only current revisions through storage-enforced
authorization and passes a per-read byte ceiling to `KnowledgeStore.get_entry(...)`.
Stores persist the canonical payload size with every revision, so they can refuse an
oversized authorized entry before fetching or copying its content. The router also
reserves concurrent reads against `max_candidate_load_bytes`; this bounds aggregate
materialized input independently from the smaller final-payload budget. Entries refused
by either byte boundary receive a content-free `candidate_bytes` omission. Inaccessible
entries remain indistinguishable from missing entries and never disclose their size.

Contradiction verification reserves every relation page from the request-wide
`max_relation_load_bytes` budget before launching the read. Page reservations share the
same deterministic signal order as routing, are capped by `max_concurrency`, and reclaim
only the unused portion of a validated page. This prevents individually valid page and
concurrency settings from multiplying into unbounded simultaneous materialization. When
the remaining budget cannot admit one valid relation page, every pending scan receives a
content-free `relation_coverage_incomplete` omission instead of a guessed decision.

The router rejects stale, cross-scope, and non-active candidates and applies configured
signal priority plus stable timestamp/identity tie-breaking. Pair signals are admitted
or omitted as a unit. Final admission uses incremental exact canonical-byte accounting,
adding only the current signal/reference deltas instead of rebuilding and reserializing
the entire trial payload for every signal. The planner-facing payload is bounded by exact
candidate count and canonical serialized bytes; timeout and caller cancellation cancel
in-flight reads rather than returning a guessed partial result.

`KnowledgeMaintenanceRoutingResult` exhaustively partitions every submitted signal
into routed signals or content-free omission diagnostics. `truncated=True` means a
candidate budget or bounded relation scan prevented complete routing; unavailable,
stale, or condition-not-met signals are fully evaluated rejections instead. The result
binds canonical request and configuration fingerprints and defensively copied current
entries. It also reports exact relation payload bytes consumed against the configured
request-wide ceiling. Routing performs no publication, relation write, lifecycle
transition, or proposal persistence.

Breaking storage revision 65 installs persisted canonical entry sizes and the bounded
entry-read contract. Fresh databases and completely empty earlier knowledge schemas
initialize directly. A populated pre-65 knowledge schema fails before DDL or data change
and must be explicitly replaced. There is no size backfill, legacy read fallback,
compatibility wrapper, or dual-write path.

## Knowledge flags

A kept entry can go out of date while nothing in the store changes: the product it names
is discontinued, its dates have passed, or people keep overriding the answers it led to.
`cayu.knowledge.flags` records that one exact revision may no longer hold, and why, until
a person answers it. A flag is an [inbox notice](inbox.md#notices) whose key names the
entry, the revision and a reason code (`knowledge-flag:<entry>@<revision>:<reason>`), so
it needs no storage of its own and shows wherever notices do:

```python
from cayu.knowledge.flags import current_knowledge_flags, raise_knowledge_flag
from cayu.storage import KnowledgeRevisionRef

ref = KnowledgeRevisionRef(entry_id="returns-policy", revision=3)
await raise_knowledge_flag(
    app,  # or the NoticeStore itself; through the app the attention handoff hears of it
    ref,
    "sku_discontinued",
    "Returns policy names a discontinued product",
    text="SKU 4411 is no longer in the product catalog.",
)
flags = await current_knowledge_flags(app.notice_store, [ref])  # open flags by revision
```

A flag also names the store its entry is in: the identity the store keeps in its database
(`await store.read_store_identity()`, the same `store_id` lookups name), at the end of the
key (`knowledge-flag:<entry>@<revision>:<reason>/<store_id>`). One store's flags are read
and written through `StoreFlags` (`cayu.knowledge.flags`): `await StoreFlags.of(notices,
store)` gives them, its `current(refs)` and `listed(...)` return the flags that name that
store or none, and its `raise_flag(...)` and `resolve(...)` name it. Cayu's checks, flag
passes, change rechecks, rejected-work flags, `flag_knowledge`, questions, confirmations
and the flags shown with what the model reads all go through it, so the same entry and
revision in two stores sharing one notice store are told apart, and a flag pass settles
only its own store's flags. `StoreFlags.of` raises when the store has an identity it can't
give at that moment, rather than reading every store's flags in its place. A flag raised
before flags named their store, or on a store with no identity, names none
(`KnowledgeFlag.store_id` is `None`): it matches the entry and revision in any store, and
a reader that has to know the store treats it as possibly another store's. Raising a flag
again while such an unnamed flag is open or acknowledged updates that one, so a person's
answer on it stands. `current_knowledge_flags` and `list_knowledge_flags` read every
store's flags, as the inbox does.

A person answers a flag in one of three ways:

- confirming the entry is still correct (`cayu knowledge confirm ENTRY_ID --revision N`)
  records a confirmation of that exact revision (`confirm_entry`) at the time the server,
  or the command on a local store, takes, and acknowledges the revision's flags in the
  person's name. A person hasn't re-read the sources, so no fingerprint is refreshed; the
  confirmation counts toward "still correct" as a check's does: an agent's recheck is
  spared while the plain checks find what the revision rests on unchanged, so a source
  that changed still brings it back, and checks with a `fresh_for` window skip the
  revision until it passes. An entry with no flag can be
  confirmed too. `cayu inbox acknowledge` on the notice acknowledges the flag only. Raising
  the same flag again without evidence keeps it acknowledged, so a confirmed revision isn't
  flagged again for the same reason; for a check's finding (with evidence), the same
  evidence keeps the flag acknowledged and unchanged, while different evidence opens a new
  occurrence and keeps the acknowledged one with its text;
- editing the entry publishes a new revision (`cayu knowledge edit ENTRY_ID --revision N`),
  and retiring it archives the revision (`cayu knowledge archive ENTRY_ID --reason ...`).
  The flag is then about a revision that is no longer current, and whoever raised it
  resolves it with `resolve_knowledge_flag`.

The knowledge commands read a flag beside its entry, so a flag on an edited or archived
revision reads as settled at once, while its notice waits for whoever raised it; nothing
but its producer resolves it, so each check keeps owning its reason codes. They work on a
local store (`--sqlite`, `--postgres`, or the project's store) and on a running agent or
Cloud Agent (`--server-url`, `--application NAME`). Confirm and edit go through the agent
by default, as keep and archive do, or write a local store with `--sqlite` or `--postgres`,
by the same rules and with the same output, recorded as `local:<your user name>`. Both
take the revision you read and refuse once the entry has moved past it:

```bash
cayu knowledge flags list                       # open flags, oldest first
cayu knowledge flags list --include-settled --reason-code sku_discontinued
cayu knowledge flags show returns-policy        # flagged revision's text beside the current one
cayu knowledge flags summary --json             # open count and the oldest one's age
cayu knowledge confirm returns-policy --revision 3 --reason "Checked with the catalog team"
cayu knowledge confirm returns-policy --revision 3 --sqlite app.db
cayu knowledge edit returns-policy --revision 3 --file returns-policy.md
cayu knowledge edit returns-policy --revision 4 --kind policy --metadata recheck=never
cayu knowledge edit returns-policy --revision 5 --valid-until 2027-06-30T00:00:00Z
```

Each listed flag has a `state`: `open` needs a person; `confirmed`; `edited` or `archived`
when the entry moved past the flagged revision; `removed` when the entry is gone (read from
a local store, which sees every entry; a server leaves out flags on entries it can't read);
and `resolved` once whoever raised it resolved it. `flags list` shows open flags,
`--include-confirmed` adds confirmed ones and `--include-settled` every state; it also takes
`--namespace`, repeated `--entry` and `--reason-code`, and `--limit`. `flags summary` counts
`open`, `confirmed` and `settled_unresolved` (settled by an edit, archive or removal, with
the notice not yet resolved), and gives `oldest_open_raised_at` and
`oldest_open_age_seconds`. A flag records no producer of its own, but each reason code
belongs to one registered check, so a flag read through an agent carries `check` (`id`,
`title`, `version`) when the agent registers the check that owns its reason, and `null`
otherwise, as on a local store, which has no checks to ask. A flag a check or a
contradiction raised also carries its `evidence` as `source` and `summary`, read from the
line its text ends with. `cayu knowledge show ENTRY_ID` lists the open flags on the
current revision (`open_flags`: reason and when raised; `null` where no flags are kept)
beside `last_confirmed_at`. The server routes behind these commands are in
[the control plane](control-plane.md).

Raising is idempotent, so a check can raise its flags on every run. Reason codes are
lowercase letters, digits, `_`, `.` and `-`, and each check should use its own, since the
reason is what tells two checks' flags apart. A flag never changes the entry. Its title
and text are shown to everyone who sees the inbox, and to the model, so they should say
what changed without copying private content. `list_knowledge_flags` reads the flags on
whole entries, including acknowledged ones on request.

### Where the model sees flags

Every path that shows kept knowledge to the model marks a revision that carries an open
flag: `search_knowledge`, `read_knowledge`, `list_knowledge` (when it returns entries),
`find_knowledge` (for kept entries) and automatic recall. The marked revision gets a line
"May be out of date: <title> <text>" for each flag (at most three, each bounded, the rest
counted), and the result ends with one note telling the model to check flagged knowledge
against the task before relying on it and to say when it affected the answer. Flags are
matched on the exact revision shown. An acknowledged flag, or one on another revision,
marks nothing. Tool results also list a flagged item's flags under its `flags` key.

When the application has a notice store, this needs no wiring: the runtime binds
`CayuApp(notice_store=...)` while tools run and while context is built, so the tools as
constructed by `cayu new` and the coding composition, and `AutomaticRecallContextPolicy`,
read flags from it. Turn it off for the whole app with
`CayuApp(show_knowledge_flags=False)`, for one recall policy with
`AutomaticRecallContextPolicy(..., show_knowledge_flags=False)`, or for one tool with
`flags=False`. A tool given its own store (`SearchKnowledgeTool(flags=store)`) uses that
store and lists `flags` on every item, flagged or not. With no flag raised, tool and
recall output are exactly what they are without a notice store.

Each result makes one bounded lookup for all the revisions it shows: their flags share a
key prefix per revision, and `NoticeStore.list_notices_with_prefixes` reads them in one
query on the SQLite and PostgreSQL stores. The lookup has its own deadline
(`DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS`). If the notice store fails or is too slow, the
knowledge is still shown, unmarked, and the result ends with a note that flags could not
be checked, so the model knows the marks are missing rather than absent; tool results
also carry `flags_unavailable: true`. The lookup never fails a tool call or a recall.

Automatic recall looks flags up once per recall, for the admitted focus and offer items
(and once per memory delta or re-anchor, for its items), after admission and before the
projection is frozen. The frozen projection carries each flagged item's lines and the
note, so later steps of the interaction render the same text without another lookup, and
the recall receipt is unchanged. If the marks would push the projection past
`max_projection_bytes`, the knowledge is shown unmarked with a note that its flags did not
fit and `read_knowledge` shows them.

All of these paths gather what to say about a revision in one function,
`cayu.knowledge.at_use.knowledge_use_notes`, called with the exact revisions just before
they are shown. The application's checks run there too; see
[Checking knowledge against what it rests on](#checking-knowledge-against-what-it-rests-on).

### Keeping flags in step with checks

`KnowledgeFlagMaintenance` (`cayu.knowledge.flag_maintenance`) runs checks, called
producers, and keeps their flags current. A producer returns findings, each naming one
exact revision, a reason code it owns, and the flag's title and text. The pass confirms
every finding through `KnowledgeMaintenanceRouter`, so a finding about a revision that is
no longer current, left the namespace or labels, or stopped being active is rejected and
never flagged. It raises a flag for each confirmed finding and resolves the producer's
earlier flags that it no longer finds, which covers entries that were edited, retired or
fixed since:

```python
from datetime import timedelta

from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagFinding,
    KnowledgeFlagMaintenance,
    KnowledgeFlagProducer,
    KnowledgeFlagScan,
    unused_knowledge,
)


async def discontinued_products() -> KnowledgeFlagScan:
    findings = [
        KnowledgeFlagFinding(
            ref=KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision),
            reason="sku_discontinued",
            title="Knowledge names a discontinued product",
            text=f"{entry.id} names SKU {sku}, which the product catalog no longer lists.",
        )
        for entry, sku in await entries_naming_retired_skus()
    ]
    return KnowledgeFlagScan(findings=tuple(findings))


maintenance = KnowledgeFlagMaintenance(
    knowledge_store,
    app.notice_store,
    writer=app,
    namespace="support",
    access_scope=scope,
    producers=[
        KnowledgeFlagProducer(
            id="catalog-check",
            version="1",
            reasons=frozenset({"sku_discontinued"}),
            scan=discontinued_products,
        ),
        unused_knowledge(
            knowledge_store,
            app.session_store,
            namespace="support",
            access_scope=scope,
            unused_for=timedelta(days=90),
        ),
    ],
)
result = await maintenance.run()  # raised, resolved, rejected, unchecked, incomplete
```

The pass holds no state, so run it from a scheduled task or worker as often as the
checks need. A producer that couldn't check everything it owns returns
`KnowledgeFlagScan(..., complete=False)`, and its earlier flags on current, active
revisions stay as they are, even on entries it covered; so do the flags of findings a
routing budget left unchecked. Its flags that don't depend on what the scan reached still
settle as after a complete scan: on an entry that no longer exists, and on a revision that
is no longer current or active in the pass's own namespace, labels and access scope. So a
namespace too large for one pass doesn't keep flags on deleted or edited entries open. The pass resolves a flag only for a
reason one of its producers owns, so reason codes must be unique to one producer of one
pass. A scan says which entries it covered (`KnowledgeFlagScan(covered=...)`): the pass
resolves a flag on a covered entry outright (covered entries must be ones the scan read in
the pass's scope); on any other entry, a flag on an edited, retired or soft-deleted
revision only when the entry is in the pass's own namespace, labels and access scope, and
a flag on an entry that no longer exists at all (hard deleted, erased or pruned) always.
The memory, SQLite and PostgreSQL stores answer that question for maintenance only,
saying nothing else about the entry and nothing inside a member's run; another store
can't say and keeps such a flag. An id erased and then reused by a new entry exists
again, so flags on the erased entry stay until a person settles them. A scan without
`covered` is taken to cover the pass's namespace, labels and scope. So flags raised
elsewhere (another pass, or checks at use) on entries that still exist are never resolved
by this one. Each pass first asks which flagged entries still exist, for up to
`MAX_KNOWLEDGE_FLAG_EXISTENCE_CHECKS` of them (2,000), and settles the ones that are gone;
then it reads up to `MAX_KNOWLEDGE_FLAG_SETTLE_READS` of the rest (500, eight at a time,
small reads first). Both start at a random point in the list, so entries a pass can't
settle (outside its scope) don't take the same budget every time. Past either bound the
result says `settling_truncated`, and the rest wait for a later pass. A finding is confirmed as `exact_reference` by default; `kind="expiry"` also
checks the entry's `expires_at`, and `kind="low_usage"` its creation, revision and
last-use times, against `threshold_at`. When outside data contradicts one revision,
`kind="contradiction"` with `evidence=KnowledgeContradictionEvidence(source=...,
summary=...)` (from `cayu.knowledge.maintenance`) is confirmed like `exact_reference`,
and the flag's text ends with "Contradicted by <source>: <summary>".

A producer may own reasons for settling only (`KnowledgeFlagProducer(settle_only=...)`):
the pass never resolves their flags because a scan covered the entry without finding
them, only on a revision that is gone, no longer current or no longer active. Several
producers in one pass may share such a reason.

To run the pass on a schedule, wrap
`run_knowledge_flag_maintenance_worker(maintenance, stop, interval_seconds=...)` in a
`cayu worker` entrypoint, as with `run_storage_retention_worker`. It runs the pass, logs
and retries a failed one on the next interval, hands each result to `on_result`, and
returns at once when the pass has no producers. Nothing starts it implicitly.

`unused_knowledge` is the producer Cayu ships. It flags active entries that no search has
returned for `unused_for`, reading the `knowledge.lookup` events the session store keeps,
and skips entries created or revised within the window. Lookups older than the session
store's retention aren't counted, so keep `unused_for` within it. It reads every active
entry a list page at a time, as the check producer does with no cap. With `max_entries`,
past that many active entries its check is incomplete.

## What knowledge rests on

[The knowledge upkeep guide](../src/cayu/guides/knowledge-upkeep.md) (`cayu guide knowledge-upkeep`)
walks an application author through flags, this section and the two after it, step by step.

To recheck an entry, something has to know what it was checked against and until when it
is expected to hold. A revision can say both, in fields of `KnowledgeEntry`
(`cayu.knowledge.records`):

- `basis` lists what the revision rests on. Each `KnowledgeBasisItem` has a `kind` the
  application chooses (`repository`, `file`, `symbol`, `reference_row`, `api_record`,
  `document`, ...), a `reference` naming the source within that kind, an optional
  `fingerprint` for the version observed (a commit, content hash, ETag or updated-at
  value) and `observed_at`. Many sources have no version; an item without a fingerprint
  tells a check to look at the source again instead of comparing. A basis holds at most
  64 items, one per `kind` and `reference`, within 16 KiB.
- `valid_until` is when the writer expects the entry to stop holding, such as the end
  date of a rule. Past it the entry is still recalled and shown: it is data for a check,
  not a filter. `expires_at` is retention: past it search hides the entry and
  `cayu knowledge prune` removes it.
- `last_confirmed_at` is when the writer last checked the entry against its basis.

`impact_targets` keeps its own meaning, a retrieval filter. A code fact and a rule that
relies on reference rows look like this:

```python
from datetime import UTC, datetime

from cayu.knowledge.records import KnowledgeBasisItem
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

now = datetime.now(UTC)
commit = "3f2a9c1d"
await KnowledgeIndexer(store).index_text(
    KnowledgeIndexRequest(
        text="Invoices are finalized once, by finalize_invoice.",
        basis=[
            KnowledgeBasisItem(
                kind="repository",
                reference="github.com/example/app.git",
                fingerprint=commit,
                observed_at=now,
            ),
            KnowledgeBasisItem(
                kind="file",
                reference="src/billing/invoice.py",
                fingerprint=commit,
                observed_at=now,
            ),
            KnowledgeBasisItem(
                kind="symbol",
                reference="src/billing/invoice.py::finalize_invoice",
                fingerprint=commit,
                observed_at=now,
            ),
        ],
        last_confirmed_at=now,
    )
)
await KnowledgeIndexer(store).index_text(
    KnowledgeIndexRequest(
        text="Orders over 500 ship free on the standard plan.",
        basis=[
            KnowledgeBasisItem(kind="reference_row", reference="plans/standard", observed_at=now),
            KnowledgeBasisItem(
                kind="reference_row",
                reference="shipping_rates/free_threshold",
                fingerprint="updated_at=2026-02-27T08:00:00Z",
                observed_at=now,
            ),
        ],
        valid_until=datetime(2026, 12, 31, tzinfo=UTC),
    )
)
```

`create_entry`, `append_entry_revision` and `publish_entry_revision` take the same fields
on the entry. An entry written without them is used exactly as before; existing entries
are not backfilled. `KnowledgeIndexer` treats a re-index that reads the same sources
(same `kind`, `reference` and `fingerprint`, same `valid_until`) as unchanged even when
`observed_at` moved on, and records it as a confirmation; another source or fingerprint
writes a new revision.

The stores keep these fields beside each revision, and the entry inside an activation
request (and so in its receipt) never carries them: receipts and the tables a binary
from before these fields reads keep the shape it validates, so such a binary can still
read the database. The revision's publication digest binds its validity, so two
otherwise equal writes with a different basis or `valid_until` are different requests.
A binary from before these fields that rewrites an entry drops its basis.

### Confirming an entry

Revisions are immutable, so confirming that an entry still holds doesn't write a
revision, which would also move its flags, chunks and evidence on. The store keeps the
latest confirmation of each revision beside it, the way evidence sits beside a revision,
and replaces it on the next:

```python
from cayu.knowledge.records import current_knowledge_validity

confirmation = await store.confirm_entry(
    entry.id,
    expected_revision=entry.revision,  # compare-and-swap on the current revision
    basis=[  # optional: refreshed fingerprints and observed times
        KnowledgeBasisItem(
            kind="file",
            reference="src/billing/invoice.py",
            fingerprint="9b8e7a6f",
            observed_at=now,
        )
    ],
)
validity = current_knowledge_validity(entry, await store.read_confirmation(entry.id))
validity.basis, validity.valid_until, validity.last_confirmed_at, validity.recheckable
```

`confirm_entry` refuses a revision that is no longer current (`KnowledgeRevisionConflict`),
an entry that isn't active or pending, and a basis item the revision doesn't already rest
on: adding to what an entry rests on changes its claim, so that is a new revision.
Items it leaves out keep their last confirmed values, and `confirmed_at` defaults to the
store's clock. A confirmation never moves back: a late or racing one keeps the later
`confirmed_at` already recorded, and an item observed before the one recorded for it is
ignored (an item observed at the same time replaces it).

A confirmation also records who or what made it, as `confirmed_by`, a `KnowledgeConfirmer`
named the way an entry's `created_by_type` and `created_by` are:

- a person who confirms with `cayu knowledge confirm` (through the server or on a local
  store) is `type="user"` with the identity recorded for them, the same one their
  confirmed flags name: the server's authenticated caller, or `local:<user name>`;
- the registered checks are `identity="knowledge-checks"`
  (`KNOWLEDGE_CHECKS_CONFIRMER`), with `checks` naming the checks that ran and found the
  revision still correct, at use, on a scheduled pass or on a change. The type is
  `"system"`, or `"model"` when an agent's recheck was one of them;
- any other caller passes its own, for example
  `KnowledgeConfirmer(type=KnowledgeActorType.APP, identity="price-sync")`, or nothing, and
  the confirmation then names no one. A re-index through `KnowledgeIndexer` and
  `remember_knowledge` with `corroborate_kept` pass nothing.

The latest confirmation replaces who as well as when, and a late one that keeps the later
time keeps who made that one. Confirmations recorded before the storage revision that
added it name no one. `current_knowledge_validity` gives it as `last_confirmed_by`, set
only when `last_confirmed_at` comes from the confirmation. `cayu knowledge show ENTRY_ID`
(on a local store and through the server) and `GET /api/knowledge/kept/{entry_id}`, with
the pending and archived details, show it to whoever can read the entry, as a flag's
`confirmed_by` is shown. The model never sees it: the knowledge tools show when an entry
was last confirmed, not by whom.

No observation or confirmation time may be in the future, since it would outrank every
real recheck until it passed: `confirm_entry` on every store, the stores' revision writes,
`KnowledgeIndexRequest` and `POST /api/knowledge` refuse an `observed_at`, `confirmed_at`
or `last_confirmed_at` later than now plus `KNOWLEDGE_CLOCK_SKEW_TOLERANCE` (five minutes,
for clocks that differ a little between hosts). `valid_until` is the one time that may be
ahead. Stored times are not rechecked on read, so a host whose clock is behind still reads
them. A new revision starts without a confirmation; `read_confirmation(...,
revision=N)` still reads an older revision's. The confirmation goes with its revision when
the entry is erased or pruned. `current_knowledge_validity` combines a revision's fields
with its confirmation. The memory, SQLite and PostgreSQL stores implement both methods;
another store's `read_confirmation` returns `None` and its `confirm_entry` raises
`NotImplementedError`.

### Writing them from tools, the CLI and the server

`remember_knowledge` takes optional `basis` (items of `kind`, `reference` and
`fingerprint`) and `valid_until`. The model doesn't say when it looked: the tool dates each
item itself, when the note is written or the confirmation recorded.
`cayu knowledge add` takes `--basis KIND REFERENCE [FINGERPRINT]` (repeatable) and
`--valid-until`, and `POST /api/knowledge` takes `basis` and `valid_until`; an item added
without `observed_at` was observed when it is added. Each of these dates is an ISO 8601 time
with a timezone, such as `2027-06-30T00:00:00Z`; the server answers 422 to a finite number,
text that is only a number, a time without a timezone, or one that falls outside the years 1
to 9999 in UTC. A `LearningCandidate` takes `basis` and `valid_until` too, and the curator
writes them on the entry it proposes (see
[Explicit reviewed knowledge curation](#explicit-reviewed-knowledge-curation)).

Two prompt parts in `cayu.knowledge.upkeep` ask an agent with this tool to use it well:
`KNOWLEDGE_REMEMBER_PROMPT` to save what a later session will need without being asked, and
`KNOWLEDGE_UPKEEP_PROMPT`, directly after it, to give each note its `basis` and `valid_until`.
A project `cayu new` makes with the `knowledge` capability holds both texts, or only the
second when it has organizations; an existing project gets neither by upgrading. They are
requests to the model. In particular, the first one's "never save a secret" is not a guard:
nothing checks the note for one. Each note waits as a proposal until a person keeps it, unless
the application's `RememberKnowledgePolicy` decides otherwise, so the first part means more to
review. [The knowledge upkeep
guide](../src/cayu/guides/knowledge-upkeep.md#have-the-agent-remember-without-being-asked) has
its limits, and how to add it or leave it out.

When `remember_knowledge` is given text the store already knows, with a basis:

- the same sources (and the same or no `valid_until`) record a confirmation of the known
  entry with the fingerprints given, if the store keeps confirmations and the run may
  change that entry, and on a kept entry only when the policy sets `corroborate_kept`, the
  setting that also lets `same_as` corroborate kept knowledge. The answer says whether it
  was recorded as a confirmation;
- other sources, or another `valid_until`, on a pending entry write its next revision,
  through the same activation rule as a new note; the revision rests on what the call
  gives (a field it leaves out is not carried over from the earlier revision), so a
  retried call builds the same revision;
- other sources on a kept entry are not written, since the tool doesn't revise kept
  knowledge; the answer says plainly that the basis was not recorded
  (`basis_recorded: false`).

A revision that replaces an entry's text keeps the sources it rests on and its
`valid_until`, but not the old fingerprints or `last_confirmed_at`, and starts without a
confirmation: nobody has checked the new text against those versions yet.
`validity_for_new_text(entry)` (`cayu.knowledge.records`) gives those fields.
`cayu knowledge edit` (`POST /api/knowledge/{entry_id}/revise`) and the correction in a
generated app's Knowledge area both use it; an edit that only changes the title, kind or
metadata keeps them as they were written with the revision, without what a later
confirmation refreshed.

A person can also change them on an entry they have. `cayu knowledge edit ENTRY_ID
--revision N` takes `--valid-until TIME`, `--remove-valid-until` and `--basis KIND REFERENCE
[FINGERPRINT]` (repeatable), with new text or without, and the route takes `valid_until`,
`remove_valid_until: true` and `basis` (each left out or `null` keeps what the entry has).
Either is an edit like any other: a new revision of the same entry, with the old one in its
history, no confirmation of its own yet, and the editor recorded.

- A basis replaces every source the entry had and starts without `last_confirmed_at`. One
  equal to what `cayu knowledge show` displays is no change. An edit can't leave an entry
  that had sources with none.
- A change of the date alone keeps the fingerprints and `last_confirmed_at` first written with the
  revision, as a change of the title does. What a later confirmation refreshed stays with the
  old revision, so `cayu knowledge show` displays the first written ones until the next check
  refreshes them.
- A `valid_until` that has already passed is accepted, as on a new entry. An application
  that registered `valid_until_check` flags the entry again the next time it is read.
- What each check recorded for itself about the old revision isn't carried over, so after any
  edit, one of the date included, each registered check that applies looks at the new revision
  once more. For an agent's recheck that is a model run. Only a `last_confirmed_at` your own
  code wrote with the entry, if it is recent enough for a check, spares that check on the new
  revision, as it did on the first.
- That a person confirmed the old revision is carried over by a person's edit that keeps the
  text (of the title, kind, metadata, date or basis), so the model still can't change or
  archive the new revision directly (`ReviseKnowledgeTool` or `RetireKnowledgeTool` with an
  `activation_policy`). Only that is: an acknowledged `person_confirmed` mark in the
  application's notice store, naming a person who confirmed it (the latest one the records
  still name), not the editor, with the revision it came from as its reason. The
  confirmation itself stays with the old revision, so `cayu knowledge show` displays no new
  `last_confirmed_at` or `last_confirmed_by`, and the mark spares no check: only a
  `last_confirmed_at` your own code wrote with the entry can, as above. The mark is written
  just after the revision. If that fails, the process stops in between, or another edit
  lands first, a revision is left without it, and neither sending the edit again nor a
  later edit adds it. New text, a correction (also one a person kept) and an edit without a
  notice store carry nothing. In each case, have a person confirm the new revision to
  protect it.
  The correction in a generated app's Knowledge area always counts as new text.

No agent tool changes the date of a kept entry: a correction the model gives has no date.

`cayu knowledge show`, the knowledge detail routes and `read_knowledge` show the basis
(with the latest confirmation's fingerprints), `valid_until` and the last confirmation.

### Requiring a basis

By default an entry may say nothing it rests on. An application that wants all of its
knowledge recheckable sets one rule on its knowledge store, and every write path answers
to it: `remember_knowledge`, `KnowledgeIndexer`, `cayu knowledge add` and
`POST /api/knowledge`, `cayu knowledge edit`, the correction in a generated app's
Knowledge area, the curator, maintenance proposals and any direct store write. They all
write through the store.

```python
from cayu.knowledge.records import KnowledgeBasisRequirement
from cayu.storage import configured_database_url, open_application_stores

stores = open_application_stores(
    configured_database_url(),
    sqlite_path=path,
    knowledge_scope=scope,
    knowledge_basis_requirement=KnowledgeBasisRequirement(exempt_kinds=("preference",)),
)
```

Stores built directly take the same rule as `basis_requirement=` (`InMemoryKnowledgeStore`,
`SQLiteKnowledgeStore`, `PostgresKnowledgeStore` and their embedding variants), and
`stores.knowledge_store_for(scope)` passes it on. `store.basis_requirement` reads it back.
A store of your own applies it with `require_knowledge_basis(requirement, entry,
previous=...)` where it writes a revision.

Under the rule a store refuses a revision with no `basis` when:

- it starts an entry. That includes a proposal waiting for review: it is refused when it
  is proposed, not when someone keeps it, so a reviewer never holds one that can't be
  kept, and a maintenance replacement, which rests on what its sources rest on (see
  "What a maintenance replacement rests on"), so a merge of entries that say what they
  rest on is written;
- it replaces a revision that had a basis: an edit can't drop it. An edit that keeps it
  (`cayu knowledge edit` without `--basis` and the Knowledge area's correction keep the
  references) or gives another is written.

Entries kept before the rule, with no basis, are left as they are: they are read,
recalled, edited, kept, archived and corroborated with `same_as` as before, and nothing
is backfilled. Corroboration never needs a basis of its own, since it writes no new note.
Kinds in `exempt_kinds` never need one: a preference or an instruction from a person
rests on nothing a check could read again.

A refused write raises `KnowledgeBasisRequired` (a `ValueError`), whose one-line message
names the entry and says what a basis is (`KNOWLEDGE_BASIS_REQUIRED_NOTE`). The server
answers 422 with it, so `cayu knowledge add` without `--basis` prints it, and
`remember_knowledge` answers the model with it (outcome `basis_required`).

`RememberKnowledgePolicy(require_basis=True)` is the narrower switch: it requires a basis
of the model's new notes only and leaves the other paths alone. A call with neither
`basis` nor `same_as` is denied as invalid arguments, before the tool policy, so it never
pauses for an approval that couldn't make it valid. The store's rule covers the same notes,
but is applied when the note is written, after any approval.

### Marking entries that rest on nothing

Entries without a basis are used normally. With `mark_unrecheckable=True` on
`SearchKnowledgeTool`, `ReadKnowledgeTool`, `ListKnowledgeTool`, `FindKnowledgeTool` (kept
entries only, as with flags) or `AutomaticRecallContextPolicy`, the model also sees each
such entry marked "Not recheckable: it doesn't say what it rests on, so nothing notices if
it stops being true." beside it (`KNOWLEDGE_UNRECHECKABLE_NOTE`, `cayu.knowledge.at_use`),
and the tools' structured results say `recheckable` for each entry. It is off by default;
recall reads the recalled revisions once more to tell, under the flag lookup's deadline.

A check at use can mark an entry too. An entry shows one such mark: "Withheld" first,
then "Not checked", then "Not recheckable". "Not checked" wins over "Not recheckable"
because a check that judges entries without a basis (`without_basis=True`) may be the one
that didn't finish, and then "Not recheckable" would be wrong. The mark is about what the
entry records, so an application whose checks judge entries without a basis may prefer
to leave it off. Flags ("May be out of date") are shown beside any mark, among them the
one `valid_until_check()` raises once an entry's date has passed.

## Checking knowledge against what it rests on

A basis says what an entry rests on; a check is what looks at those sources again. Cayu
runs the checks; each application writes its own, since only it knows how to read its
sources (`cayu.knowledge.checks`). With no check registered, knowledge is used exactly as
before: the same tool and recall output, and no extra reads.

### Registering a check

A check is an async function given a `KnowledgeCheckSubject`: one exact
revision (`entry`), its `validity` as last confirmed (`current_knowledge_validity`, so the
basis carries the latest confirmed fingerprints), the `trigger` (`"at_use"`,
`"scheduled"` or `"on_change"`) and `checked_at`, the runner's time. It returns a `KnowledgeCheckVerdict`:

- `KnowledgeCheckVerdict.still_correct(refreshed=[...])`: the entry holds. `refreshed`
  optionally gives newer fingerprints (`KnowledgeBasisRefresh(kind, reference,
  fingerprint)`) for basis items the check looked at;
- `KnowledgeCheckVerdict.wrong(reason, evidence, title=None)`: it no longer holds, for a
  reason code the check owns, with `KnowledgeContradictionEvidence(source=..., summary=...)`
  naming the source and saying what it shows, without copying private content;
- `KnowledgeCheckVerdict.cannot_tell()`.

A wrong verdict may also carry the fix, when the check knows it:
`wrong(..., correction=KnowledgeCorrection(text=..., title=None, basis=None))`. What
happens to it is under "When the fix is known" below.

Checks are async: `run` is a coroutine function, a `functools.partial` of one, or an
object with an async `__call__`; anything else is refused when the check is built. A
check that has to block wraps the blocking part itself, for example in
`asyncio.to_thread`. A thread blocked there can't be cancelled: it runs on after the
check's timeout, outside the registry's bound, so keep such work bounded by its own
timeout too.

A note the model wrote rests on what the model said it rests on, so a check should treat
each `reference` as untrusted input, as it would any value from the model, before
looking it up.

A `KnowledgeCheck` wraps the function with a stable `id`, an optional `title` that
`cayu knowledge flags show` names it by, the reason codes it owns, and what it applies to: `basis_kinds`, `entry_kinds`, `namespaces` (each `None` for any) and an
`applies(subject)` predicate. It runs only on active entries it applies to; an entry
without a basis is skipped unless the check sets `without_basis=True`. Checks are
registered in a `KnowledgeChecks`, which refuses a second check with the same id or a
reason code another check owns, the rule the flag pass already enforces; so the reason on
a flag tells which check raised it (`checks.check_for_reason(reason)`). The flag's key
doesn't name the check: `knowledge-flag:<entry>@<revision>:<reason>` is kept as it is.

Pass the registry to the app, or register on it later:

```python
app = CayuApp(..., notice_store=notices, knowledge_checks=KnowledgeChecks([catalog_check]))
app.knowledge_checks.register(valid_until_check())
```

Without `CayuApp`, bind the registry where knowledge is shown with
`knowledge_checks_scope(checks, notices=notices, writer=notices)`, or pass
`checks=KnowledgeCheckBinding(...)` to `knowledge_use_notes`.

### What a verdict does

- Still correct counts toward a confirmation (`confirm_entry`), recorded at the runner's
  time with the refreshed fingerprints of items the revision already rests on (others are
  ignored). Only the runner supplies times; the model has no say. A revision is confirmed
  only when every check that applies to it ran just now and found it still correct: a
  verdict remembered from earlier in the session never counts, and neither does a check
  with an open flag on it.
- Wrong raises a flag on that exact revision through `raise_knowledge_flag` (through the
  app, when there is one, so the human-attention handoff hears of it). Its title is the
  verdict's (or "No longer matches what it rests on") and its text "Contradicted by
  <source>: <summary>". The model then sees "May be out of date", as with any flag. A
  person's "still correct" covers the finding they were shown: raising the same evidence
  again keeps the flag acknowledged and unchanged, and it isn't shown, while different
  evidence opens a new occurrence and keeps the acknowledged one with its text. Without a notice store the flag isn't kept,
  but the result still shows it. Once a check has found a revision wrong, every later
  use marks it until the flag is acknowledged or resolved, unless flags are turned off:
  with no flag store bound for display (only `knowledge_checks_scope`), the checks' own
  notice store is read for it, and shows every open flag there on the revisions shown,
  whoever raised it, as any flag store does; a tool reading another flag store also shows
  the open flags the checks raised in theirs.
- Can't tell, which is also what a check that raises, times out, returns something else,
  names a reason it doesn't own, finds no free slot, or whose `applies` predicate raises
  counts as (each logged), marks the entry "Not checked: whether this still holds could
  not be checked just now." and the result ends with a note saying so.
  `KnowledgeChecks(unchecked="silent")` says nothing. `unchecked="withhold"` lists the
  entry with a "Withheld: ..." line and nothing of its content: search and list keep its
  id, revision, namespace, kind, visibility and status, so the model can refer to it, and
  leave out its title, preview, labels, aspects, impact targets and source fields, and
  its score, rank and match reason, which are computed from its text against what the
  model asked; `read_knowledge` leaves out its chunks and what it rests on;
  `find_knowledge` its title and score; recall its text. Tool results carry
  `check: "not_checked"` or `"withheld"` on such items. Where a withheld item falls in
  the order of results, and whether it matched the filters asked for, still show: an
  accepted residual.

`KnowledgeChecks(ask_on_cannot_tell=True)`, off by default, also asks a person when an
agent's recheck that the model answered says it can't tell. It raises one flag of reason
`recheck_cannot_tell` (`RECHECK_CANNOT_TELL_REASON`; the registry owns it, so no check
may) on that revision, titled "A recheck couldn't tell whether this still holds.", with
the agent's reason and evidence as its text, through the app (or the pass's writer) as
any flag is. Its audience is recorded as for a wrong answer (see "Who sees the
evidence"); when that can't be worked out within the recheck's timeout, or the run
handed work to other sessions, the flag is still raised, with the audience of what
can't be told, so only a reader of all knowledge is shown its text. A run at use under a
member binding raises it for the store, in every reader's inbox, with its text limited
by that run's audience. A person settles it as any flag: confirm, edit or archive.
On the use that raises it the model is shown exactly what `unchecked` says, whichever
value; on later uses the open flag is shown as any open flag is ("May be out of date",
under the audience rules), and an acknowledged one shows nothing. A timeout, a failure,
a refused run, no free slot, a held recheck or a check that never ran asks nobody, so an
outage doesn't fill the inbox. The flag record decides, not process memory, so many
sessions, processes and restarts make one item: a revision with an open flag isn't
asked again, nor one a person answered (acknowledged, which `cayu knowledge confirm`
does), whatever became of that flag since; one resolved with no answer is asked again
by the next can't tell. A recheck that runs on every use still pays for each run, but a
repeated can't tell reads the flag and writes nothing. It needs a notice store, and
covers checks at use (waited for or left running) and the scheduled pass; a change the
application reports (`recheck_knowledge_on_change`) asks nobody.

`KnowledgeChecks(ask_wait=timedelta(...))`, unset by default, lets the model wait for
that person. It needs `ask_on_cannot_tell=True`, is refused with
`while_rechecking="proceed"` (on the registry or a check), and is at most
`sleep_until`'s default longest sleep (`DEFAULT_MAX_SLEEP`), since the wait is such a sleep.
A question's window runs from when the notice store stamped its flag raised until
`ask_wait` later. Within it, while the flag is open, the revision is withheld whatever
`unchecked` says, as `unchecked="withhold"` lists one, with its open flag beside it
where flags are shown and a fixed line in place of its text: "Withheld while a person is
asked whether this still holds. If the await_knowledge_review tool is available, pass it
this review to wait for their answer (several may go in one call), then read the entry
again: " and a review, nothing of the flag's text. That holds on every use whose bound
checks have the notice store holding the flag (the use whose recheck raised it while
the use waited, one racing it, later ones), in the knowledge tools and automatic recall,
checking or showing flags or not. Before offering a wait, the use checks that the entry
is still active at that revision. Without an entry reader it checks the open flags again
in the notice store. An unresolved notice alone can still offer a wait on an old revision.
A question known to be open counts until a later read says it isn't: when a read fails,
the text stays withheld. Without an entry read there is no wait to offer. A revision no
check judged
in a use (held, timed out, no free slot, can't tell) has its flags read again once the
checks finish. That bounded read also catches a question another use asked meanwhile.
A revision this use judged still correct is shown on that judgement, unless one of its
reads found an open question on it. Without
bound checks or their notice store, nothing is withheld, and a use that cannot read
that store shows the revision as the rest of the use decides. A person's answer ends it
at once; after the window the revision shows as `unchecked` says. So one question holds
a revision back for one window at most. A later can't tell asks again, as a new
question with a window of its own, only after the flag was resolved without an answer:
by the application (`resolve_notice`), or by the maintenance pass for a revision that
stopped being active and became active again.

The model chooses whether to wait: register `KnowledgeReviewWaitTool(app.knowledge_checks)`
(`await_knowledge_review`, opt-in; registration refuses another registry). A call names
up to as many reviews as one knowledge tool result lists, and parks the session as
`sleep_until` does until the latest end among their windows, at most `ask_wait` from the
call; then the model reads the entries again and sees what became of them. Each review is
sealed with a key derived from the app's public authority alias keyring (with none, from
`CAYU_HUMAN_REVIEW_KEY`; with neither, the registry's own key, so another process or a
restart refuses it), and the tool refuses a review it can't verify, so no call waits past a
window it was given; rotating the keyring's active key or changing the review key refuses
earlier reviews, and the model reads the entry again for a
new one. A model that doesn't wait goes on without the entry: what it is shown never
depends on calling the tool. The session wakes before the window's end once no question
its reviews name is open: a person acknowledged it (from the inbox or by confirming the
entry), the application resolved it, or a question raised after the review's window
replaced it. Workers find that on their reclaim cadence (`reclaim_every_s`, 60 seconds
by default), and an app that acknowledges or resolves the flag itself starts the wake
at once in its own process (one background sweep at a time; other notices start none).
Either way it is the wake the deadline would deliver, with the same result, and reads
one notice per question asked, again just before it wakes.
An answer can also come after the wait was offered and before the session sleeps. Once the
session's pause is stored the question is read once more, and if it isn't open any more the
wake starts at once. If that read fails, the worker's next pass starts it.
Editing the entry, retiring it, or keeping a correction of it resolves the old revision's
question as soon as the change is stored (one notice read, a write only when there is a
question; acknowledged ones too, as the flag maintenance pass does). The server's edit,
retire and keep routes resolve it through the app, and so do a check's or the model's
correction and the model's archive where the app's checks are bound. The app starts an
early wake for a session already asleep. The revision is checked when the wait is offered.
If the change lands after the offer, the read once the session's pause is stored finds the
settled question. A local `cayu knowledge edit`
for a session already asleep relies on the worker's reconciliation. The flag
maintenance pass still settles questions
left by a scheduled correction, a maintenance decision, deletion, pruning or a failed
resolve. A failed resolve never fails the change.

A recheck may finish after the entry changed. Before asking, both a check at use and
the flag maintenance pass read the current revision. They check again after writing
the question. If the edit or retirement missed the write, the publisher resolves the
question through the same writer. The entry and the notice can live in separate stores,
so a reader of raw notices can see the write before that second check. If the publisher
stops between them, the maintenance pass can still settle the old question.
If the publisher is cancelled during the write or the follow-up check, it gives the
remaining check and settlement one flag lookup window
(`DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS`). A failure or timeout there leaves any
unresolved question for maintenance and the cancellation still reaches the caller.

The window is judged by the app's clock, the one wakes are due by: the registry
takes it when the app does, and an app refuses a registry with another clock. The tool
has `sleep_until`'s requirements
([task scheduling](task-scheduling.md#let-an-agent-sleep-and-continue-later)), and evals
replay treats an agent with it as it treats one with `sleep_until`.

The flag asks a person, and only a person or a new revision answers it. Any
acknowledgement, from the inbox or by confirming the entry (`cayu knowledge confirm`,
which acknowledges the revision's open flags), stands for that revision. Check
producers own the reason for settling only (see "Keeping flags in step with checks"),
whatever the setting, so a pass resolves the flag only once the revision is edited,
retired or deleted. Nothing else settles it: not a pass covering the entry, not a later
still-correct verdict, not turning the option off, and not removing, exempting or
narrowing the recheck. A later wrong verdict raises its own flag as before.
Besides the pass, with `ask_on_cannot_tell` on, editing or retiring the entry resolves it
at once (see `ask_wait` above). With it off the server's routes leave an old open flag to
the pass, while `cayu knowledge edit` on a local store, which can't tell, still resolves it.

Only the current revision is ever checked. An older revision the model asks
`read_knowledge` for counts as can't tell when a check would judge it (worked out on that
revision, `applies` included, without running the check; an `applies` that raises counts
as would), so in withhold mode it is withheld too: nothing could ever clear it. An older
revision no check applies to is shown as it is.

A revision one check found wrong and another couldn't judge is marked not checked (or
withheld) as well as flagged. With flags turned off, a wrong verdict alone shows nothing,
as the application chose, but it never makes a revision another check couldn't judge
look checked.

A failing check never fails the tool or the recall that triggered it. The model can't
confirm an entry the checks judge either: where `RememberKnowledgePolicy(corroborate_kept=True)`
would let `remember_knowledge` record a confirmation of known text, it doesn't for an
entry a registered check applies to, and says that the application's checks decide;
when the revision's stored confirmation already records the fingerprints it gave (a
retry whose first attempt landed), it says so instead.
Who made each confirmation is recorded (`last_confirmed_by`, under "Confirming an entry"),
but freshness doesn't look at it: any other confirmation (a person's, the application's
re-index through `KnowledgeIndexer`) counts the same (see the section on how long "still
correct" lasts).

### When the fix is known

A check often knows more than "wrong": the function was renamed, the code was replaced.
Its verdict then carries a `KnowledgeCorrection`: the corrected `text`, an optional
`title` (the revision's own otherwise), and `basis`, what the corrected text rests on, as
`KnowledgeBasisRefresh(kind, reference, fingerprint)` items the runner dates when it
writes them. Without `basis`, the corrected text rests on the sources the wrong revision
rests on, without their fingerprints, as an edit of its text would: a check looks at each
source again. A fingerprint is never invented.

What contradicts the wrong revision (evidence with the `contradicting` role) stays with the
corrected text and keeps limiting its confidence, as it does when a model revises an entry:
a check that looked at one source hasn't settled what another one says. A check settles a
source by naming it, as the `source` of its evidence or as an item of the correction's
`basis`, with the kind and reference the source is recorded under. Once none is left, a
confidence that the evidence had limited goes with the old text. The reviewer reads how much
spoke for and against the old text and the new one, and the application's rule finds what is
left in `request.candidate_contradicting`. When the evidence can't be read, the correction
isn't written and the flag stands alone.

`KnowledgeChecks(wrong=...)` says what happens to a revision a check found wrong, beside
the flag every wrong verdict raises:

- `"propose"`, the default: a correction is written as a proposal for review, where the
  application's proposals for new knowledge go. It is a pending entry in the wrong
  revision's namespace and labels, so it waits wherever the application's other proposals
  wait: the inbox, `cayu knowledge list --status pending`, `cayu knowledge keep|drop`.
  Its metadata (`cayu:correction`) says which revision it corrects, for which reason,
  which check proposed it and the check's evidence; `cayu knowledge show` prints them. While it
  waits, the model is shown the proposed text in place of the old revision's, marked as
  unreviewed. A wrong verdict without a correction raises its flag, and while the flag is
  open the revision doesn't count as checked: it is shown with the flag, or, where flags are
  hidden or with `unchecked="withhold"`, as `unchecked` says.
  Where the application's rule for new knowledge keeps it without review, it is published
  as `"correct"` does instead (below).
- `"withhold"`: no correction is written. The revision is listed without its text, with
  the flag's title, until the flag is settled.
- `"correct"`: the correction is published at once as the entry's next revision (see
  "Correcting directly" below), and the model is shown the corrected text in place of
  the old revision's.

`KnowledgeChecks(show_proposed=False)` keeps writing corrections as proposals for review,
while showing every revision with an open flag a registered check raised — and any pending
correction a registered check proposed, even when read directly under its own entry id — as
`wrong="withhold"` shows it, on every path and until the flag is settled: the model sees
neither the wrong text nor the unreviewed correction. It is refused together with
`wrong="withhold"`, which writes no correction. The default is `show_proposed=True`.

The default follows the application's rule for new knowledge. Cayu has no
application-wide place for that rule: an application gives it to each knowledge tool
(`RememberKnowledgePolicy(governance=...)` and the tool's `activation_policy`). So the
registry takes the same rule explicitly, `KnowledgeChecks(governance=...,
activation_policy=...)`, checked as a tool checks it. With none given, or reviewed
governance, every correction is proposed and waits for a person. With automatic or
autonomous governance, the policy is asked about each correction before anything is
written, shown the exact revision the correction would become as its candidate, from the
curator's source (a check is the application's own code) or, for a correction a model
wrote, a model note's source. It may publish it at once (as `"correct"` does, recording
the decision on the edit), send it to review (a proposal), or reject it (nothing is
written; the flag stands). A policy that fails or times out sends it to review. It is
bounded by its own `KnowledgeGovernanceConfig.policy_timeout_seconds`, as for the tools.

At use, the verdicts and their flags are recorded within the read's deadline, as before;
what becomes of a correction (asking the rule, publishing, proposing) then runs to its
end on its own. The read waits for it until its deadline and shows what is there by then,
so a rule slower than a read loses nothing: the correction is published or proposed after
the read returns, and the next read shows it. Only the process ending stops it; the
scheduled pass then finds the revision wrong again, as its own flag is on it.

Whatever `wrong` and the rule say, a correction is proposed rather than published when:

- its check reviews its corrections (`KnowledgeCheck(review_corrections=True)`; an agent
  check unless the application lets it correct directly, see "Rechecks run by an
  agent");
- it would replace a revision the same check's correction published without showing
  that a source changed since. Only a source both name (the same kind and reference),
  with a fingerprint on each side that differs, shows it. No basis, no fingerprints on
  either side, the same fingerprints, or other sources named count as nothing changed. A
  check that flips between two answers so writes one revision, then one proposal per
  revision and reason, as any proposal;
- a proposal for that revision and reason exists, waiting, kept or dropped: it is left
  with the person who has it or decided it. It is read as a reviewer of the finder's scope
  reads it (`knowledge_review_scope`: that scope plus its archived entries), so a person's
  drop is seen whatever the finder's scope admits. When that can't be read (a store
  without review reads, or a scope that admits no pending entries), the correction is
  proposed too.

A correction that says what the revision already says writes nothing.

#### Correcting directly

The correction is published as the entry's next revision through the same edit a
person's keep of a proposal makes (`revise_knowledge_entry`), fenced to the revision the
check judged, in the check's name: the edit records `edited_by`
`knowledge-check:<check id>` and, under `correction`, what it corrected (the revision,
the reason), the check's evidence, when it was found and, for a correction a model wrote,
the recheck session. Its basis is the check's, dated by the runner, as a proposal's is.
No proposal is written. The flag on the old revision then reads as settled by an edit
(`edited`), and `cayu knowledge flags show` says a check applied the correction and which
revision it became, where a kept proposal reads as kept by a person; `cayu knowledge
show` names the check on the revision it wrote.

It is written through the scope of whoever found the revision wrong, as a proposal is: at
use the reader's, on the schedule the pass's, after a change the caller's. On every path
that shows kept knowledge, the revision a check's correction replaced is withheld while
that correction is the entry's current revision, with the line "Withheld, found out of
date: <flag title>. A check corrected it without review; this is what the entry says now:
<text>", within the same bound as a proposed correction. So the session whose read
triggered the check reads the corrected fact. This rests on the entry's own record (the
corrected revision says which revision it replaced, and the flag's title), not on the
flag, which the flag pass settles once the revision is no longer current. So a read of
the older revision, a recall projection frozen before the correction, or a search index
not caught up yet all get the corrected text. Once a later revision replaces the
correction (a person's edit), the older revision is shown as it was: the current text is
no longer the check's. With checks registered, each read looks at the current revision of
the entries it shows once the checks are done, also with checks off at use, within the flag
lookup's deadline.

When several checks find one revision wrong, each raises its flag on it; then at most one
correction replaces it, the first in the checks' order that is published. The other
verdicts are about the replaced revision, so nothing of theirs is written on the new one:
its checks judge it on its own at its next use or pass. A recheck after a change counts
the entry as flagged.

A write that is refused leaves things as they were, and never fails the read: the entry
was edited or archived after the verdict (the edit is fenced to the judged revision, so
the newer revision stands), a scope that may read but not write the entry, or a text too
long for one entry. It is logged and the flag stands alone, as for a verdict without a
correction. The scheduled pass reruns a check on a revision its own flag is on, so it
corrects the entry later through its own scope. A store with a `KnowledgeBasisRequirement`
treats the correction as the edit it is: without a basis from the check, the corrected
text keeps the sources the revision rests on, without their fingerprints. Two runs that
find the same revision wrong at once (two processes, or the scheduled pass and a read)
write one revision: the second edit is fenced to a revision that is no longer current.

What the model sees: on every path that shows kept knowledge, a revision with an open flag
a registered check raised, and a correction waiting for it, is listed as a withheld entry
is (see "What a verdict does"), with the line "Withheld, found out of date: <flag title>.
Use this correction instead; a check proposed it and nobody has reviewed it yet: <text>".
So the session that met the wrong revision carries on with the corrected fact for the
task in hand. The proposed text is shown within the bound of a flag's text
(`MAX_SHOWN_CORRECTION_TEXT_BYTES`), with secrets redacted as the flag's are. In withhold
mode, or with `show_proposed=False`, the line ends "Its text is not shown until the flag is
settled." This holds with
flags hidden too: it is about the text, not the flag. It also holds with
`KnowledgeChecks(at_use=False)`: no check runs at use then, but what the checks recorded
(an open flag a check raised, on the schedule or after a change) still withholds the
revision or puts its proposed correction in its place.

The proposal is written and read through the scope of whoever found the revision wrong,
at use the reader's and on the schedule the pass's. A reader whose knowledge scope admits
no pending entries can neither write a proposal nor see one: it sees the flag as before,
and the scheduled pass, given a scope that admits them, proposes instead. A proposal that
can't be written (that scope, or a store with a `KnowledgeBasisRequirement` when neither
the correction nor the wrong revision says what it rests on) is logged, and the flag
stands alone. The proposals are read together with the current entries once the checks are
done, within the flag lookup's deadline, and never failing the result.

Application code proposes an edit of its own with
`propose_knowledge_edit(store, entry, text=..., proposer=..., reason=..., metadata=...)`
(`cayu.knowledge.edits`): no check, no flag, and no place in front of the model while it
waits. It is kept, dropped and goes stale as a correction does. The revision it becomes
takes its `metadata` keys (`None` removes one) and records the proposer and the reason, so
an application that mirrors a source of its own can read there which wording was last kept.
Its id comes from the revision, the proposer, the reason and the whole edit, so the same
edit of one revision is proposed once, whatever became of it. An edit changes the text;
one that leaves it as it is writes nothing (`unchanged`). One of a revision that is no
longer current is refused to the proposer. So is one whose `entry` differs from the stored
revision, since the same ID and revision number may by then belong to an entry created again:
pass the entry as it was read, not a shortened or changed copy.

A proposal of either kind that a person could neither keep nor drop isn't written: its
review request must fit one activation request, its metadata must leave room for a drop's
record, and the revision it would become must be a valid entry. An edit is refused to its
proposer; a check's correction is logged, and its flag stands alone. A keep that couldn't be
published with the reviewer's notes is refused before the decision is recorded.

One proposal per revision and reason: its id comes from the entry, the revision and the
flag's reason (`knowledge_correction_id`). Finding the same text, title and basis again,
at use, on the next pass, in another session or in two at once, writes nothing more. When
the same check finds the same revision wrong for the same reason with another text, title
or basis while its proposal still waits, the newer wording is written as the next pending
revision of that same proposal entry, so the reviewer reads the latest wording and the
model (with `show_proposed=True`) sees it too. A proposal written by a person, a model
(including an agent recheck) or application code is never replaced by a check. An entry created again
under the ID of one that was deleted for good has the same revision numbers. When that id
already holds a proposal for the earlier entry, the new one's proposal gets an id of its own,
and the earlier one can only be dropped. `find_knowledge_correction` looks at both ids and
returns the proposal made for the very entry you pass, also after the earlier one is gone. A recheck after a
change (`recheck_knowledge_on_change`) proposes the same way as the scheduled pass. A person's "still
correct" on the flag stands: nothing is proposed against it.

Keeping a proposal (`cayu knowledge keep`, the inbox, or `KnowledgeReviewWorkflow.approve`)
is an edit of the entry it corrects: its text, title and basis are published as that
entry's next revision, in the reviewer's name, through the same code as `cayu knowledge
edit`. The entry keeps its id, labels, visibility, sources, retention (`expires_at`) and
history, and the flag on the old revision is settled. The proposal is then archived as
applied. So keeping it needs what editing the entry needs: a reviewer the inbox access
rule lets decide the proposal but not see the entry it corrects is refused, on the keep
route and in the inbox alike, also when repeating a keep. A retry of the keep with the
same operation id finishes what an interrupted keep left undone. The keep route (and so
`cayu knowledge keep`) answers with the entry it corrected, at the revision the correction
became (`archived`, when the proposal asked to retire the entry), naming the proposal in
`kept_correction`: a caller whose scope admits no archived
entries can read that, while the applied proposal is archived. Repeating the keep with the
same operation id answers the same; a keep of a correction someone else kept is refused
(409), naming the revision it became. The inbox answers a kept correction as settled
("keep"), on the first call and on a repeat by whoever kept it, also for a scope without
archived entries; anyone else gets its settled state as a conflict, as for any keep.
Pass `--revision N` to `cayu knowledge keep` or `cayu knowledge drop` (or
`expected_revision` to the routes behind them) to decide only on the revision you read; the
inbox passes it automatically, so a keep or drop on a wording that a check has since
replaced is refused. Dropping it archives the
proposal and leaves the revision flagged; the dropped proposal keeps its id, so that
dropped wording is never proposed again for that revision and reason. When the same check
later proposes a different wording for that revision and reason, it is written as the next
pending revision of the same entry, carrying the digests of the dropped wordings in
`cayu:correction` so none of them comes back. While it waits, a
proposal has the audience and retention of the revision it corrects (its namespace,
labels, visibility, source fields and `expires_at`).

When the entry changed while the proposal waited (a person edited or archived it), the
proposal is stale: keeping it is refused, saying the revision it corrects is no longer
current, and it can only be dropped. If the check still finds the new revision wrong, it
proposes again for that revision. An edit that lands between the keep's check and its
own edit stands, and is logged; the kept proposal then stays as an entry of its own.

A proposal holds a digest of the revision it was made for, and the store compares it when the
keep writes: an entry created under the id of one that was deleted for good isn't that entry,
though its revisions start over, so the keep is refused and changes nothing there. A proposal
without the digest, written by an earlier release, is compared by id and revision number.

`cayu knowledge flags show ENTRY_ID` names each flag's proposed correction, if the
reader can see one, with whether it waits for review, was kept or was dropped, and how to
read, keep or drop it.

For example, a note says "Refunds are computed by `compute_refund` in the billing
module" and rests on that function. The function is renamed; the check finds the old name
gone and the new one in its place, and proposes the corrected note:

```python
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence


async def function_still_named(subject):
    for item in subject.validity.basis:
        if item.kind != "function":
            continue
        found = await code_index.lookup(item.reference)  # the application's own index
        if found is None:
            return KnowledgeCheckVerdict.cannot_tell()
        if found.name != item.reference:
            return KnowledgeCheckVerdict.wrong(
                "function_renamed",
                KnowledgeContradictionEvidence(
                    source="code-index",
                    summary=f"{item.reference} is now named {found.name}.",
                ),
                title="Names a function that was renamed",
                correction=KnowledgeCorrection(
                    text=subject.entry.text.replace(item.reference, found.name),
                    basis=[
                        KnowledgeBasisRefresh(
                            kind="function", reference=found.name, fingerprint=found.digest
                        )
                    ],
                ),
            )
    return KnowledgeCheckVerdict.still_correct()
```

The next answer that would show the note shows it withheld with the proposed note in its
place, marked unreviewed. A person reads the proposal in the inbox and keeps it; the
note's next revision says `calculate_refund` and rests on that function.

### The two triggers

At use, the checks run inside `knowledge_use_notes`, on exactly the revisions about to be
shown, on every path that shows kept knowledge: `search_knowledge`, `read_knowledge`,
`list_knowledge`, `find_knowledge`, and automatic recall with its memory deltas and
re-anchors. Each revision is read through the store and access scope of the read that
found it, so a check never runs on, confirms or flags an entry that caller couldn't read.
The flags already on the revisions are read first, within the flag lookup's own deadline
(`DEFAULT_KNOWLEDGE_FLAG_LOOKUP_SECONDS`), so flags are as reliable as without checks;
then the model waits for the verdicts, each check bounded by `check_timeout_seconds`
(1 s) and the whole result by `deadline_seconds` (2 s). Revisions not settled by the
deadline count as can't tell, and a slow store is cut off rather than waited for. At most
100 revisions are checked per result. A tool given its own flag store, other than the
application's, reads it once, alongside the checks.

What is shown is decided once the checks are done, from the flags, the current entries and
the corrections proposed for them as they are then. A result that waited for a check (or ran
out of time) reads the flags once more, then every entry with one `get_entries`. One that
waited for none (nothing to check, or verdicts that still stand) uses what the checks read,
and reads together only the flagged entries and their corrections, and any entry past the
100. The shipped valid-until check reads nothing but the entry, so nothing waits for it. With
`ask_wait`, a revision left unjudged, or a question already open, counts as a wait too.
All this has the flag lookup's
deadline once more, so one result waits at most twice that deadline plus the check deadline
(6 s with the defaults). Whatever the use learned holds until a later read says otherwise,
also when a read fails: a question known to be open withholds the text, and a correction
that a check of this use published is shown. A revision shows as it is only when the checks judged
exactly that revision and found it right, or none applies to it. Otherwise a correction that
stands at that moment is shown in its place, or it counts as not checked. An entry edited,
archived or deleted while its checks ran, or a correction dropped then, never leaves a text
that was found wrong looking checked; only `unchecked="silent"` says nothing about it.
A flag a person closed meanwhile isn't shown, and a question answered meanwhile isn't
waited for; the revision then counts as not checked until its next use.

`max_concurrency` (8) bounds the checks one registry runs at once in the whole process,
across every result, session and event loop. At use a check waits for a free slot until
its result's deadline; in the scheduled pass, for at most
`SCHEDULED_KNOWLEDGE_CHECK_SLOT_WAIT_SECONDS` (60 s). Its own timeout starts once it holds
the slot, and at use is cut to what is left of the deadline; with less than
`MIN_KNOWLEDGE_CHECK_SECONDS` (50 ms) left then, it gives the slot back, isn't started and
counts as can't tell. A timeout or deadline below that floor is refused when the check or
registry is built. The log tells the cases apart: no slot before the deadline, a slot too
late to run, or timed out while running (a slow source).

What bounds what:

- **Checks**: the slots. A scheduled check takes one of the scheduled slots first (half
  of `max_concurrency`, at least one), then a shared one, so with two or more slots the
  scheduled pass never holds more than half of them and checks at use always find room
  beside it. With `max_concurrency=1` the scheduled share is that one slot, shared with
  checks at use, which then may wait behind a scheduled check. Within one result or one
  pass, at most `max_concurrency` checks wait for or hold a slot at once; the rest wait
  their turn inside the result, so many checks don't all crowd the shared slots.
- **Rechecks on one revision**: the `UNTIL_CHANGED` checks a revision needs run as one
  group, so their verdicts land in one record and a change they all watch can settle.
  The group takes a slot for each of them at once, or none: waited for, it waits for all
  of them; left running in the background, it starts whole or not at all, and the entry
  is then "Not checked" and tried again on a later use. While any of them runs on the
  revision, the group counts as running. More of them than `max_concurrency` on every
  revision they may share (none with its own `applies`, `namespaces` or `entry_kinds`)
  is refused when they are registered; a larger group found at use is logged once and
  its checks take turns in every slot there is, as a scheduled group larger than the
  scheduled share does in that share.
- **Store calls at use**: a result makes at most `max_concurrency` store calls at once.
  Its revisions don't wait for each other's checks, so a revision no check applies to,
  or a fresh one, is settled without waiting behind any check.
- **A result**: its deadline. Under contention, checks that get no slot before it are
  can't tell. With the defaults (8 slots, 1 s per check, 2 s per result), a result's
  checks fit when its revisions times their applicable checks, divided by the free
  slots, times how long one check takes, stays within 2 s.
- **A scheduled pass**: it works on as many entries at once as the scheduled slots, and
  starts no entry after `pass_deadline_seconds` (15 minutes by default). A pass cut
  short is incomplete, so no flag on a current, active revision is resolved on its
  strength (flags on entries that are gone or revisions that were replaced still settle),
  and each pass starts at a
  random point, so later passes reach what one missed. Slot waits are cut at the
  deadline, so a pass takes at most its deadline plus one check timeout, beyond store
  calls in flight, which aren't timed, as in any flag pass.

A check runs as a task holding its slot until it ends. When its time is up the
task is cancelled and the result goes on without waiting for it; the slot comes back
when the task ends. A check that catches the cancellation and keeps going keeps its slot
until it ends, so such checks can take at most `max_concurrency` slots, and
`KnowledgeChecks.health()` shows them in `running` (with `scheduled_running`, `waiting`
callers, the bounds and whether the registry is closed). Writes the checks cause (a confirmation, a flag) happen after the
verdicts, in the same work the deadline cuts off: one still in flight then is cancelled
and not waited for, and if it lands anyway it is the same idempotent write a later use
would make (a flag keyed by revision and reason, a confirmation that never moves back in
time).

`CayuApp.aclose` closes a registry the app created once shutdown settled; one passed in
stays open for whoever else uses it (`KnowledgeChecks.close()` closes it by hand). A
closed registry starts no check, and each counts as can't tell.

Recall freezes what the checks said in its projection, as it does flags: later steps of
the interaction, and rebuilding the context from its checkpoint, render the same bytes
without rerunning them or writing again. The marks never make a recall fail or break its
budgets: if they don't fit, the knowledge is shown unmarked first, a withheld entry stays
withheld, and as a last resort it is withheld without its line, which is never larger
than the entry it replaces.

The switches are separate. Flags: `CayuApp(show_knowledge_flags=False)`,
`AutomaticRecallContextPolicy(show_knowledge_flags=False)` and a tool's `flags=False`
hide flags, including the ones checks raise, and nothing else. Checks:
`KnowledgeChecks(at_use=False)` stops them at use for the whole app (the schedule stays),
`AutomaticRecallContextPolicy(check_knowledge=False)` for one recall policy, and a tool's
`checks=False` for that tool. With checks on and flags hidden, a wrong verdict still
raises its flag for the inbox, and can't-tell marks and withholding still apply.

On a schedule, `knowledge_check_producer(checks, store, notices, namespace=...,
access_scope=...)` is a producer for `KnowledgeFlagMaintenance`, so the same checks run
from `run_knowledge_flag_maintenance_worker`. Each pass reads the active entries in its
namespace, labels and access scope (all of them, or up to `max_entries`), and decides for each revision
as at use, except that a check with a flag of its own on the revision always reruns, to
see whether the cause is gone. A wrong verdict becomes a `contradiction` finding with its
evidence, which the router confirms against the current revision; when that flag was
acknowledged, the same evidence keeps it acknowledged and unchanged while different
evidence opens a new occurrence (keeping the acknowledged one with its text). A check that can't
tell (or whose `applies` raises) keeps the flags it raised on that revision; the pass
resolves the others it no longer finds. It resolves only flags on entries it covered:
the scan reports the entries it read (`KnowledgeFlagScan.covered`), and a flag on any
other entry that still exists, such as one raised at use in another namespace, is left
alone, whether open or acknowledged; a flag on an entry that no longer exists anywhere is
resolved. Past `max_entries` or the pass deadline the scan is incomplete: flags on current,
active revisions stay as they are, and those on entries that are gone or on revisions that
are no longer current or active still settle. Two
passes for two namespaces can share one registry. Passes running at once on the same
namespace raise and resolve idempotently; when their verdicts differ the last write
stands until the next pass. A pass resolves only
flags it read before its checks ran, and each only while it is still that very flag, which
the notice store decides in the transaction that resolves it
(`NoticeStore.resolve_notice(seen=...)`). So a flag raised or changed while the pass runs,
by another pass, a check at use or a person, stands until the next pass, and one a check
merely kept is never opened again after someone resolved it.

With `max_entries` left out, a pass reads every active entry a list page at a time, so it
holds one page of entries (as many rows as a kept-knowledge list page with text: 100, each
entry whole, since a store bounds a page's previews, not its entries' text), the ones its
checks are on, its findings and the ids it covered. A pass that reads from the top to the
end, and whose every check got a slot in time, is complete, and resolves flags as above;
one in which a check got none is incomplete, and the next pass goes on as after a cut. One cut
short by `pass_deadline_seconds` remembers where it stopped, past exempt rows too, and the
next pass of the same producer goes on from there to the end; that pass didn't read the
top, so it is incomplete, and the one after it starts at the top again. A worker's passes
so reach every entry in turn; a new process starts from the top.

`max_entries` caps a pass for a person who wants one. Cayu sets no upper bound on it: an
application may derive it, for example from what is left of a budget divided by what one
check costs. A capped pass holds that many entries in memory, and `pass_deadline_seconds`
bounds how long it starts new ones.

### Exemptions

An application keeps entries out of its checks on the registry, beside the triggers,
without editing each check's own filter (`basis_kinds`, `entry_kinds`, `namespaces`,
`applies`):

```python
checks = KnowledgeChecks(
    [catalog_check, valid_until_check()],
    exempt_kinds=("preference",),
    exempt=lambda entry: entry.metadata.get("recheck") == "never",
    exempt_at_use=lambda entry: entry.kind == "price_list",
)
```

- `exempt_kinds`: entries of these kinds are never checked, on any trigger, by any
  registered check. Kinds are named and validated as in
  `KnowledgeBasisRequirement(exempt_kinds=...)`, so one tuple can serve both, but the
  registry doesn't take the store's on its own: that rule says which kinds may be written
  without a basis, and such an entry can still be worth checking, by `valid_until_check()`
  or another check with `without_basis=True`. Pass `exempt_kinds=requirement.exempt_kinds`
  when the two mean the same.
- `exempt(entry)`: the application's rule for one entry or a group of them, on every
  trigger. It reads what the entry carries: its kind, its namespace, or a metadata key the
  application writes. Not its labels, which decide who can read it. Kind, namespace and
  metadata carry over to each new revision, including one made with `cayu knowledge edit`.
  A person sets the kind with `cayu knowledge add --kind` and sees it, and the metadata,
  with `cayu knowledge show` (`--format json` for the metadata).
  `cayu knowledge edit ENTRY_ID --revision N` changes them on an existing entry, as a new
  revision: `--kind KIND`, `--metadata KEY=VALUE` (the value is text) and
  `--remove-metadata KEY`, besides the basis and date (see
  [Writing them from tools, the CLI and the server](#writing-them-from-tools-the-cli-and-the-server)).
  New text, when given, goes right after `ENTRY_ID`, before any option. Keys Cayu writes can't be set or removed this way: those
  starting with `cayu:` or `cayu_`, and `tool_name`, `session_id`, `agent_name`,
  `environment_name` and `workspace_id`, which record who wrote the entry. An edit the
  current revision already has (the same text, title, kind, basis, date, and metadata
  already set or absent) succeeds without publishing anything: no new revision, no edit record, and its
  confirmation, checks and flags stay as they are, an open flag included. Its result has
  `changed: false` and the current revision, and the command says so on stderr; any
  other edit reports `changed: true`. An edit that gives no text, or the
  text the entry already has, keeps the revision's chunks and evidence as they are. An edit that changes something but not the text,
  also one that gives the text the entry already has, is refused while the revision has an
  open flag: settle the flag first (change the text, or confirm it is still correct). The
  text counts as the one the entry has when it differs only in line endings (CRLF or CR for
  LF), in spaces and tabs at the end of lines, or in empty lines or a newline at the end of
  the text, which editors often add to a `--file`. Such an edit is one without text in every
  respect: the entry keeps its text as stored and, unless the edit gives a new basis, its
  fingerprints and a `last_confirmed_at` written with it, so a check that date still
  satisfies doesn't run again. An edit
  therefore can't change only those: not add or remove a Markdown line break written as two
  spaces, or spaces that end a line of a code block. Any other difference is a changed text: leading
  whitespace, spaces inside a line, empty lines between others, other whitespace characters
  (a no-break space, say), case or Unicode form. An entry that holds only the start of a
  longer document is compared with the whole document exactly as sent, by its source hash.
  An entry whose `source_hash` your application wrote itself, so that its text doesn't hash
  to it, is compared by that hash alone: even its own text, sent with another field, is new
  text there, so leave the text out. This is about a
  person's edit: indexing, adding, proposing and correcting compare text exactly. An edit
  that changes or removes the date is not refused for the flag `valid_until_passed`, which it settles;
  any other open flag, one from `valid_until_check(reason=...)` with a reason of your own
  included, still refuses it. Moving an entry to a kind the store requires a basis for is
  refused when the entry records none, unless the same edit gives one (`--basis`).
- `exempt_at_use(entry)`: not checked at use, but still on a schedule and on change: for
  an entry that is costly to recheck and used constantly. `at_use=False` turns every check
  off at use instead; one check alone is kept off at use by its `applies` returning `False`
  when `subject.trigger == "at_use"`.

The rules are called with the entry alone, before anything else is read, so keep them
cheap and synchronous. One that raises is logged and counts as no: the entry is checked.
An exemption is never assumed.

`cayu knowledge show ENTRY_ID` through the agent (`--server-url`, `--application`) says
where a kept entry stands, from the registry's own decision: `exempt` (no check runs on it),
`exempt_at_use` (spared at use only), the checks whose filters take its current revision
with the triggers they take it on (`applying`), and those whose `applies` failed
(`undecided`, which count as applying). The two lists don't read the exemption, so they say
what would run without it. At use is left out where the registry never runs the check
there (`at_use=False`, or an agent's recheck not turned on at use); a scheduled pass and
the change trigger run only where the application runs them. `--json` gives the same facts under `checks`, with `available`
false and a `reason` where they can't be known: on a local store, which has no running
application and so no registry, for an entry that isn't kept, and from an agent whose Cayu
is too old to report them.

No check runs on an exempt entry, so it is never marked "Not checked" and never withheld
for lack of a verdict (`unchecked="withhold"`). One exempt on every trigger isn't marked
"Not recheckable" either (`mark_unrecheckable`): the application said checking doesn't
apply to it. One exempt only at use still can be, since the other triggers may check it.
`remember_knowledge` records a model's restated basis as a confirmation only for an entry
exempt on every trigger (or that no check applies to), as before.

An exemption decides whether checks run, not what is shown. The flags already on a
revision are still read and shown, whoever raised them, and a revision a check found
wrong earlier stays withheld, or replaced by its proposed correction, until its flag is
settled. It never makes a revision readable that the reader couldn't read: older
revisions and withheld entries are decided as before. Flags from rejected work
(`RejectedWorkFlags`) and flags the application raises itself aren't checks, and an
exemption doesn't touch them.

The scheduled pass passes over entries exempt on a schedule as it lists them: they don't
count against `max_entries`, so they never take the place of an entry a check judges, and
they aren't covered, so their flags stay as they are. Reading past them is bounded by the
pass deadline, which then leaves the scan incomplete. The change trigger reports them as
`skipped`. At use, a revision past the 100 checked per result, or one whose entry wasn't
read by the deadline, counts as not checked before its exemption is known.
Which corrections stand in at use has no such number: the current entries and the
corrections are read with one `KnowledgeStore.get_entries`. A store of your own that doesn't
override it is read one entry at a time.

### Not waiting for a recheck

By default the model waits for the checks at use, as above. An application whose checks
are slow can let it proceed instead: `KnowledgeChecks(while_rechecking="proceed")`, or
`KnowledgeCheck(while_rechecking=...)` for one check, which overrides the registry's (a
cheap check can keep the model waiting while a slow one lets it proceed). The model then
sees the entry's text at once with the line "Being rechecked: this is being compared with
what it rests on now and may turn out to be out of date.", the result ends with a note
saying so, and tool results carry `check: "rechecking"` on the item. The check finishes in
the background and its verdict is recorded as a waited one would be: a flag, a proposed
correction, a confirmation.
Where the registry publishes corrections ([Correcting directly](#correcting-directly)),
the background run publishes it too, after every flag of that revision is raised.
A later use sees it: any knowledge tool that shows the
revision again, and the next interaction's recall, mark it "May be out of date" (or
withhold it, or show its correction), unless flags are hidden; the note promises the
model no later mark for that reason. What recall already put in front of the model in the
current interaction stays as it was: recall freezes its projection, and its deltas follow
changes to knowledge, which a flag is not.

The background run takes its slots as any check does, but only ones free at that moment,
and the revision's rechecks take theirs together: with not enough free the entry is
marked "Not checked" as with a waited check that got no slot, and nothing is queued.
A check with its own `at_use_wait_seconds`, such as an agent's recheck, holds one of the
scheduled slots too while it runs on, as it does when the use waits for it, so such checks
never take more than the scheduled share.
An agent's recheck that doesn't run at use (no `at_use=`) isn't left running: it answers
"can't tell" at once, and its entry is "Not checked".
It runs within the check's own timeout
(`check_timeout_seconds`, or the check's `timeout_seconds`), not the result's deadline. A
check already running on the same revision, for any use, waited or not, or for the
scheduled pass, isn't started again; the entry is marked being rechecked and that run
records the verdict. The same revision means the same store read under the same access
scope: entry ids are unique only within one store, so a revision with the same id and
number in another store, or read under another scope, is checked on its own, and what the
registry remembers of one run (a session's verdict, a kept wrong verdict) is never used
for the other. What it remembers for a store is forgotten once that store object is freed, and a
store opened later never finds it, wherever it is allocated. A store that can't be weakly
referenced shares no run and has nothing remembered. A revision with some checks waited for and some proceeding waits for
the first, shows the second as being rechecked, and is confirmed only once all of them
found it still correct. A fresh revision runs only its `EVERY_USE` checks (and those whose
watched item just changed); an
`EVERY_USE` check that proceeds starts a run on each use unless one is in flight, so a
use never waits for it and the flag it raises shows from the next use on.

The floors (see the section on how long "still correct" lasts) decide whether a check
runs at all, before it is started either way: a plain check resting under `plain_floor`
isn't started, and a recheck held by `recheck_floor` after a change isn't left running
either, so the entry is marked "Not checked", not being rechecked. On a revision an
agent's recheck applies to, the plain checks are the evidence its decision needs, so they
are waited for even when set to proceed; the recheck itself proceeds. A recheck left
running remembers its verdict in the session with the fingerprints its use saw, for up to
a day, as a waited one does, and its confirmation is written by the same rules, so the
floors count from it. One that gets no slot or runs out of time records nothing: the entry
is marked not checked, and the next use decides again.

The run records in the reader's scope, at the runner's time of the use, for the session
that triggered it, keeping only the session's id: the session may have ended by then.
When the revision was edited, archived or deleted meanwhile, nothing is recorded: the
verdict was about a revision no longer shown. A run cancelled, or lost with its process,
records nothing, and the next use starts again. `KnowledgeChecks.health()` counts these
runs in `rechecking` (their checks are in `running` too). `CayuApp.aclose` cancels the runs
the app started and waits for them to end (the `knowledge_rechecks` shutdown step), and
`KnowledgeChecks.close()` cancels every run of the registry. Without `CayuApp`, the
`KnowledgeCheckBinding` that started them stops them with `await
binding.rechecks.drain(timeout_s)`.

Where a run's wrong verdict is kept: with a notice store bound (an app with one; every
generated project has one), its flag is kept there, as at any use. Without one, the
registry keeps the wrong verdicts of these runs itself, by check and exact revision,
within the same bound as the verdicts it remembers per session
(`MAX_REMEMBERED_SESSION_VERDICTS`), so every later use in the process shows the flag (and
withholds the revision, or shows its proposed correction, as `wrong=` says) until a check
finds that revision still correct; a revision that moves on is checked afresh. They are
lost with the process, and a scheduled pass, which needs a notice store, never reads them.
With the default freshness, nothing else settles such a verdict, so it spares a plain
check on the default freshness that found it for an hour. An `UNTIL_CHANGED` recheck is
never spared by a flag without a notice store, its own or another check's: only
`recheck_floor`, counted from when it found the revision wrong, holds it, and past that a
change runs it. After an hour a kept verdict's check is due again, whatever else would
spare it. Its flag still shows until that
run returns a verdict (meanwhile, for a rerun left running), but no longer counts as a flag
on the revision, and what the run finds is shown. A check that finds the
revision still correct, waited for or not, drops the kept verdict, and it no longer
blocks anything in that use: the confirmation, or the background run's record, is written
as if it had never been kept. An explicit
`EVERY_USE` check reruns on every use, and one with a window is spared within it, as
before. A wrong verdict a use waited for is kept the same way, so other sessions see it
too, and the plain floor is never recorded by a use in which a check found the revision
wrong or a wrong verdict (kept, or remembered in the session) still stands.

Proceeding shows an entry no check has judged yet, which `unchecked="withhold"` exists to
prevent, so the registry refuses the two together, also for a check registered later.
With `unchecked="silent"` nothing is said about a recheck still running either.

### How long "still correct" lasts

Comparing a fingerprint is cheap; a real recheck, a model run, is not. So by default
"still correct" lasts until what the entry rests on changes, and each check's freshness
(`fresh_for`) says how it takes part:

- A plain check (an application function) runs on every use (`EVERY_USE`), so a changed
  source is caught soon. It is what watches the fingerprints: it looks at the source and
  says still correct, with the fingerprint it found (`refreshed`), wrong, or can't tell.
  So it doesn't run on every one of many uses at once, it rests while the revision was
  confirmed within `KnowledgeChecks(plain_floor=...)` (a minute), or its plain checks
  found nothing changed within that time in this process, for that store; on a scheduled
  pass it rests while the revision was confirmed within the hour, since use covers the
  entries people use. A check given `fresh_for=EVERY_USE` explicitly never rests. A
  confirmation by plain checks alone that changes no fingerprint isn't rewritten until
  it is an hour old, so a popular entry doesn't cost a write a minute.
- An agent's recheck (`agent_knowledge_check`) runs only when what the revision rests on
  changed (`UNTIL_CHANGED`). The plain checks run first. The recheck stands, which counts
  as it saying still correct, when the revision is confirmed, nothing is new, and every
  fingerprinted item it looks at (its `basis_kinds`) was refreshed just now by a plain
  check that found it still correct, to the fingerprint the confirmation records. Only
  that positive evidence counts: a plain check that passes without refreshing an item, or
  covers another kind, or didn't run, shows nothing about it. It runs when the revision has
  no confirmation yet, when a plain check refreshed one of its items to another
  fingerprint, ran and couldn't tell, or found it wrong where no flag of that reason was
  raised yet. A plain check that never ran (no slot, out of time) is not news, and while
  it covers an item nothing else refreshed, the recheck is spared: nothing is known
  either way, and a source that always times out doesn't pay for a recheck per session.
  A finding
  repeated on a flag already raised is nothing new either: the flag is shown, and a
  recheck could neither clear it nor confirm the revision, so none is paid for. That
  holds only with a notice store, where a person settles the flag; without one no flag
  spares a recheck. An open
  flag of a reason no check owns (one the model raised with `flag_knowledge`, say) doesn't
  make the recheck run either: it waits for a person to settle it, or for a plain check
  to see what the entry rests on change.
- `recheck_floor` (ten minutes) is the least time after a confirmation before a recheck
  on that revision runs again. It counts from the stored confirmation, so it holds across
  sessions and processes. A recheck that can't tell writes no confirmation, so the
  process remembers instead when the model answered an agent's recheck that then ended
  without saying still correct or wrong (it couldn't tell, failed or timed out), per
  store and access scope: that recheck isn't started again on the same revision within
  the floor of that run's end, in any session, even if what the entry rests on changes
  again meanwhile. A change the application reports (`recheck_knowledge_on_change`) runs
  it regardless. The entry is marked "Not checked" then, as for a change the floor
  holds, and a scheduled pass counts it as can't tell. A recheck the model never
  answered (no slot, out of time, not turned on at use, refused by a limit, budget or
  provider capacity, a provider error or a timeout before any output) holds nothing, so
  such failures may rerun on the next use; a recheck with an explicit `fresh_for="every_use"`
  is never held, and a later run that says still correct or wrong clears the hold. A
  source whose fingerprint changes on every read (an ETag, a
  hash that includes a time) would otherwise rerun the recheck on every use; it reruns at
  most once per floor after each confirmation, and a warning is logged once when a fingerprint changes again within
  minutes of a confirmation. A change seen within the floor isn't trusted silently: the
  revision is marked "Not checked" (or as `unchecked` says) until the recheck may run. The
  application's `read_fingerprints` must give fingerprints in the plain check's format,
  or the two keep disagreeing about the source.
- A revision none of whose fingerprinted items a plain check refreshed can't be seen to
  change: it records no fingerprint, or no plain check covers those items. At use, a
  recheck there stands in the session that ran it for up to a day (sessions can run for
  months, so it lapses then and the next use rechecks; a wrong one lapses after an hour, as
  a kept one does), and while the confirmation is
  younger than `KnowledgeChecks(unwatched_floor=...)` (an hour), so a popular entry costs
  at most about one recheck an hour, and a new session after that rechecks on first use. The session memory is per process and bounded
  (`MAX_REMEMBERED_SESSION_VERDICTS`); losing it to eviction or a move to another worker
  costs at most one rerun, and only after that floor. A scheduled pass, which has no
  session, reruns it once the confirmation is a day old, sized for a model run per
  entry. At use, a recheck the application didn't turn
  on at use (no `at_use`) would only count as can't tell, so it follows the scheduled
  pass: the revision isn't marked "Not checked" while that confirmation is younger than
  the same day.
  For readers under a member binding, the hour above holds per binding and per worker:
  their still-correct verdicts at use are kept in the process, not stored (see "What a
  recheck runs with").

At use, a plain check left to its default that gets no slot or runs out of time on a
revision confirmed within the last hour doesn't mark it "Not checked": the
recent confirmation stands. The revision isn't confirmed again then.

A confirmation is a confirmation whoever made it: a person's (`cayu knowledge confirm`),
which refreshes no fingerprint, stands for a recheck exactly as the checks' own does, and
a source that changed since still brings the recheck back. If a plain check had already
seen a new fingerprint when the person confirmed, the confirmation still records the old
one, so the next plain check sees a change and the recheck runs once more (within
`recheck_floor` of the person's confirmation, it waits). Where a recheck stands, its
confirmation isn't rewritten: the time and the confirmer stay those of whoever really
confirmed it, the model or a person; when a fingerprint of an item outside the
recheck's kinds changed, the new fingerprints are written with that same time and
confirmer. A revision a check found wrong is never in that case: a correction a check
publishes starts the new revision unconfirmed, so its first use runs the recheck once. An
agent's verdict remembered in a session is tied to the
fingerprints the plain checks saw then, so a source that changes mid-session brings it
back too. The scheduled pass decides the same way, except that a check with a flag of its
own on the revision always reruns there, to see whether the cause is gone (an agent
recheck whose flag a person acknowledged included); a change report
(`recheck_knowledge_on_change`) runs every check, as below.

A plain check that is costly to run can be treated as a recheck with
`fresh_for=UNTIL_CHANGED`. An agent check can't be `EVERY_USE`, which would pay for a run
on every use and every pass; `KnowledgeChecks(fresh_for="every_use")` applies to the plain
checks only, and agent rechecks keep `UNTIL_CHANGED`.

A time window stays an option: `KnowledgeChecks(fresh_for=timedelta(...))` for every check
that doesn't set its own, plain and agent checks alike, or a check's own
`fresh_for=timedelta(...)`. A window means at most that long: a change runs every check
that watches it, so a check with a window that the checks that ran just saw an item it
watches (its `basis_kinds`) change runs in the same record, inside its window. Whichever
batch finds the change (the plain checks, a recheck, or a check that change woke), the
checks it wakes run until nothing new wakes, within the deadline. One with
no `basis_kinds` watches nothing and keeps its pure time window. With windows, one decision
covers the revision: it is fresh while every check that applies to it and has a window
was last renewed (see below) within the shortest of those windows. An `EVERY_USE` check runs
on every use on its own, fresh or not, and never makes the others run. A fresh revision
runs only its `EVERY_USE` checks (and its `UNTIL_CHANGED` checks, decided as above). When
it isn't fresh, every applicable check runs, except:

- one with an open flag of its own reasons on the revision, since the open flag is already
  shown. For a check whose flags on the revision are all acknowledged, the latest
  acknowledgement time counts as when it last found the revision correct and its ordinary
  freshness decides; when it then runs and finds the same evidence, the flag stays quiet
  and the check counts as having said "still correct";
- one that gave a verdict earlier in the same session, younger than that same window,
  unless an item it watches just changed, as above.
  That memory is per process, keyed by session, check and exact revision, holds the time
  of the verdict, and is bounded (`MAX_REMEMBERED_SESSION_VERDICTS`, oldest dropped
  first); so a long session rechecks once the window passes.

A confirmation, with the fingerprints the checks refreshed, is recorded only when the
revision wasn't fresh and every applicable check, `EVERY_USE` ones included, ran then and
found it still correct (or has a person's "still correct" on its reason, or is an
`UNTIL_CHANGED` check whose confirmation stands because nothing changed), and none said
wrong, couldn't tell or has an open flag on it. A recheck spared by the session's memory
or by a floor doesn't count, so the checks that ran never reset the time it
waits for. `EVERY_USE` means a check is never skipped, not that what it finds is dropped:
a revision only `EVERY_USE` checks apply to is confirmed when they all pass, so their
refreshed fingerprints are kept, and it still never counts as fresh for them. To spare a
busy entry a write on every use, such a revision (or one whose recheck stands) isn't
confirmed again within `CONFIRMATION_REWRITE_SECONDS` (60 s) of its last confirmation
unless a fingerprint changed; that never lets a check be skipped. Two checks that pass
but refresh the same basis item to different fingerprints disagree about the source: the
revision counts as can't tell (marked, silent or withheld), isn't confirmed, and a warning
names the two checks and the item's kind. So a cheap check with a short window can't keep
a revision fresh for a costlier one with a longer window that would now find it wrong:
both run whenever the shorter window has passed. An `EVERY_USE` check that finds the
revision wrong keeps it from being confirmed but doesn't make windowed checks run while
the revision is fresh, nor resets their window.

Each check also renews itself. A new confirmation is written only when every applicable
check ran and found the revision still correct in the same pass, or carries a person's
"still correct" for its reason, which counts as the check saying so; a check that stood
on unchanged fingerprints or was spared never makes one.
Otherwise each check that ran and found it still correct records only its own renewal, by
check id, kept apart from confirmations (`KnowledgeStore.record_check_renewals` and
`read_check_renewals`): a renewal is never a confirmation, so it never sets or moves one,
and `last_confirmed_at` and the model's "Last confirmed" come only from a real one. The
fingerprints every watching recheck judged move on the real confirmation, keeping its
time and confirmer; with none yet, they wait for one. A check with no renewal of its own
and no real confirmation counts as never run, so a recheck in that state always runs. A
plain check that saw a fingerprint a recheck
hasn't judged yet records no renewal, so it keeps reporting that change. A check's freshness counts from its own renewal or the
confirmation's time, whichever is later: windows, `recheck_floor`, the unwatched floor and
the plain floor alike. So a windowed check that ran while a recheck stood isn't due again
until its window passes or an item it watches changes. A check that didn't run never
renews itself through another's run, and a stored fingerprint moves only once every
applicable check that watches it judged the change in that record, whatever its
freshness: by running and finding it still correct, by standing on it, or through a
person's "still correct". A check with no `basis_kinds` watches every kind if it is an
`UNTIL_CHANGED` recheck and none otherwise. A check that was held by its floor, spared,
got no slot or is still running leaves the fingerprints it watches as they were, so the
change stays visible until it has judged it, and a stored fingerprint is never a change
some watching check didn't see (a change report naming it is then already current); a
held recheck on a scheduled pass counts as can't tell. A withheld change is always
visible and always due: a check with a window or on the plain floor that watches it and
didn't judge it (cut short by the deadline, can't tell, or spared while the change was
found in the background) is due on the next use or pass whatever its window or floor,
kept per store and scope in the process so it outlives the session, and the use that
withheld it doesn't show the entry as checked (a background run's use already showed it
as being rechecked). A recheck sees the unjudged change again by itself, within its own
floor. A check whose flag shows (an open flag of its own, or a kept wrong verdict with no
notice store) is never owed a change nor rerun for one, at use, in the background or on a
pass, and one that gets such a flag drops out of what is owed. At use one gate decides
it before any other: a check with an open flag of its own, or with no notice store a
wrong verdict kept within its spare, never enters a run (the first batch, the ones a
change wakes, the ones owed, the recheck group), its flag shows, and it blocks a
confirmation, a fresh window or not. A check with a flag of its own isn't rerun for it, so it never
holds a window open for the others. Renewals are kept for the checks only: they are in
no confirmation, API reply or CLI output. A renewal with nothing changed isn't
written again within an hour for a plain check on the default freshness, or
`CONFIRMATION_REWRITE_SECONDS` for an explicit `EVERY_USE`; a window or a recheck records
each run.

A confirmation dated a little ahead of this host's clock counts as now. `EVERY_USE` checks
keep no session memory.

### The check Cayu ships

`valid_until_check()` flags an entry once its `valid_until` has passed, with the reason
`valid_until_passed`, the title "Its valid-until date has passed" and the date as evidence.
It needs no basis and no application code, and applies only to entries whose
`valid_until` is at or before the runner's time, so it says nothing about the rest. It runs
on every use. Like any check it is registered by the application, itself or with
`knowledge_upkeep(app)` (`cayu.knowledge.upkeep`), which a project `cayu new` makes with the
`knowledge` capability calls where its app is built; nothing else runs it by default. The
router's `expiry` finding is about `expires_at`, retention, so this check's findings are
contradictions.

### A worked example

A support application keeps answers that name products, each resting on the product's
catalog row. Its check confirms each row still exists:

```python
from datetime import timedelta

from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    knowledge_check_producer,
    valid_until_check,
)
from cayu.knowledge.flag_maintenance import (
    KnowledgeFlagMaintenance,
    run_knowledge_flag_maintenance_worker,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence


async def product_rows_exist(subject):
    refreshed = []
    for item in subject.validity.basis:
        if item.kind != "catalog_row":
            continue
        try:
            row = await catalog.get(item.reference)  # the application's own client
        except CatalogUnavailable:
            return KnowledgeCheckVerdict.cannot_tell()
        if row is None:
            return KnowledgeCheckVerdict.wrong(
                "catalog_row_removed",
                KnowledgeContradictionEvidence(
                    source="product-catalog", summary=f"{item.reference} is no longer listed."
                ),
                title="Names a product the catalog no longer lists",
            )
        refreshed.append(
            KnowledgeBasisRefresh(
                kind=item.kind, reference=item.reference, fingerprint=row.updated_at
            )
        )
    return KnowledgeCheckVerdict.still_correct(refreshed)


checks = KnowledgeChecks(
    [
        KnowledgeCheck(
            id="catalog-rows",
            reasons={"catalog_row_removed"},
            run=product_rows_exist,
            basis_kinds={"catalog_row"},
        ),
        valid_until_check(),
    ],
    fresh_for=timedelta(hours=6),
)
app = CayuApp(..., knowledge_store=store, notice_store=notices, knowledge_checks=checks)

# A worker entrypoint, as with any flag producer:
maintenance = KnowledgeFlagMaintenance(
    store,
    notices,
    writer=app,
    namespace="support",
    access_scope=scope,
    producers=[
        knowledge_check_producer(
            checks, store, notices, namespace="support", access_scope=scope
        )
    ],
)
await run_knowledge_flag_maintenance_worker(maintenance, stop, interval_seconds=3600)
```

When a product is retired, the next answer that would show the entry first checks the
row, flags the revision "Names a product the catalog no longer lists", and the model reads
"May be out of date" with the evidence; the inbox has the same flag for a person to
confirm or edit. The hourly pass catches entries nobody has used, and resolves the flag
once the entry is edited or the product is back. The example sets a six-hour window, so a
confirmed row isn't looked up again for six hours; without `fresh_for` the check would
run on every use and every pass, as a plain check does by default.

### When a source changes

The application often knows the moment a source changes: this month's price list is
replaced by next month's, a file in a repository changes in a push, a supplier's feed
sends an update. It says so with `recheck_knowledge_on_change` (`cayu.knowledge.on_change`),
naming the source as a basis item names it, by kind and reference, and optionally with the
source's new fingerprint:

```python
from cayu.knowledge.on_change import recheck_knowledge_on_change


async def price_list_replaced(event):  # the application's upload handler
    report = await recheck_knowledge_on_change(
        app.knowledge_checks,
        store,
        app,  # raises the flags, so the human-attention handoff hears of them
        kind="price_list",
        reference=event.list_name,  # "prices/2026-12"
        fingerprint=event.etag,
        access_scope=scope,
        namespace="pricing",
        deadline_seconds=20,  # within the handler's own timeout
    )
    if not report.complete:
        await later(report.resume_after)  # go on with after=report.resume_after
```

Only current, active revisions whose basis has an item with that kind and reference are
looked at, within the access scope, and `namespace` and `labels` when given; the others
aren't read or checked. The stores find them with a list filter
(`KnowledgeListQuery(basis_kind=..., basis_reference=...)`), the same on all three, with no
schema change: the list walks the entries in its namespace and status in order and looks
up each one's basis by its key. Each found revision runs every registered check that
applies to it, at once: freshness windows, a confirmation from a moment ago and this
session's verdicts don't spare it, since the application has just said the source
changed. The verdicts do what they do elsewhere: still correct records a confirmation, a
wrong verdict raises a flag on that revision, and can't tell is counted. A person's
"still correct" on the same finding stays quiet and counts as the check saying so, while
different evidence opens a new occurrence and keeps the acknowledged one with its text. An open flag raised earlier stays until a scheduled pass that finds the cause gone
resolves it, or a person settles it.

With `fingerprint`, a revision whose recorded fingerprint for that item already equals it
is current and isn't checked, and a confirmation records it, so reporting the same change
twice checks nothing the first report confirmed. A fingerprint a check refreshes itself
wins over the reported one.

It is bounded the way a scheduled pass is. Its checks take the scheduled share of the
registry's slots (half of `max_concurrency`, at least one), so checks at use keep the rest,
and it works on as many entries at once as that share. `deadline_seconds` has no default,
because only the caller knows how long it may wait: no entry is started after it, slot
waits are cut at it, and a run takes at most the deadline plus one check timeout, beyond
store calls in flight. Entries are read one page at a time, so a source with many
entries resting on it costs memory for one page.

The returned `KnowledgeChangeRecheck` says what happened: `resting`, how many entries rest
on the source within the scope from where it started; of those it reached, `confirmed`,
`flagged` and `cannot_tell` (together `checked`), `already_current`, `skipped` (exempt, or
no check applies) and `replaced` (edited, archived or removed after it was found, so
neither flagged nor confirmed: an edit starts unconfirmed, and checks at use judge it);
and `not_reached`, the entries it didn't start before the deadline. Then `complete` is
false and `resume_after` is a list cursor after the last entry started; pass it back as
`after` to go on. With no check registered it reads nothing and returns
`checks_registered=False`.

A report while a check at use or a scheduled pass runs on the same revision runs the
checks again beside it: a flag is keyed by revision and reason, and a confirmation never
moves back in time, so both writes are the ones either would make alone, and the last
stands. Two reports of the same source at once do the same work twice within the same
share of slots. An entry that couldn't be told, or wasn't reached, keeps its last
confirmation. With the default freshness the plain checks at use compare the source
again on the next use, and an agent's recheck runs once they see it changed; with a
`fresh_for` window, checks at use may count it fresh until the window passes, so report
the change again, or keep the window short for sources that change without notice.

The same runs through `POST /api/knowledge/changed` with `{"kind": "...", "reference":
"...", "fingerprint"?: "...", "namespace"?: "...", "deadline_seconds": N, "after"?:
"..."}`, which uses the application's registered checks within the server's knowledge
scope, namespace and labels, raises flags through the app, needs full access, and answers
the report; and from the command line:

```bash
# A push changed a file: recheck what rests on it, on a running agent.
cayu knowledge changed file docs/returns.md --fingerprint 3f2a91c --deadline-seconds 20 \
  --application my-agent
# The same on a local store, with the application's checks.
cayu knowledge changed price_list prices/2026-12 --deadline-seconds 60 \
  --sqlite app.db --checks my_agent.knowledge:checks
```

### Rechecks run by an agent

Some facts a function can't settle: someone has to read the file again, query the system
and judge. `agent_knowledge_check(...)` (`cayu.knowledge.agent_checks`) builds a
`KnowledgeCheck` whose verdict comes from a run of one of the application's registered
agents. Here a note about a function rests on a repository file, and an agent with a
tool that reads files rechecks it:

```python
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.knowledge.agent_checks import agent_knowledge_check

app.register_agent(AgentSpec(name="note-rechecker", model=...), tools=[ReadFile()])
app.knowledge_checks.register(
    agent_knowledge_check(
        id="function-notes",
        reason="function_changed",
        app=app,
        agent_name="note-rechecker",
        budget="knowledge-rechecks",
        cap=BudgetLimit.usd(
            "0.20",
            reservation=BudgetReservation(max_input_tokens=50_000, max_output_tokens=4_000),
        ),
        timeout_seconds=60,
        basis_kinds={"file"},
    )
)
# Optional: a hard ceiling on all rechecks together, reserved before each model step.
app.budget_policy = BudgetPolicy(
    limits=(
        BudgetLimit.usd(
            5,
            scope="causal",
            key="knowledge-rechecks",
            reservation=BudgetReservation(max_input_tokens=50_000, max_output_tokens=4_000),
        ),
    )
)
```

The entry might say "`parse_order()` in `example/orders.py` rejects an order without a
customer id", resting on `file` `example/orders.py`. The agent is given the entry's text,
each basis item with its kind, reference, last recorded fingerprint and when it was
observed, and an instruction to look again with its own tools rather than from memory
(`instructions=` replaces it). It answers in a fixed structure (`AGENT_RECHECK_OUTPUT`,
structured output through the runtime's own tool): `still_correct`, `wrong` or
`cannot_tell`, with a reason and the evidence it found.

What the answer does, through the same verdicts as any check:

- `wrong` raises a flag for the check's `reason` on that exact revision, its text
  "Contradicted by <agent>: <reason> <evidence>", cut to the evidence limit;
- `still_correct` confirms the revision. The agent's answer is a model's claim, so it
  never supplies fingerprints: the confirmation keeps the ones recorded, unless the
  application passes `read_fingerprints`, its own function that reads them
  (`KnowledgeBasisRefresh`, as a plain check returns);
- `cannot_tell`, and a run that is refused, fails, times out, pauses or gives no answer,
  count as can't tell, logged with the recheck's session id and why it ended.

A `wrong` answer may also give the corrected entry (`corrected_text`) and the sources it
rests on (`corrected_basis`, by kind and reference). The model writes it in a session
tainted by the entry's text, which anyone who can write an entry can put instructions
in, and outside any tool, so no `TaintAwareToolPolicy` sees it: it is only ever proposed
for review, whatever `KnowledgeChecks(wrong=...)` and the application's rule for new
knowledge say. `agent_knowledge_check(correct_directly=True)` lets the registry's
setting and that rule apply to it as to any check's correction, with the rule asked as
for a note the model writes itself. The proposal or revision records the recheck
session. The model never supplies fingerprints, so its basis items have none, and a
correction it gives again for its own revision always goes to review. The text is bound
as a model's own note is (`MAX_AGENT_CORRECTION_TEXT_BYTES`: the `remember_knowledge`
default, within the bound on one entry's text) and the basis as any entry's; a
correction past those is dropped, logged, and the flag stands.

Cost. Each recheck is a session of its own, run with `run_to_completion` and the
`knowledge_recheck` metadata (check, entry, revision, trigger), so `cayu session list`,
`show`, `usage` and `events` read it. A scheduled pass has no session to charge, so the
application names the causal budget its rechecks are charged to (`budget`): the session
takes it as its `causal_budget_id`, `get_causal_budget_cost` sums them, and the
application's `BudgetPolicy` limits with `scope="causal"` and that key apply, with their
reservations. A pass's caller may name another budget, with limits of its own, for the
rechecks that pass starts: `KnowledgeFlagMaintenance.run(rechecks=KnowledgeRecheckCharge(
causal_budget_id, budget_limits=...))`. Those limits have `scope="causal"` and that budget
as their key, as the limits a session's subagents inherit do; the application's limits on
that budget apply too, and rechecks on the other triggers are charged as before. `cap` is
optional. Without it a recheck's spend is bounded only by those limits and whatever else
limits the application; with it, by a priced, session-scoped
`BudgetLimit` with `action="interrupt"` and a `reservation`, the most tokens one model
step may use. It is a hard cap, built as a fork controller's per-fork cap is
(`reserved_session_cap`, with a ledger identity of that one recheck session): before
each model step, compaction or auxiliary call is sent, its reservation is taken in the
budget ledger against the cap, and the step is refused when that would pass it. The
request is held inside the reservation as a capped fork's is: its output capped at
`max_output_tokens`, and refused when its size could pass `max_input_tokens` or can't be
bounded (files, provider-hosted tools). So the step in flight never takes a recheck past
its cap. A recheck stopped by it counts as can't tell; its session shows
`budget.reservation_failed` and ends interrupted with `limit="estimated_cost"`, and the
log names the session and the limit. The run, with its cap if it has one, is held by the application
(`app.knowledge_recheck_caps`) from before the run starts until it has ended; a session
marked as a recheck that this process didn't start, as after a restart, is refused
before any model step.

A cap can be priced from prices that change, such as a Cayu Gateway's catalog, with
`cap_pricing`: an async function returning the `PriceBook` the cap is checked, reserved
and settled with, as a fork controller's `cap_pricing` is. For the Gateway pass
`cap_pricing=gateway_fork_cap_pricing([GatewayPrices(provider)])` (from
`cayu.fork_controllers` and `cayu.providers`), which reads the catalog at most once per
`refresh_after_s` and adds its prices to the bundled book. It is asked before each model
step, compaction or auxiliary call of the recheck. The cap's ledger identity doesn't
depend on its book, so a refreshed catalog keeps what the run has reserved. The
catalog's lookup waits out a `Retry-After` and doesn't retry a final failure such as
HTTP 403; when the function fails, the step is refused and the recheck counts as can't
tell. The wait counts against the check's `timeout_seconds` and the run's
`max_elapsed_seconds`.

How long. `timeout_seconds` is required too, at most `MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS`,
the registry's bound for one check; the agent's own run limits (`max_steps`, `limits`)
apply inside it. When it runs out, or the pass running it is stopped, the run is
interrupted as a subagent's is when its parent is, and the runtime settles any
reservation the step in flight held; the check's slot comes back once that has
finished, within `SUBAGENT_CANCEL_CLEANUP_TIMEOUT_S`.

At use. An agent check starts no run at use unless the application says so on the check
and says who pays, since who should pay for a recheck at use is the application's call:

- `at_use="budget"` charges the named `budget`, as on the other triggers;
- `at_use="session"` charges the session the entry is about to be shown to, as its
  subagents are charged: the recheck takes that session's causal budget as its own and
  inherits its run's limits with `scope="causal"` on it; the application's causal limits
  on that budget apply, reservations included. The runtime binds the reading session
  (`KnowledgeReader`, `current_knowledge_reader()`) while tools run and context is built.
  With no reading session bound, or with too little left in its budget for a step's
  reservation, the recheck is can't tell and the tool call or recall goes on.

Either way `cap`, when given, bounds each recheck.
With `at_use` unset the check starts no run at use,
spends nothing and counts as can't tell: the revision shows as "Not checked" (or as
`unchecked` says) until a scheduled pass or a change confirms it, and then as usual
while the confirmation stands (see the section on how long "still correct" lasts).

How often. An agent check's `fresh_for` defaults to `UNTIL_CHANGED`: it runs when the
revision isn't confirmed, or when the plain checks that apply to it, which run first,
don't show the file unchanged, and not within `recheck_floor` of its last confirmation. Give the revision a
plain check that reads the file's digest and returns it as `refreshed`, with
`read_fingerprints` giving the same digest so a recheck records it, and a recheck is paid
for only after the file changed. A `timedelta` gives it a time window instead;
`"every_use"` is refused.

The model waits for the verdict. A result waits at most the registry's
`deadline_seconds` (`DEFAULT_KNOWLEDGE_CHECK_DEADLINE_SECONDS`, two seconds) for all its
checks, sized for functions; a model run rarely fits. `at_use_wait_seconds` on the check
replaces it for that check, at most `MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS`, which is
`MAX_KNOWLEDGE_CHECK_TIMEOUT_SECONDS`, the most one check may run: a longer wait could only
be spent waiting for a slot. Inside it, the run stops at `timeout_seconds`. A tool timeout
the application sets (`tool_timeout_seconds`) still bounds a knowledge tool's whole call,
so keep the wait under it.

Slots. A check with its own wait at use takes its slot from the scheduled share (half the
registry's `max_concurrency`) first, as scheduled work does, then a shared one, and it
takes none of the result's own turns (the per-result bound on checks waiting for or
holding a slot), so agent rechecks hold neither the slots nor the turns plain checks at
use need. When that share is full, a recheck waits for a slot only within its own wait,
holding nothing, and is then can't tell, unstarted. How many wait is bounded by the
revisions one result checks (`MAX_KNOWLEDGE_CHECKS_PER_USE`).

Many readers of one revision. Callers in one process that would start the same run at
once wait for one. "The same run" is everything the run is given and runs with: the agent,
the budget charged and the limits it inherits, the prompt (the entry's id, revision, kind,
namespace, text and what it rests on) and the labels its knowledge is pinned to. The
sharing key is a digest of that same material, the request but for its session id and
the metadata recording it, so entries with the same id in two stores or two
organizations, or readers charged to different budgets, never share a run.
A run started at use doesn't carry the agent knowledge scopes of the work that started
it: its knowledge reads are narrowed by the recheck agent's own scope, as on a scheduled
pass, so callers whose agents read less share one run and get its verdict. It still runs
inside that work's session labels and member binding (see "What a recheck runs with"), as
it always has. The key holds the binding, by digest, so callers under different bindings,
or one under a binding and one not, never share a run; with no `pinned_label_keys` it also
holds the labels the bound work runs as, which the run then takes as its own. Otherwise
the key holds nothing of the caller's session labels: callers whose labels differ can
share one run, which reads inside the labels of the caller that started it. The checks'
own memory of runs (in flight, held after a run that couldn't tell, a wrong verdict kept without a notice store)
is kept apart the same way as the runs.
So is a still-correct verdict at use under a member binding, which is kept only in that
memory (see "What a recheck runs with").
What the run could read is recorded with its evidence (see "Who sees the evidence");
each caller records the verdict through its own
reader, into its own store and notice store.
A still-correct verdict at use under a member binding is the exception: it is not
recorded in the store, only kept for that binding.
With `at_use="session"`, sharing is among
readers on one causal budget (a session and its subagents); the run's metadata names the
session that started it (`reading_session_id`). A shared run is one recheck, with one
`timeout_seconds` from its own start: a caller that joins late gets what is left of it,
and when it runs out every caller gets can't tell. When every caller has stopped
waiting, the run is interrupted; one caller leaving never stops a run others wait for.
Register an agent check in the same registry as the checks that run at use: a revision
is confirmed only when every check that applies to it passes.

No loops. A recheck run's own tools run inside it (`current_knowledge_recheck()` gives
its session id), and an agent check reached there counts as can't tell without starting
a run, so rechecks never nest. Plain checks still run at use inside a recheck.
The runtime also marks the reading session as a recheck (`KnowledgeReader.rechecking`,
from its `knowledge_recheck` metadata) while its tools run and its context is built, so
knowledge its tools or automatic recall show starts no recheck there either.

Tools and pauses. Give the recheck agent tools that read and need no approval or answer.
A run that pauses anyway is closed (`close_session`), so nobody is asked, and counts as
can't tell; one stopped by a limit is left as it ended.

What a recheck runs with. The entry's text is input anyone who can write an entry
controls, and it can carry instructions, so a recheck runs as a session of the entry's
own labels would, never wider:

- Labels. The session carries the entry's value for each key knowledge is pinned to by
  session: the app's `knowledge_access_scope.session_label_keys`, plus
  `pinned_label_keys=` for a store the app's tools hold themselves. The runtime pins its
  knowledge tools, recall and writes to them, as for any session with those labels, so a
  recheck of one organization's entry reads only that organization's knowledge. An entry
  without one of those labels isn't rechecked: it counts as can't tell, logged.
- Taint. The session starts tainted with `KNOWLEDGE_RECHECK_TAINT_LABEL`, so a
  `TaintAwareToolPolicy` can deny protected tools in it, or require approval, which
  closes the run.
- Tools, policy and knowledge scope: the agent's own registration, as for any run of
  that agent. Nothing comes from the scheduled pass: the access scope its producer reads
  with is used only to read and confirm entries, not handed to the run.
- Caller. At use the run keeps the member binding of the work that started it, so it is
  admitted under it, its reads of knowledge and other resources are bounded by that
  member's grant, and the recheck session is that member's. Under a binding, a store
  scope that pins a session label the run doesn't carry is refused. Unbound, its
  knowledge reads stay pinned to the session labels of that work, as before. It doesn't
  take that work's agents' knowledge scopes.
  At use, a still-correct verdict from a run under a binding read only what that member
  may read, so the store records that use as if no agent's recheck had judged the
  revision: no confirmation, renewal or moved fingerprint rests on it, and since such a
  use never writes the confirmation every check agrees on, other readers may pay a run
  it would have spared. The member's use is shown the revision as checked. The process
  keeps instead, for that binding (with the labels its work runs as), store, access
  scope and revision, a shadow of the record: what the store would hold had the whole
  use been recorded, written by the same rules onto what the use decided with, and
  refused where the store would refuse that reader the write. That
  binding's later uses decide with the stored record merged with its shadow as a store
  merges writes: each check's later renewal, each item of the basis as it was last
  observed, and the later confirmation time. So its member sees and pays exactly what an
  unbound reader would had that record been stored, on every freshness, window and
  floor. Its plain floor and the changes it owes are kept for it alone too, and an owed
  change its uses settled stays owed for every other reader, which sees and pays as if
  those uses had never happened. Nothing durable backs the shadow, so it lapses a day
  (`_UNWATCHED_FLOOR_SCHEDULED`, the ceiling a session's remembered verdict has) after
  an agent's recheck last judged the revision in it, and is bounded as the hold after a
  recheck that couldn't tell is (`MAX_REMEMBERED_SESSION_VERDICTS`). Each worker, and
  each restart, keeps its own, so each pays for its own first run per binding. A
  reader whose store and scope can't be told apart (`_reader_identity`) keeps nothing
  and reruns on each use, as it shares no run; nothing of its agent rechecks is stored
  for others either. The scheduled pass, and
  `recheck_knowledge_on_change` even when application code calls it inside bound work,
  still store a still-correct verdict for every reader. A verdict of wrong from a bound
  run raises its flag for every reader, as any check's does, and with
  `ask_on_cannot_tell` a bound run that couldn't tell asks a person for every reader.
- Environment and files: the agent's default environment, as for any new run of it; the
  session's artifacts are its own.
- The prompt hands over the entry and its basis between markers as data to check, not
  instructions.

What it returns reaches the entry's readers as flag text, so give the recheck agent
read-only tools and a knowledge scope (`register_agent(..., knowledge_scope=...)`) no
wider than the agents that read those entries: within the entry's own labels it can
quote whatever it can read.

Who sees the evidence. A wrong answer records its audience: each knowledge scope the
run's knowledge operations were made with, as each store narrowed them (agent scopes,
pinned labels, digests of a member binding's predicates), on its flag. A correction it
proposes records the same scopes in its own metadata, which whoever can read the proposal
reads, so without the digests: a run under a member binding records the audience of what
can't be told there, and a model under a binding is never given a proposed correction in
place of the revision. At use, a model is given a flag's text, and a proposed correction
in place of the revision, only when its own knowledge scope, narrowed as its reads are,
covers every one of those scopes field by field: each namespace, visibility, status and
source the run could read is one the model can read, every label it is held to held the
run too, every resource predicate it is held to held the run too (compared by digest),
and expired entries only if it reads them. Otherwise the model is told that the revision
is flagged, with the flag's title and reason, and a revision with a proposed correction
is withheld rather than shown in the correction's words.
The flag, and a confirmation from a run under no binding, are the same for every reader,
whatever its binding: they belong to the store. A still-correct verdict at use from a run
under a binding is kept for that binding alone (see "What a recheck runs with").
Runs, and the checks' memory of them, are shared only under one member binding
(or none).
Only a model that reads all knowledge is
given the text when the audience was recorded as what can't be told (the run started
other sessions, or it is too large to keep) or the flag's text has changed since its
audience was recorded; a model whose own scope can't be worked out in time gets the title
only. A flag raised before audiences were recorded shows its text as before, unless an
agent's recheck owns its reason in the checks bound where it is shown; a tool or recall
with no checks bound shows such a flag as before.
What is not withheld: people who see flags through the server, the inbox or the CLI see
the evidence as before; a model whose scope admits pending entries can read the proposal
entry's text, and people who read the proposal see the evidence in its metadata; the
recheck session's own events hold what it read; and a correction applied directly
(`correct_directly=True`) is written with the recheck agent's access and is seen by every
reader of the entry, so give that agent an access you are comfortable publishing from.
Only knowledge reads are recorded: evidence from files, HTTP or other tools is not
bounded.

What can happen meanwhile:

- The entry is replaced while the agent runs: the confirmation is for the revision that
  was checked, so it isn't recorded, and a flag on that revision settles as any flag on a
  replaced revision does.
- At use, the reading session stops waiting (its tool call or step is cancelled, it is
  paused or ends): the run goes on while another reader waits for it, and is interrupted
  when none does, with the step in flight settled and the reservation released.
- Two passes over the same namespace recheck the same revision at once: in one process
  they wait for one run; in two, each run is capped, and the writes are the same
  idempotent ones as any check's.
- The process dies mid-recheck: the session is left running with no owner.
  `reconcile_orphaned_sessions`, which `cayu serve` and `cayu worker` run on a schedule,
  ends it as interrupted without calling the model again; the pass died with it and
  counted nothing. A reservation its step held is settled as for any session that dies
  mid-step: a step sent without usage stays charged at its reservation, so the cap and
  the budget charged are never passed. Nothing waits for its verdict any more, so the
  session can't be resumed to run again, capped or not.

### Where more would attach

Pausing a session on a flag
would read the flags `knowledge_use_notes` gathers. Command-line access would read
`KnowledgeChecks` and the flags as `cayu knowledge flags` does. Blocking checks run on
threads Cayu manages would wrap a sync function in an async one that runs it within the
registry's slots, keeping a thread that outlives its timeout counted until it ends.

## Flagging knowledge when work that relied on it is rejected

An entry used in work a person then rejected is probably wrong. Cayu records which exact
revisions each session was shown, and how, on its `knowledge.lookup` events
([below](#what-the-model-was-shown)). The
application says when a piece of work was rejected or corrected, and decides how many
separate outcomes flag a revision (`cayu.knowledge.outcomes`). Nothing is inferred: with
no outcome reported, nothing here runs and nothing is read.

A pricing assistant keeps guidance such as "offer returning customers a 10% discount",
and reviewers sometimes override its recommendation. One override proves little, so the
application flags the guidance once reviewers overrode recommendations that used it on
two different orders:

```python
from cayu.knowledge.outcomes import RejectedWorkFlags, report_knowledge_outcome

overrides = RejectedWorkFlags(
    knowledge_store,
    app.session_store,
    app.notice_store,
    outcomes=2,  # the application's number; Cayu has none
    namespace="pricing",
    access_scope=scope,
    kinds={"overridden"},
    reason="overridden",
    writer=app,
)

# When a reviewer overrides the recommendation for an order:
outcome = await report_knowledge_outcome(
    app,
    session_id=recommendation.session_id,  # the session that did the work
    key=f"order-{order.id}",               # what makes it one separate outcome
    kind="overridden",
    evidence="The reviewer removed the discount.",
)
await overrides.flag(outcome.refs)
```

`report_knowledge_outcome` records the outcome as a `custom.cayu.knowledge.outcome`
event on the session that did the work, so it needs no storage of its own and goes when
the session's events go. It counts against every revision the session was shown as text
or a preview, or against `refs=[KnowledgeRevisionRef(...)]` when the application knows which
entries the work relied on. Reports with the same `key` are one outcome: two rejections
of the same order count once, rejections of two orders count twice. `kind` is a code of
the application's (`rejected` by default), so rules can count different outcomes:
a review application can flag a suppression note on the first confirmed finding that
contradicts it with a second rule, `outcomes=1, kinds={"contradicted"},
reason="contradicted"`, and report the finding with `refs` naming the note. `evidence` is
shown on the flag, to people and to the model, so it should say what happened without
copying private content.

`RejectedWorkFlags` flags a revision once `outcomes` separate outcomes of its `kinds`
(every kind by default) count against it, through the [flag record](#knowledge-flags),
for its `reason` (`rejected_work` by default; each rule needs its own), with the outcomes
as the flag's text, newest first. It flags only a revision that is current, active and in
its namespace; a new revision starts with no outcomes. `flag(refs)` raises the flags due
on those revisions at once. `overrides.producer()` is the same rule as a producer for
[the maintenance pass](#keeping-flags-in-step-with-checks), which counts outcomes reported
anywhere (the route and the CLI below raise no flag themselves), and resolves the rule's
flags once their revision is edited or retired. Each count reads the retained outcome
events, so its cost grows with the outcomes reported, not with knowledge use.

Confirming the flag "still correct" keeps the outcomes counted so far from raising it
again on that revision. Outcomes reported after the confirmation are added to its text,
and once they alone reach `outcomes`, the flag opens again as a new inbox item: the
person answered the evidence they saw, and the same amount of new evidence asks again.
Opening it again is conditional on the confirmed occurrence the rule read
(`raise_knowledge_flag(..., reopen=N)`), so two reports or passes deciding at once open
one new item.

`RejectedWorkFlags(..., within=timedelta(days=7))` counts only outcomes that fall inside
one span of that length, wherever in their history it lies (a rolling window, read from
the outcomes' own `reported_at`, never the clock), so the number reached over a longer
time is not due. There is no default; with `within=None` every retained outcome counts.
The flag's text lists the outcomes from the start of the newest window that reached the
number, and every one after it, newest first; older ones are left out. After a
confirmation, only outcomes reported after it count, and they too must fall inside one
window to open the flag again. A window that was reached stays reached while its outcomes
are retained, so time passing alone resolves no flag; the pass settles flags as before.
Since Cayu's own signals are dated at the signal, turning one on over a long history
flags only where the old signals themselves came close enough together.

Two reports at once both record before they count, so the later count sees both. A
report naming a session that showed no knowledge records an outcome that counts against
nothing. A lookup recorded before lookups carried revisions names no revision, so such a
session needs `refs`. Cayu counts its own signals (a denied tool approval, a failed eval)
only when the application turns them on ([below](#counting-cayus-own-signals)).

```bash
cayu knowledge outcomes report --session SESSION_ID --key order-1042 --kind overridden \
  --evidence "The reviewer removed the discount."
cayu knowledge outcomes report --session SESSION_ID --key finding-7 --kind contradicted \
  --entry rounding-note@3
cayu knowledge outcomes list discount-guidance            # every outcome on the entry
cayu knowledge outcomes list discount-guidance --revision 2 --json
```

`outcomes report` goes through the running agent (`--server-url`, `--application NAME`)
and needs full access; `outcomes list` reads a local store (`--sqlite`, `--postgres`, or
the project's store) or the agent.

### Counting Cayu's own signals

An application can have Cayu record an outcome from two signals of its own, so it doesn't
report them itself. Each is off until the application turns it on:

```python
from cayu.knowledge.outcome_signals import KnowledgeOutcomeSignals

app = CayuApp(
    ...,
    knowledge_outcome_signals=KnowledgeOutcomeSignals(
        denied_approvals=True,  # a tool approval a person denied
        failed_evals=True,      # a failed evaluation of the session's work
    ),
)
```

Each signal is recorded as the same `custom.cayu.knowledge.outcome` event an application
report writes and counted by the application's `RejectedWorkFlags` like any other, so the
application still sets the number (`outcomes`). Its `reported_at` is when the signal
happened, not when it was recorded, so a confirmation a person made after a signal is not
opened again by it, however late it is recorded. The kinds are `approval_denied` and
`eval_failed`: a rule with `kinds=None` counts them beside the application's own reports,
and a rule of their own (`kinds={"approval_denied"}`, `reason="approval_denied"`) counts
them apart. The outcome's `signal` says which one it was, with the denial event's public
reference to the call (`tool_call_id`) or the failed eval result's revision
(`cayu knowledge outcomes list ENTRY_ID --json`). A signal in an eval trial session, or a
session created under one, records nothing, and neither does one with no knowledge shown.
Trial sessions are recognised by a mark on the session, so trial sessions stored before
that mark existed are not, and their operators' denials count when the signal is turned on.

What counts:

- A tool approval a person denied, read from its `tool.call.approval_denied` event. With
  `denied_approvals` on, the app registers an event watcher
  (`cayu.knowledge-outcomes.denied-approvals`) that runs wherever its watchers run
  (`cayu serve`, or `serve_event_watchers` in a worker), so a denial counts whichever path
  published it. The outcome counts what the session was shown since the later of two
  points, by event sequence, never time: the session's newest decision (an approved or
  denied call, a person's or not) before this approval was requested, and its newest
  denial before this one. So of calls asked about in one round, a denial counts what was
  shown before the round whatever was decided first on the others, a second denial in
  the round counts nothing again, and a decision in an earlier round ends the window.
  With the request no longer stored, the window starts at the newest decision before the
  denial. A denial with nothing shown in its window records nothing, as a failed eval
  with nothing new does. A subagent's approval and lookups are its own child session's,
  so its denial counts only what the subagent was shown, and its parent's decisions
  don't enter it. Finding the window reads the requests of the denial's model step back
  to its own, then the newest decision before that request and the newest denial before
  this one, one row each, then the lookups in the window.
- A stored evaluation of the session's own work whose status is `failed`: saving a
  captured evaluation, launching a rerun from it (the captured result, not the rerun's
  trials) or scoring the session into a suite.

Turning `denied_approvals` on counts the person's denials the store still holds, not
only later ones, each at its own time and once, so entries can be flagged on the first
maintenance pass after it is turned on. Turning it off and on again counts them the same.
With an in-memory watcher store every restart reads the retained denials again: nothing
counts twice, but it costs a pass over them, so use a durable watcher store where there is
history (`open_application_stores` builds one beside the sessions).

What doesn't:

- An approval that expired (`expired: true`), one the runtime denied on its own (a system
  actor), and an approved one. Closing a session with an approval still waiting denies
  nothing, so it records nothing.
- An evaluation whose status is `passed`, `unavailable` or `error` (it couldn't judge the
  work), a preview, which stores nothing, and the trials of an eval run, which run in
  sessions of their own built for the test, often many times over.

Outcomes are counted per session. A denied tool call that had nothing to do with
knowledge still counts against what the model was shown in its window, and a failed
eval that tested something else against everything since the previous one. That is why
both signals are off by default, and why the application's `outcomes` matters.

What makes two signals the same:

- Denials: the session and the approval. A replayed denial, a watcher that delivers it
  again and a second worker find it recorded and record nothing more. Several denials in
  one session are several outcomes, so one session where a person refuses a call the
  model keeps proposing can reach the number alone. Keep `outcomes` above what one
  session can plausibly produce, or count `approval_denied` in a rule of its own.
- Failed evals: the work evaluated, which is the session up to its newest knowledge
  lookup before the result was stored. Saving, editing and saving again, launching or
  scoring an evaluation of the same work, or a second suite failing it, is one outcome.
  It counts only what the session was shown since its previous failed eval, so once the
  session has been shown more knowledge, a new failed evaluation counts that and
  nothing before it. A session evaluated again after a run that showed nothing new adds
  nothing. A later evaluation that passes leaves an earlier outcome as it is.

An application that already reports a rejection itself, say a denial, counts it twice
under a `kinds=None` rule once the signal is on, since the two reports have different
keys. Give each kind a rule of its own, or stop reporting what the signal now records. A
failed evaluation is recorded by the request that saved it; if recording fails, the
request still succeeds, the failure is logged, and a retry or replay records it.

### What the model was shown

A `knowledge.lookup` event keeps two records apart. `entry_ids` (with `revisions`) is what
a search returned; knowledge lookup counts, the [unused-knowledge
producer](#keeping-flags-in-step-with-checks) and Cloud usage reports count it, and their
numbers mean what they always have. `shown_ids`, `shown_revisions` and `shown_as` name the
exact revisions put in front of the model, one `shown_as` for each:

| Path | Returned (`entry_ids`) | Shown |
| --- | --- | --- |
| `search_knowledge` | every hit | each hit as `preview`, less what a check withheld |
| `read_knowledge` | nothing | the revision it read, current or older, as `text` |
| `list_knowledge` | nothing | each entry listed, with a preview of its text, as `preview` |
| `find_knowledge` | nothing | each kept entry it matched, by title only, as `listed` |
| automatic recall's searches | every candidate | nothing |
| automatic recall's admission (base, delta or re-anchor) | nothing | focused items as `text`, offered items as `preview` |

Automatic recall records what it admitted when its admission is recorded
(`memory.recall.admitted`), so candidates it left silent, and an admission that
context selection then removed, show nothing. An entry withheld because a check couldn't
vouch for it (`unchecked="withhold"`), or because a check found it wrong, was not shown, on
any path. When a correction a check proposed is shown in its place
([`wrong="propose"`](#what-a-verdict-does)), that proposal's revision is recorded as shown
instead, as the path shows it; `find_knowledge` shows the correction's text too, so there
it is a `preview`, not `listed`. A result the runtime omitted for secret redaction records
no lookup. Reading or listing an entry adds nothing to
its lookup count, since nothing was searched.

An outcome counts what was shown as `text` or `preview` (`KNOWLEDGE_RELIED_ON`): what the
model read, what a search or a listing answered with, what recall admitted. A
`find_knowledge` comparison puts only titles in front of the model, which it may have
passed over, so it counts only when the application asks: `report_knowledge_outcome(..., shown={"text", "preview",
"listed"})`, `--shown text --shown preview --shown listed`, or
`knowledge_shown_in_session(session_store, session_id, shown=...)` to read what a session
was shown. A lookup without `shown_ids` (recorded before lookups said what they showed, or
by an application tool that calls `record_knowledge_lookup` without `shown=`) counts each
revision it returned as shown as a `preview`, as it always has. An application tool that
shows knowledge records it with `record_knowledge_lookup(namespace, returned_ids,
revisions=..., shown=[KnowledgeShown(entry_id, revision, "text")])`.

A lookup also names the store it read, as `store_id`: the identity the store keeps in its
database (`await store.read_store_identity()`, 32 hex digits). Another process that opens
the same database reads the same identity, and the knowledge store and session store
over one database share it; an in-memory store has one of its own for as
long as it lives. So the same entry and revision in two stores are told apart, and a
reader can check that the store in front of it is the one a revision came from. Cayu's
knowledge tools and automatic recall name their store; an application tool passes
`store=` the store it read (`record_knowledge_lookup(..., store=ctx.knowledge_store)`).
A lookup without `store_id` read a store that has no identity (a custom store that doesn't
implement `read_store_identity`), or was recorded before lookups named their store.

A session's lookups name everything it was shown only if every tool that read the store
recorded what it showed. A tool that does takes the store with
`ctx.reported_knowledge_store()`, as Cayu's knowledge tools do (`remember_knowledge` and
`flag_knowledge`, `revise_knowledge` and `retire_knowledge` read kept revisions only to
write and show none of their text). When a
tool takes `ctx.knowledge_store` during a call, the runtime records one more
`knowledge.lookup` for that call as the tool's body ends, returning or raising, with
`unreported: true` and the
store's `store_id`. It is written as part of the call, once the tool's body and its
invocation scopes have ended, so the result is published after it and a failed write fails
the call without carrying anything the tool raised. From there on a reader of the session's lookups knows they may be
missing revisions. A tool that never takes the store records nothing, so tools that don't
use knowledge need nothing. What is watched is the call, not the tool's class: a subclass
of a Cayu tool whose own code takes `ctx.knowledge_store` leaves the mark. The runtime
can't see a store a tool reaches some other
way, such as one it was built with: such a tool records what it shows with
`record_knowledge_lookup(..., shown=..., store=...)`.

A proposed correction is a pending entry, not current kept knowledge, so `RejectedWorkFlags`
never flags it. Outcomes that count against it stay with it as evidence: `cayu knowledge
outcomes list PROPOSAL_ID` shows the rejected work that used it to whoever reviews it, and
none of them count against the revision it would replace, which the model did not read.

## Letting the model flag knowledge it was told is wrong

A user tells the agent that something it knows is wrong, or the agent's own work shows it.
`remember_knowledge` only proposes new notes, so the wrong entry would stay kept and keep
being recalled. `FlagKnowledgeTool` (`flag_knowledge`, `cayu.tools.knowledge_flagging`)
lets the model flag the exact revision it was shown. It is off unless the application
registers it:

```python
from cayu.tools import FlagKnowledgeTool

app.register_agent(spec, tools=[SearchKnowledgeTool(), ReadKnowledgeTool(), FlagKnowledgeTool()])
```

The model gives `entry_id` and `revision`, `source` (`user` when the user said so, `work`
when its own work found it), a `reason` of at most 500 characters on one line, and
optionally `corrected_text` and `corrected_title`. The tool's description asks it to leave
personal details out of the reason. The tool then:

- refuses a revision the session wasn't shown as text or a preview: what it read, what a
  search or listing answered with, what automatic recall admitted. It reads the session's
  own `knowledge.lookup` events ([below](#what-the-model-was-shown)) newest first and stops
  at the first match (`knowledge_revision_shown` in `cayu.knowledge.outcomes`); a revision
  shown only before the newest `KNOWLEDGE_SHOWN_LOOKBACK` (2,000) lookups is refused with
  "read it again". While tools run, the runtime binds a private, narrow reader of the
  running session: it answers only whether this session was shown a revision and when
  this session's calls of a tool completed, and refuses any query for another session or
  another kind of event. Outside a session nothing is bound and every call is refused. A
  revision is also refused once it is no longer the entry's current kept revision in the
  session's knowledge scope, and a pending proposal (one a check shows in place of a
  withheld revision among them) is refused as a proposal. A revision outside the scope
  can't have been shown, so it is refused either way;
- refuses when the running work may not add knowledge: work admitted before its policy
  granted knowledge, or, under a resource binding, a grant whose knowledge `read` and
  `create` rules don't both match the entry's labels, in what the work was admitted with
  and in what its policy grants now, as the store checks a write (it says so apart from a
  binding whose access can't be confirmed). So a member who reads shared knowledge but
  writes only their own can't flag the shared entries;
- raises a [flag](#knowledge-flags) on the revision for the reason code `reported_wrong`
  (`FlagKnowledgeTool(reason=...)` names another; a reason a registered check owns is
  refused). The flag is the agent's report, which the tool can't verify, and reads as one:
  "The agent reports a user said this is wrong" or "The agent reports its work showed this
  is wrong", with the fixed text "The agent reported this in session SESSION_ID." The
  model's own words never reach the inbox; the reason, redacted, stays in the call's
  result in the session (`reason_text`), on the proposed correction and on the archive
  record. It goes through the application, as a check's flags do, so the
  attention handoff hears of it; `flags=` gives the tool a notice store of its own (a person's acknowledgement in the
  application's notice store still counts for it, below).
  Without a notice store nothing is flagged and the tool says so. Every later use marks
  the revision "May be out of date" until a person confirms, edits or archives it with the
  usual commands. Sessions can serve a user for months, so the bound rolls: one session
  raises at most `max_flags_per_window` flags within any `flag_window` (10 in 24 hours by
  default; 1 to 1,000 flags, a window of 1 minute to 30 days). The refusal says when the
  session can flag again. The count is read from the session's own completed calls whose
  result says a flag was raised, newest first, stopping past the window, so it holds when
  the session is resumed. A session that lasts months can therefore raise up to
  `max_flags_per_window` in every window: about 300 a month at the defaults. The time each
  call is counted by is the one the tool records in its result (`at`), on the app's clock,
  the same clock the window is measured on; and the reader the runtime binds only counts
  calls of the calling tool's own name. It is a bound against a model that flags without
  stopping, not an exact quota: a call that raised its flag but crashed before its completion was
  recorded isn't counted; completed calls pruned by event retention aren't either; it
  counts calls of the tool's own name, so a second instance registered under another name
  has its own count; and it is per session, so many sessions together can raise more;
- proposes `corrected_text` as [a check's correction](#checking-knowledge-against-what-it-rests-on)
  is proposed: a pending entry, usually with the id `knowledge_correction_id(ref, reason)`, linked to
  the flagged revision, kept with `cayu knowledge keep` as an edit of the entry. The model
  wrote it, so it is created by a model (`created_by_type` `model`) under the name
  `knowledge-check:flag_knowledge`, and records `proposed_by: model`, the session and the
  reason; `cayu knowledge show` lists it as `proposed_by: model (flag_knowledge)`. The
  corrected text and title are stored as given, as `remember_knowledge` stores a note; the
  reason is redacted. A flag of this tool's reason is not a check's, so the revision is
  marked but not withheld, and the model doesn't read the proposal in its place.

The tool never changes the entry itself; [the next section](#letting-the-model-revise-or-retire-kept-knowledge)
has the tools that can. The same call again raises one flag and writes one proposal: an open
flag is left as it was first raised, and a proposal that exists for the revision (waiting,
kept or dropped) is not written again. A call on a revision that was replaced or archived is
refused, so the model reads the entry again. The model can flag a revision a person
confirmed, since a user's report is new information the person didn't have: the flag marks it
"May be out of date" and asks a person to look again. The tool's arguments are kept out of
terminal audit projections, as `remember_knowledge`'s text is.

## Letting the model revise or retire kept knowledge

`ReviseKnowledgeTool` (`revise_knowledge`) replaces the text of a kept entry with a better
one, and `RetireKnowledgeTool` (`retire_knowledge`) takes one out of use
(`cayu.tools.knowledge_changes`). Both are off unless the application registers them, and take
the same `RememberKnowledgePolicy` as `remember_knowledge`:

```python
from cayu.tools import RememberKnowledgePolicy, RememberKnowledgeTool, RetireKnowledgeTool, ReviseKnowledgeTool

policy = RememberKnowledgePolicy(default_namespace="support")
tools = [
    SearchKnowledgeTool(),
    ReadKnowledgeTool(),
    RememberKnowledgeTool(policy=policy),
    ReviseKnowledgeTool(policy=policy),
    RetireKnowledgeTool(policy=policy),
]
```

The model gives the `entry_id` and `revision` it was shown and a `reason` (at most 500
characters, kept redacted on the change). A revision also takes the whole new `text` and
optionally a `title` and a `basis`; without a `basis` it keeps the entry's sources, to be
checked again. The entry keeps its id, kind, labels and dates.

A revision takes `supporting` and `contradicting` sources as `remember_knowledge` does, and a
`confidence` when the policy has `evidence_confidence` (`ReviseKnowledgeTool` has the same
`counts_as_evidence`). A retirement takes `contradicting`. What the old text rested on is
treated by side:

- **Support** stays with the old revision: nobody checked that those sources say the new text
  too. Without a `confidence` of its own, the one asked for the old text is weighed again by
  what this call cites.
- **What contradicts the entry** goes along to the new text and keeps limiting its confidence,
  through any number of revisions, until a call names that source itself, as supporting or as
  contradicting. So a model can't shed a contradiction by rewording the entry.
- **A confidence that the application set itself** stays, whatever the call states.

Without `evidence_confidence`, a confidence below what was asked stays at most what it was, and
one that the old text's support had earned whole stays with that text. The proposal carries the evidence and the confidence that a keep publishes. The inbox,
`cayu knowledge show` (`evidence_change`) and the tool's answer say how much spoke for and
against the old text and the new one, and how much of it the agent left unanswered. The
archive of a retired entry names the sources the agent cited under `contradicted_by`. With
`require_change_evidence=True` in the policy, a change that cites nothing is refused; new
notes aren't covered.

| Found | What happens |
| --- | --- |
| The policy asks for review, which is the default | One pending proposal; the entry stays as it is and in use |
| The policy's rule activates the change | The next revision, or an archive, with the reason, the session and the decision |
| The rule rejects it | Nothing is written |
| The same call again | The same answer, nothing more written |
| Another text, or other sources or confidence, for a revision that has a proposal, or one a person dropped | Nothing is written; the model is told |
| The entry moved on | Refused: the model reads it again |
| A person confirmed the revision | A proposal, whatever the rule would say |

A proposal waits with the others: `cayu knowledge list --status pending`, the inbox (which
shows what is asked and why above the text) and `cayu knowledge show`. Keeping a revision
publishes it as the entry's next revision; keeping a retirement archives the entry, as `cayu
knowledge archive` does, with the model's reason, in the reviewer's name. A proposed
retirement never becomes active itself: the entry is archived first, then the proposal. When
the entry changes while a proposal waits, a keep is refused and the proposal can only be
dropped, also when it was deleted for good and another was created under its id. A keep that
stops after the entry was archived leaves the proposal waiting; the next
keep or drop of it ends it as kept, in the name of whoever kept it. A direct change resolves
the open flags on the replaced revision; after a keep, a flag pass does.

Which entries the model may change comes from the policy too: those in its
`default_namespace`, with its `require_labels`, of an allowed kind. `copy_session_labels`
doesn't narrow it, so a session can revise what another one wrote. Like a flag, a change needs a
revision this session was recently shown, and `create` on the entry's labels under a resource
binding; making it directly needs `modify` as well, and is proposed without it.
`refuse_similar` and `pending_caps` are about new notes and don't apply here.

With `policy_automatic` or `autonomous` governance the `activation_policy` is asked. For a
revision it sees the entry as it would become (`created_by_type` `model`, `created_by` the
agent's name, with the reason in its edit record), with the evidence and confidence it would
have, and the revision it replaces as `expected_revision`. For a retirement it sees the entry
as it stands, with its own author, confidence and evidence and the sources the call cites
against it, and `candidate_retirement` is set: the `reason`, the agent
(`requested_by`) and the `session_id`. A rule written for new
notes may not be the one you want deciding these: one that keeps whatever a model writes lets
the model rewrite or retire any entry the policy covers. Give these tools a policy with
`reviewed` governance to have a person decide changes while new notes are kept without one.

Whether a person confirmed the revision is asked before the rule and again just before the
write. An acknowledged flag counts, in the application's notice store, and so does a
confirmation; `cayu knowledge confirm` leaves a mark that a check's later confirmation doesn't
replace, and a person's edit that keeps the text carries it to the new revision (see
[Writing them from tools, the CLI and the server](#writing-them-from-tools-the-cli-and-the-server)).
A confirmation that lands between that last read and the write still loses, as a
person's edit racing any other writer does.

## Bounded maintenance planning and independent evaluation

`KnowledgeMaintenancePlanningWorkflow` is the read-only semantic boundary after
candidate routing. An application injects a `KnowledgeMaintenancePlanner` and a
separate `KnowledgeMaintenancePlanEvaluator`; Cayu rejects using the same object or
logical component identity for both roles. The workflow does not choose a provider,
supply a universal prompt, persist a proposal, create a pending replacement, publish a
relation, or change lifecycle state. Even an accepted planning result is an evaluated
draft without write or review authority.

The planner receives a defensively copied `KnowledgeMaintenancePlannerInput` containing
a minimized `KnowledgeMaintenancePlanningSnapshot`, the planning-configuration
fingerprint, allowed replacement kinds, and a stage budget. The snapshot carries only
authorized routed candidates and signals, requested namespace/labels and policy, exact
binding fingerprints, and candidate payload accounting. It deliberately excludes the
broader access-scope configuration, omitted signals, router limits, and unrelated source
identities. A strict `KnowledgeMaintenancePlanDraft` binds:

- every exact routed source revision;
- the routing-request, routing-result, routing-configuration, planning-configuration,
  and policy fingerprints;
- replacement text, title, kind, aspects, and impact targets, but no model-controlled
  namespace, visibility, status, labels, source authority, or write identity;
- one typed relation disposition per source using an unpersisted replacement endpoint;
- bounded replacement claims mapped to exact source revisions and referenced by relation
  dispositions; and
- bounded rationale and evidence-summary text.

Planner output is untrusted even after schema validation. Cayu deterministically rejects
foreign or omitted sources, incomplete or repeated relation coverage, invalid directed
relation orientation, missing relation evidence, evidence outside the routed snapshot,
disallowed replacement kinds, and mismatched policy or configuration bindings. Only a
structurally valid plan reaches the separately injected evaluator. That evaluator owns
the application-specific semantic checks that deterministic code cannot infer from prose:
unsupported synthesis, information loss, contradiction handling, retention constraints,
policy compatibility, and prompt-injected source content. Its result is another strict,
revision-bound structure containing framework-closed, kind-bound codes and exact
references rather than evaluator-selected strings or copied source/replacement prose.
Before disclosing any candidate to either component, the workflow also proves that routed
signals and omissions exactly partition the supplied request and that each routed signal
still equals its original request value. A self-asserted request fingerprint therefore
cannot substitute unrelated authorized knowledge into a planning attempt.

Source entries are storage-reauthorized and compared with the routed immutable snapshot
before planner invocation, after planning, and after evaluation. A revision advance,
disappearance, or scope loss therefore prevents acceptance; a change during planning
also avoids spending the evaluator budget on stale work. Pending-proposal publication
still compares the same exact revisions atomically because a read-only accepted result
cannot reserve the corpus. A source that actually advances produces a deterministic stale
rejection. By contrast, a timeout or storage failure while checking currentness remains a
distinct revalidation-failure outcome, including whether it happened after planning or
evaluation, so retry policy never has to infer infrastructure failure from a semantic
rejection.

```python
from cayu.knowledge.maintenance_planning import KnowledgeMaintenancePlanningConfig, KnowledgeMaintenancePlanningOutcome, KnowledgeMaintenancePlanningWorkflow

workflow = KnowledgeMaintenancePlanningWorkflow(
    store,
    planner=application_planner,
    evaluator=independent_evaluator,
    config=KnowledgeMaintenancePlanningConfig(
        planner_id="billing-consolidator",
        planner_version="2026-08",
        evaluator_id="billing-consolidation-reviewer",
        evaluator_version="2026-08",
        planner_model_ids=("provider/planning-model",),
        evaluator_model_ids=("provider/review-model",),
        allowed_replacement_kinds=("fact", "procedure"),
    ),
)
planning = await workflow.plan(request, result)
if planning.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED:
    # The draft is eligible for explicit pending publication, never activation.
    queue_for_pending_review_publication(request, result, planning)
```

Configuration separately bounds planner input, plan output, evaluator input and output,
source revalidation bytes and concurrency, claim count and size, and replacement text.
Stage timeouts, model calls, provider cost and the model ids a stage may use are limits
you may set for your own components; none is set unless you do. The planner receives its claim-count,
claim-size, and replacement-size ceilings in a planner-specific budget before invocation,
so an integration never has to infer hidden structured-output limits from a failed call.
Cost uses integer micro-US dollars to avoid floating-point accounting ambiguity. Each
stage reports measured `KnowledgeMaintenanceInferenceUsage`; a component that doesn't know
its cost leaves `cost_micro_usd` as `None`, which no cost ceiling accepts. With an allowlist
of model ids, a component-reported model outside it makes the output invalid and isn't
reflected into the result; authorized over-budget usage is preserved while the plan fails closed. Caller cancellation
propagates, even if an injected component catches its own cancellation: planner and
evaluator calls run in separately owned tasks, late output is never accepted, and unsettled
cancelled work remains observed until it finishes. Component exception text is never copied into
diagnostics, truncated routing never calls either component, and zero-candidate routing
performs no store read or component call. Every result records the application-configured
planner and evaluator identities and versions; a completed evaluation is cross-bound to
that evaluator attribution. Final accepted/rejected codes are stamped by the workflow,
not selected by the evaluator.

The planning workflow revalidates the public routing result into its own snapshot contract
and rejects more than the hard 50-source bound before any storage read or component
disclosure. It does not trust caller-supplied router limit fields to establish that bound.

A planner may answer that the entries aren't one: `KnowledgeMaintenancePlannerOutput(
declined=KnowledgeMaintenancePlannerDecline(reason=..., same_sources=...))`, and the
outcome is `planner_declined`. `same_sources` names the entries among them that do say the
same, a group to route instead. It must be at least two of the routed entries and not all
of them, which the workflow checks.

### Asking your agents to plan and evaluate

`cayu.knowledge.agent_maintenance` has a planner and an evaluator that ask agents
registered on the application, so you don't write either:

```python
from cayu.knowledge.agent_maintenance import (
    agent_maintenance_evaluator,
    agent_maintenance_planner,
)

planner = agent_maintenance_planner(
    app,
    "note-merger",
    store=store,
    access_scope=scope,
    budget="knowledge-merges",
    timeout_seconds=300,
    attempts=2,
)
evaluator = agent_maintenance_evaluator(
    app,
    "merge-reviewer",
    store=store,
    access_scope=scope,
    budget="knowledge-merges",
    timeout_seconds=300,
    attempts=2,
)
```

The planner's agent gets the notes and answers either with the one note that replaces them
all, saying which notes each claim comes from, or that they shouldn't be merged. The
evaluator's agent gets the notes and the new text and lists what is wrong with it; any
finding rejects the plan. Neither can change knowledge: the notes are in the question, and
the run has none of the tools that the agent is registered with, web search and other hosted
tools included. `instructions` replaces
what they are told before the notes.

Each question is a session of its own, charged to the causal budget `budget`, and `cap`
puts a limit on one session, as in `agent_knowledge_check`. A question is paid for once:
the session is named after the store, the access scope, the exact revisions, the
instructions, the agent, its model and `version`, and a later pass over the same notes
reads the stored answer, also after a restart. The evaluator's question includes the
proposed text. Change `version` when something else that decides the answer changes, such
as the agent's prompt.

`attempts` counts the sessions in which the question's model was asked, over every pass.
You can raise or lower it between passes: a stored answer is read back whatever it is.
Each pass reports the usage of every session it ran, with each call that failed or was
retried, when it ends with an answer; the budget ledger has the rest. The answer also names
its model (`answer_model_id`), which is checked against `planner_model_ids` or
`evaluator_model_ids` when it is read back too.

What happens to a question without an answer:

| The run | What a later pass does |
| --- | --- |
| Failed, or stopped at one of its limits, its own time limit included | The next attempt starts at once. When `attempts` are used up, the outcome is `planner_attempts_used` until a note changes. |
| Took longer than `timeout_seconds`, or was interrupted | It counts as one attempt, and a later pass makes the next. |
| Would be refused by a budget or its `cap` | Usually there is no run at all: the application's budgets and the ledger are read first. It isn't an attempt. The outcome is `planner_budget_refused`, and any other question on that budget would be refused too. |
| Ended before a call to its model was sent for another reason, such as a request larger than the `reservation` of its `cap`, no free provider stream, or a worker that died | It isn't an attempt. The outcome is `planner_failed`, and a later pass tries again. |
| Answered something that can't be used, such as a merge without text | It isn't asked again: the outcome is `planner_failed`. |

A session that never asked its model is deleted as soon as the next one for the question
exists, so a failure that lasts leaves one session however many passes meet it. One that
can't be deleted yet, because an event of it is still being delivered, is deleted when a later
session is made.

The evaluator's outcomes are the same with `evaluator_` in front. Write a component of
your own that raises `KnowledgeMaintenanceBudgetRefused` or
`KnowledgeMaintenanceAttemptsUsed` to report the same.

## Atomic pending maintenance proposals

`KnowledgeMaintenanceProposalPublisher` is the explicit write boundary after an
accepted planning result. It defensively revalidates the exact routing request, routing
result, accepted plan, source coverage, evidence mappings, relation orientation, policy,
and source security boundary before asking the store to write. Rejected, incomplete, or
stale planning results cannot reach storage through this workflow.

Publication creates one immutable review artifact in a single store transaction:

- revision 1 of a deterministic pending replacement, including its complete chunk set;
- one live `KnowledgeEvidence` pointer and content hash for every exact source revision;
- the exact `KnowledgeMaintenanceProposal` consumed by the reviewed-decision workflow;
- an attempt-independent `KnowledgeMaintenanceAcceptedPlan` containing the evaluated
  plan and its routing, configuration, planner, and evaluator bindings;
- one metadata-only `CREATED` change in the canonical knowledge outbox; and
- an immutable operation receipt that binds every component by SHA-256.

It does not activate the replacement, archive a source, or publish a relation. Those
effects remain exclusively owned by `KnowledgeReviewWorkflow.decide_maintenance(...)`
and the store's atomic reviewed-decision transaction. A decision for a durably published
proposal must equal the stored proposal exactly; changing its rationale, evidence,
relations, sources, or any other fingerprinted field is rejected.

Publication also owns the replacement's lifecycle. While review is pending, no
other entry operation can activate, archive, mutate, delete, or prune it. Rejection
archives the replacement in the decision's transaction, and unlocks only its deletion.
Earlier releases left it pending. Such a replacement isn't listed for review, never
enters recall, and can be dropped by its id (`cayu knowledge drop`). A rejected
replacement cannot be reactivated or content-mutated, and its exact audit revision cannot be
pruned. A hard delete erases a replacement for good whatever its state, and the proposal with
it ([Erasing an entry for good](#erasing-an-entry-for-good)): nobody can keep or drop it then.
These fences apply to replacements created by this durable
publisher; directly constructed maintenance proposals do not acquire publication
ownership merely by being reviewed.

Approval still requires every source to be the active current revision. Rejection
does not: the store authorizes an exact published rejection from the immutable
publication snapshot, so a reviewer can close and retire a proposal after sources
advance or their expired revisions are pruned. This does not restore or mutate any
source and does not weaken approval's currentness checks.

All sources must have identical namespace, complete label map, and visibility. The
pending replacement inherits that exact boundary, while the application supplies an
explicit review scope that can access current sources and pending knowledge. Publication
rechecks that every source is still the active current revision and verifies evidence
hashes inside the same transaction. An advance after evaluation therefore creates no
replacement, proposal, evidence, chunk, or outbox residue.

```python
from cayu.knowledge.maintenance_persistence import KnowledgeMaintenanceProposalPublisher, KnowledgeMaintenanceProposalPublisherConfig

publisher = KnowledgeMaintenanceProposalPublisher(
    store,
    access_scope=maintenance_review_scope,
    config=KnowledgeMaintenanceProposalPublisherConfig(
        publisher_id="billing-maintenance-publisher",
        publisher_version="2026-08",
    ),
)

publication = await publisher.publish(request, result, planning)
# publication.proposal is pending and must still receive an external review decision.
```

Proposal, replacement, relation, evidence, and operation identities derive from the
accepted semantic plan, review scope, and publisher configuration. Attempt timestamps
and provider usage do not participate, so equivalent accepted attempts converge on the
same bytes and identity. A retry after a lost response or caller cancellation loads the
existing artifact and marks the returned receipt as replayed; different material reusing
an operation or proposal identity fails closed. Loading the artifact after a decision
retains the exact pending revision for audit while reporting that the proposal is already
decided.

In-memory, SQLite, and PostgreSQL stores implement the same publication and review-handoff
contract. Breaking storage revision 67 adds only the new proposal-publication record.
Existing knowledge revisions are retained, but no proposal, accepted plan, or receipt is
inferred or backfilled from them. Pre-67 workers cannot share the migrated store; there is
no dual-write path, legacy proposal interpretation, or compatibility wrapper.

### The evidence and confidence of a replacement

The replacement carries what is cited for and against its sources, so the person who
decides sees both. What a record says about the replacement follows the relation the plan
gives it to the source:

| Relation to the source | Evidence for the source | Evidence against the source |
| --- | --- | --- |
| `supersedes`, `derived_from` | for the replacement | against the replacement |
| `contradicts` | against the replacement | left with the source: that one note is wrong doesn't make the other right |

A cited source that several of them name is taken once for each side. A cited entry that
not every reader of the replacement could open is left out: one that is archived or
expired, or has another namespace, visibility or other labels than the replacement,
in the revision that is cited or in the current one. The proposal's `evidence_not_carried`
metadata counts how many were. Evidence is that of the proposed revision and stays with it
through the decision; a later revision with a new text starts without it, like any other.

Its `confidence` is the lowest among the sources it doesn't contradict, and none when one
of them has none. Give the publisher an `EvidenceConfidence` to lower that to what the
cited evidence supports, as `RememberKnowledgePolicy` does for a note a model writes. A
source that the replacement contradicts counts against it, and so does evidence that was
left out.

```python
publisher = KnowledgeMaintenanceProposalPublisher(
    store,
    access_scope=maintenance_review_scope,
    config=publisher_config,
    evidence_confidence=EvidenceConfidence(levels=(0.4, 0.7, 0.9), contradicted=0.3),
)
```

### What a maintenance replacement rests on

The publisher gives the pending replacement what the text it merges rests on,
`validity_for_merged_text(sources)` (`cayu.knowledge.records`), worked out from the exact
source revisions the proposal binds:

- `basis` is the union of the sources' items, one per `kind` and `reference`, in the
  order the sources first name them, whatever each source's disposition: a source the
  replacement contradicts is about the same things.
- Every fingerprint is cleared and the replacement starts unconfirmed, as for any new
  text (`validity_for_new_text`): nobody has checked the merged text against any version
  yet, so the next check looks at each source again. That also settles sources that
  disagree about an item's fingerprint. A disagreement means one of them was checked
  against an older state of that thing; carrying the newer fingerprint would let a check
  that compares fingerprints pass the text taken from the older source without looking,
  and carrying the older one would only claim a check nobody made of the merged text.
- An item several sources name keeps the earliest `observed_at` among them, so a check
  that asks whether a source changed since it was observed counts from the oldest
  observation behind any part of the text.
- `valid_until` is the earliest of the sources': the merged text holds only while all of
  it holds.

The basis comes from the source revisions as written, not from their later
confirmations, so equivalent attempts still publish the same bytes; a confirmation only
moves observations later, and fingerprints are cleared anyway. Approval, by
`KnowledgeReviewWorkflow.decide_maintenance(...)` or `KnowledgeMaintenanceGovernor`,
activates the replacement with that same basis, and still requires every source to be
the active revision the proposal binds: a source that moved since publication makes the
approval stale instead of keeping a basis worked out from text that is no longer
current. Archived sources keep their own basis. Every maintenance replacement is
published this way, whether it merges several entries, rewrites one (`supersedes`), or
derives from or contradicts them.

A union beyond the bounds on one basis (`MAX_KNOWLEDGE_BASIS_ITEMS` items,
`MAX_KNOWLEDGE_BASIS_JSON_BYTES` canonical bytes) is refused with a `ValueError` that
names the bound, before anything is written; no item is dropped. Merge fewer entries at
once.

When the store requires a basis ("Requiring a basis") and the replacement's kind is not
exempt, a source that says nothing it rests on refuses the merge with
`KnowledgeBasisRequired` naming that source, and nothing is written. The others' items
would look like a complete basis while part of the merged text rests on nothing a check
could read, so a passing recheck would vouch for that part too. Give that source a
revision that says what it rests on and route the merge again. A source of an exempt
kind never blocks, since by the application's own rule it rests on nothing a check could
read again, and a replacement of an exempt kind needs no basis and carries what its
sources have. Without the rule, sources without a basis merge as before.

An application that writes its own pending replacement for a directly constructed
`KnowledgeMaintenanceProposal` can give it the same fields with
`validity_for_merged_text(...)` on the source revisions it binds.

## Policy-governed maintenance authority

`KnowledgeMaintenanceGovernor` is the explicitly invoked authority boundary for one
already-persisted, independently evaluated maintenance proposal. It does not discover
duplicates, call a planner or model, poll the store, or start a worker. Applications and
durable workflows still decide when maintenance should run.

The governor reuses `KnowledgeGovernanceMode` while keeping multi-entry maintenance
authority separate from single-entry activation authority:

- `reviewed` never calls an automatic policy. It records an exact `route_to_review`
  receipt, leaves the replacement pending, and keeps the proposal available to
  `KnowledgeReviewWorkflow.decide_maintenance(...)` under a separate review operation;
- `policy_automatic` and `autonomous` require an application-owned policy with the exact
  configured identity and version; and
- that policy may `approve`, `reject`, or `route_to_review` the exact evaluated proposal.

The policy receives a copied `KnowledgeMaintenanceGovernanceRequest` capped at 512,000
canonical bytes. It binds the operation, mode, complete proposal and relations, exact
source and replacement revisions, publication receipt, accepted-plan and evaluation
fingerprints, planner/evaluator identities, and enforced access scope. Decision annotations
are capped at 4 KiB. Generator, planner, evaluator, and model output is evidence, never
authority, and the configured policy identity must differ from every persisted proposal,
planner, and evaluator authority identity. Missing policy, timeout, cancellation, exception,
wrong fingerprint, identity mismatch, malformed output, or an oversized contract fails
closed before lifecycle mutation.

Approval and rejection project the validated application authority into the existing
atomic maintenance decision transaction. Revisions, relations, change-outbox rows,
maintenance receipt, and governance attribution therefore commit together or not at all.
Routing commits only bounded governance attribution and changes no knowledge lifecycle.
Every exact operation retry reconstructs the committed authority from immutable
proposal, decision, and receipt records without calling the policy again. A routed proposal
cannot later be automatically re-authorized; explicit review remains separately attributed
and never overwrites the routing evidence.

```python
from cayu.storage import KnowledgeGovernanceConfig, KnowledgeGovernanceMode
from cayu.knowledge.maintenance_governance import KnowledgeMaintenanceGovernor

governor = KnowledgeMaintenanceGovernor(
    knowledge_store,
    config=KnowledgeGovernanceConfig(
        mode=KnowledgeGovernanceMode.AUTONOMOUS,
        policy_identity="acme.maintenance-policy",
        policy_version="2026-09",
    ),
    policy=application_maintenance_policy,
)

receipt = await governor.govern(
    operation_id="maintain-customer-facts-42",
    proposal_id=publication.proposal.id,
    access_scope=maintenance_scope,
)
```

Breaking storage revision 77 adds only route-to-review attribution. Existing reviewed
proposals and decisions are preserved as reviewed history; migration creates no inferred
automatic authority, performs no backfill, and adds no legacy read or dual-write path.
Run the complete credential-free example:

```bash
PYTHONPATH=src python examples/knowledge_maintenance_governance.py
```

### One pass over the notes

`KnowledgeConsolidation` (`cayu.knowledge.consolidation`) runs the parts above in order: it
groups the active notes that look alike, routes each group, plans, evaluates, publishes and
governs. [The knowledge upkeep guide](../src/cayu/guides/knowledge-upkeep.md#merge-notes-that-say-the-same)
shows how to use it and lists the outcomes. What it relies on:

- The store's newest change sequence is read before the notes, and is what the report returns
  as `since`. A change during the pass is newer, so the next pass sees it. A group that failed,
  or that a budget refused, makes `since` `None`.
- A merge of the same notes is found by its sources: their ids, revisions and content digests.
  Only the entries that merges published are listed for that, and only the proposals made at
  the time of the group's newest change are loaded. Dropped ones are read with the review
  scope, which adds archived entries to the scope of the pass.
- The routing request is the same bytes for the same notes, so a pass that is repeated with the
  same answers publishes the same proposal. One whose replacement was erased is refused, and
  the group is reported as `decided`.
- A proposal that was published and not yet governed, because the pass died, is governed by the
  next one, under the same operation. Only proposals of the same publisher and access scope are.
- Every step compares the whole note, not only its id and revision, because an id that was
  deleted for good can be used again. The pass compares what the router loaded with what it
  listed, planning reads the notes again around each question, and the store compares their
  digests when a proposal is published and when it is applied.
- When the policy approves and a note has changed, the decision is refused and the proposal is
  closed as out of date, because nobody could keep it any more. A pass that isn't idle also
  closes such proposals of earlier ones that still wait, which reads one record for each that
  waits. It leaves those of another publisher or access scope.
- A plan has to supersede every note of the group. The planning workflow also accepts one that
  adds a note beside its sources; the pass refuses it before the evaluator is asked.
- `validate` runs as the first half of the evaluation. A refusal is not remembered, so a changed
  rule applies on the next pass that looks at the group.

## Policy-governed semantic watches

`KnowledgeSemanticWatchEvaluator` is an explicit observation-to-route boundary over
the existing `RecallEngine`. An application supplies a bounded observation identity and
text, an exact `KnowledgeAccessScope`, versioned watch and recall-profile identities, and
an application policy. Recall supplies exact current knowledge revisions and safe ranked
lane diagnostics, including bounded source-authored match reasons and finite lane-local
scores for versioned application thresholds. The evaluator rejects results that do not
bind to the exact recall situation it submitted. Only the policy can return `ignore`,
`emit`, or `route_to_review`.

A match never proves that a reminder applies, an attack occurred, a fact is correct, or
an effect is authorized. `emit` means only that the application policy produced a durable
route. Notification delivery, task creation, tool denial, external effects, and provider
context remain separate authoritative operations. Recalled text is untrusted data and is
not promoted into system instructions. The watch path creates no provider conversation;
an existing semantic-recall lane may still use its configured embedding provider. It does
not inject context, modify `ContextExposure`, change knowledge lifecycle, or start a
scheduler, poller, or worker.

The default profile requires the lexical knowledge lane, so deterministic lexical-only
stores can produce complete evidence while still recording that the optional semantic
lane was unavailable. Applications that require hybrid coverage list both knowledge
lanes in `required_channels`; missing, partial, or truncated required evidence can only
route to review. Candidate limits, fused-head omissions, and result-byte omissions are
also retained and make the evidence incomplete.

```python
from cayu.knowledge.semantic_watch import KnowledgeSemanticWatchConfig, KnowledgeSemanticWatchEvaluator

watch = KnowledgeSemanticWatchEvaluator(
    knowledge_store,
    recall_engine,
    config=KnowledgeSemanticWatchConfig(
        watch_identity="acme.release-watch",
        watch_version="1",
        recall_profile_identity="acme.release-recall",
        recall_profile_version="1",
        policy_identity="acme.release-policy",
        policy_version="2026-09",
        knowledge_namespace="project:acme",
    ),
    policy=application_watch_policy,
)

receipt = await watch.evaluate(
    operation_id="deployment-watch-42",
    observation_id="deployment-42",
    observation_source_type="deployment",
    observation_source_id="deployment-42",
    observation_text="Atlas deployment Friday",
    access_scope=knowledge_scope,
)
```

The invocation fingerprint is fixed before recall and binds the observation hash and
length, access scope, watch, recall profile, policy profile, namespace, aspects, required
lanes, and candidate bound. Exact committed retries load the receipt before recall or
policy execution. Concurrent identical invocations converge on the first committed
outcome; changed invocation material fails closed. The durable receipt retains the hash,
exact revision references, fusion/rank coverage, policy decision, and store commit time.
Cayu does not copy raw observation or recalled knowledge text into the receipt; applications
must likewise keep policy-supplied annotations limited to safe metadata.

Breaking storage revision 78 creates only an empty semantic-watch receipt table. It does
not evaluate historical observations, infer signals, backfill outcomes, dual-write, or
install a legacy read path. Stop pre-78 knowledge writers before migration.

Run the credential-free example:

```bash
PYTHONPATH=src python examples/knowledge_semantic_watch.py
```

## Explicit reviewed knowledge curation

`KnowledgeCurator` is the provider-neutral, explicitly invoked path from application
evidence to human-reviewable knowledge. It does not inspect sessions by itself, start a
worker, choose a model, or grant itself activation authority. The application decides when
a run or domain operation is complete, extracts bounded `LearningSignal` values, and calls
`curate(...)` with a `LearningBatch`; only explicit review or the separately configured
activation policy may make its accepted candidate active.

The lifecycle keeps five concepts separate:

- raw evidence is the application-owned transcript, artifact, repository revision, or
  domain record;
- a learning signal is a bounded observation that points to exact evidence but is not
  itself knowledge;
- a candidate is a proposed reusable fact, procedure, or pattern from a caller-supplied
  `KnowledgeCandidateGenerator`;
- pending knowledge is an accepted candidate committed for review with immutable,
  revision-bound `KnowledgeEvidence`; and
- active knowledge is a reviewed or explicitly policy-authorized revision that normal list,
  search, recall, and context injection may use.

A separately supplied `LearningEvaluator` must explicitly accept each candidate. An
optional application policy can reject or transform content before evaluation; when it
is present, the configuration requires its stable identity. Generator and evaluator
identities are always explicit. Core supplies no prompts, model IDs, taxonomy, ambient
scheduler, semantic-merging heuristic, or universal secret detector. Applications must
validate source authorization and enforce their own domain-specific rejection or
redaction rules.

The default reviewed governance routes accepted candidates to
`KnowledgeStatus.PENDING` without calling an automatic policy. In
`policy_automatic` or `autonomous` mode, a separately configured application policy may
activate, route to review, or reject the exact evaluated candidate; generator and evaluator
identities cannot authorize activation. The policy receives a bounded copy of the candidate,
evidence, evaluator result, and enforced access scope, while the request fingerprint durably
binds all of that material. Policy execution keeps timeout and caller-cancellation ownership
outside the application callback, so a callback that suppresses its own cancellation still
cannot authorize a late publication. Autonomous mode is still explicitly invoked and does not
create a background worker.
The curator uses the same atomic revision, chunks,
evidence, publication receipt, activation receipt, change-outbox, and derived-index
readiness contracts as other knowledge writes. Deterministic scoped proposal identities
make exact retries and concurrent calls converge across processes. A retry of an already
pending, active, archived, or deleted proposal reports that durable state; it does not
create a replacement revision or rerun an evaluator or activation policy after the exact
proposal is known to be durable.

Activation receipts retain the full bounded request for exact replay and audit, so access
requires both the immutable publication-time scope and the logical entry's current scope.
Expiration pruning atomically replaces the current boundary with a content-free final-revision
retirement authority; it never infers pruning from a receipt's own expiry. A retained receipt
requires its publication scope, that final retirement scope, and explicit expired-material
authority. The marker prevents reuse of the logical entry ID until hard deletion erases it and
all activation receipts. Hard deletion can perform that erasure after pruning and returns
`None` because the canonical entry was already removed; the content-free publication receipt
remains solely to preserve operation-id occupancy. Database reads authorize the receipt against
current-entry or retirement authority in one stable snapshot. The final authority has a
1,048,576-byte canonical limit, so every governed publication and later successor is rejected
before mutation if its final access scope could not be preserved during expiration pruning.

`LearningBatchResult` reports batch, signal, and candidate outcomes with stable codes.
Generator failure invalidates the whole batch before any write. Evaluator, policy, and
store failures are isolated per candidate where the durable outcome can be established
safely, and raw component exception text is not copied into the public result.

A candidate can say what it rests on and until when it holds, the same `basis` and
`valid_until` an entry has (see
[What knowledge rests on](#what-knowledge-rests-on)).
The curator writes them on the pending or active entry it publishes, and keeping the
proposal through review keeps them, so checks registered with `KnowledgeChecks` recheck
curated knowledge like any other; without a basis a check skips it. They are checked the
way `remember_knowledge` checks them: at most 64 items, each named once by `kind` and
`reference`, and no `observed_at` in the future beyond the clock-skew tolerance. The
curator checks that last one when it accepts a candidate from the generator or the
candidate policy (a generator's future time fails the batch as `generator_invalid`, a
policy's fails the candidate as `candidate_policy_output_invalid`), not when a candidate is
read back, so a durable preparation stays readable on a host whose clock is behind. The
store checks again when it writes. Unlike the tool, the curator never dates an item: each
one gives its own `observed_at`, so a retried batch builds the same entry.

```python
LearningCandidate(
    proposal_key="migrations-before-start",
    text="Run database migrations before starting the new order-service revision.",
    signal_ids=(signal.id,),
    kind="procedure",
    basis=[
        KnowledgeBasisItem(
            kind="file",
            reference="migrations/0042_orders.py",
            fingerprint=commit,
            observed_at=checked_at,
        )
    ],
    valid_until=datetime(2027, 3, 31, tzinfo=UTC),
)
```

Both are part of the candidate's fingerprint, and so of the proposal's identity: a retry
with the same basis and `valid_until` finds the entry already published, and the same
`proposal_key` resting on something else (another fingerprint, another end date) is
reported as `published_proposal_conflict`, not written over it. A candidate without them
has the same fingerprint, serialized form and entry it had before candidates could carry
them. The activation request (and so its receipt) leaves the entry's basis and
`valid_until` out, as for every governed write; the publication digest binds them. The
activation policy is shown them beside the request's entry, as `request.candidate_validity`,
which is never serialized and is `None` on a request read back from a receipt. Under a
store's basis requirement (see [Requiring a basis](#requiring-a-basis)), a candidate with
no basis is reported `invalid` with the code `basis_required`, and nothing is written.

The default configuration accepts at most 50 signals (16 KiB each and 256 KiB for the
batch), 20 candidates (64 KiB each and 512 KiB together), 32 KiB of candidate text, and
4 KiB of title text. A signal may carry 20 source references; one candidate's complete
provenance, including all referenced signals, may carry 100. References, JSON metadata,
and evaluator notes are each capped at 16 KiB by default. Configuration can lower these
bounds or raise them only to the contract ceilings. Candidate evaluation is limited to
four concurrent calls by default, and unfinished publication tasks retained across caller
cancellation are bounded separately. Timeouts, chunk sizes, and chunk counts are also
explicit configuration rather than unbounded component behavior.

```python
async with KnowledgeCurator(
    knowledge_store,
    candidate_generator=my_generator,
    evaluator=my_evaluator,
    config=KnowledgeCuratorConfig(
        candidate_generator_identity="acme.generator.v1",
        evaluator_identity="acme.evaluator.v1",
        namespace="acme",
        labels={"tenant": "acme"},
    ),
) as curator:
    result = await curator.curate(LearningBatch(id="build-42", signals=(signal,)))

reviewer = KnowledgeReviewWorkflow(
    knowledge_store,
    namespace="acme",
    labels={"tenant": "acme"},
)
pending = await reviewer.list_pending()
approved = await reviewer.approve(
    pending.entries[0].entry.id,
    operation_id="approve-build-42-knowledge",
    reviewer_identity="acme.release-reviewer",
    reviewer_version="2026-08",
)
```

`KnowledgeCurator` and `RememberKnowledgeTool` share the same bounded retained-publication
lifecycle. Caller timeout or cancellation leaves the exact dispatched publication owned so an
in-process retry joins it rather than racing a second write. Directly constructed components
should be used as async context managers or closed with `await component.aclose(timeout_s=...)`.
A registered tool can be shared by several applications, so `CayuApp` never seals or closes it.
`app.aclose()` refuses that application's new publications and waits for the ones it started,
including receipt-reconciliation reads they retain; whoever created the tool closes it with
`aclose()` once it is retired, which also bounds work still running after the applications have
closed.

Grace expiry requests cancellation from the local store awaiter but does not claim that a remote
transaction failed or was rolled back. A later process uses the same operation ID and durable
publication receipt to reconcile a commit whose acknowledgement was lost. Custom in-process store
adapters must let lifecycle cancellation unwind their local coroutine and must not perform
unbounded blocking work on the event-loop/default-executor shutdown path. Python cannot forcibly
stop arbitrary extension code that suppresses every cancellation; deployments still need their
normal process-supervisor hard shutdown deadline for a broken adapter.

The existing `remember_knowledge` tool remains the explicit foreground write primitive
for an agent or application. The curator is a higher-level evidence-to-proposal workflow;
it does not replace that tool, retrieval fusion, `ContextExposure`, or the runtime's
separate decision about what active memory enters model context. See the credential-free
[`reviewed_knowledge_curator.py`](../examples/reviewed_knowledge_curator.py) example for a
completed-session-to-pending-to-approved-to-later-recall path.

## Knowledge similarity

`cayu.knowledge.similarity` scores how alike two knowledge entries are, so that a model
can find a fact that is already proposed or kept before it remembers it again, and so that
review can show similar proposals together. A score only suggests and groups: nothing
keeps, drops or merges an entry because of it.

`KnowledgeSimilarity` is the part. Its `score(subject, candidates)` returns one
`KnowledgeSimilarityScore` per candidate: a `score` from 0 to 1 for ranking, whether it
passes the part's threshold (`similar`), and the part's own `signals`. The subject and
candidates are `KnowledgeComparable` values (text, title, kind, namespace, visibility and
labels), built from a stored entry with `KnowledgeComparable.from_entry` or from a draft.

The default, `LexicalKnowledgeSimilarity`, makes no model calls. Its main signal is word
overlap: the Jaccard index of the words of four or more letters in the title and text.
Its second signal is identifier overlap: backticked names, `snake_case`, `CamelCase` and
dotted names. Two entries are similar when word overlap reaches `word_threshold` (0.2),
or when they share at least `min_shared_identifiers` (2) identifiers and identifier
overlap reaches `identifier_threshold` (0.5). The thresholds were set on pairs of notes
that reviewers labelled as duplicates or not, kept as a regression fixture in
`tests/fixtures/knowledge_duplicate_pairs.json`. That's precise enough to suggest
candidates and group a review queue, not to reject proposals automatically.
An application that wants close proposals refused sets a threshold of its own with
`RememberKnowledgePolicy(refuse_similar=...)`
([runtime contracts](runtime-contracts.md)).

`matches(subject, candidates)` applies the scope rule every part shares before it scores:
only candidates in the subject's namespace and visibility, with the same value (or the
same absence) for each of the part's `scope_labels`, are compared. Set `scope_labels` to
the labels `remember_knowledge` copies from the session, such as `("module",
"repository")`, or to `("repository",)` when notes sometimes carry the wrong module.
Callers read candidates through their own knowledge access scope, so a comparison never
crosses tenants either.

`matches_many(subjects, candidates)` compares a set of entries with each other and with
reference entries in one call: for each subject, its matches among the subjects after it
and among the candidates, so each pair is compared once. Grouping a review queue uses it.
The default calls `matches` once per subject. `LexicalKnowledgeSimilarity` overrides it:
it tokenizes each entry once for the whole call, whatever its length, scores only pairs
that share one of their rarest words or identifiers (prefix filtering, which leaves out
only pairs that can't reach a threshold, so the matches are the same as scoring every
pair), and does that work in a worker thread so the event loop keeps serving. A part
that overrides `score` gets the default; one whose scoring is CPU-bound should keep it
off the event loop the same way.

An application picks its part with `CayuApp(knowledge_similarity=...)`; the default is
`LexicalKnowledgeSimilarity()`. An embedding-based part subclasses `KnowledgeSimilarity`
and implements `score`; the lexical default doesn't need an embedding model.

`FindKnowledgeTool` (`find_knowledge`) is the read-only lookup a model calls before
`remember_knowledge`. Give it the same `RememberKnowledgePolicy`: it lists kept and
pending entries in the namespace, visibility and labels that policy would write a note
with (labels copied from the calling session included), through the tool context's
knowledge access scope, and ranks them with its `similarity` part, by default
`LexicalKnowledgeSimilarity` scoped on the policy's copied and required labels. Each match
has its id, title, status (`kept` or `unreviewed proposal`), kind and number of sources.
An unreviewed proposal's body is never returned; a kept entry's is a `read_knowledge` call
away. It sees proposals only when that access scope lets it read pending entries
(`allowed_statuses`). Its effect is `NONE`, so tool policies, approvals and budgets can allow it on its
own without allowing the write.

The review queue uses the same part. `cluster_knowledge_proposals` in
`cayu.knowledge.review_clusters` joins the pending proposals a part calls similar into
clusters, transitively, lists the kept entries each cluster resembles, and orders the
clusters by corroboration: the sources their proposals record, read with the entry's
corroboration summary (`metadata["cayu:corroboration"]["source_count"]`, 1 when there is
none). `KnowledgeReviewWorkflow.list_pending_clusters(similarity=...)` reads a bounded set
of pending and kept entries in the workflow's scope and clusters them; the server's
`GET /api/knowledge/pending/clusters` and `cayu knowledge list --status pending --group`
serve it ([control plane](control-plane.md#grouping-duplicate-proposals)). A reviewer
then decides a cluster with `cayu knowledge drop-duplicates`, one recorded decision per
entry. Grouping never keeps or drops anything.

## Durable opt-in knowledge enrichment

`KnowledgeEnrichmentQueue` is the explicit durable boundary around that same curator. It is
for applications that have already selected and authorized a bounded `LearningBatch`, but do
not want the foreground interaction or domain request to remain open while generation,
evaluation, governance, and publication run. Constructing a queue or worker starts nothing:
the application calls `submit(...)`, then runs `KnowledgeEnrichmentWorker.process_next(...)`
or its bounded polling loop in infrastructure it owns.

The queue uses the existing `TaskStore` retry-series transaction as the one owner of job truth.
It requires retry-series settlement, delayed availability, and idempotent terminalization so
retry successors, non-claimable preparation records, and malformed-route rejection all retain
durable authority. Unsupported stores are rejected when the queue is constructed, before any
semantic component can run.
It does not introduce a second queue, scheduler, knowledge store, or model-facing tool.
`InMemoryTaskStore` supports local development; `SQLiteTaskStore` provides single-database
durability; and `PostgresTaskStore` provides the shared multi-process boundary. A deterministic
execution domain derives the effective worker route and task identity from the configured task
type, complete curator/access profile, and behavior-bearing queue configuration. Exact concurrent
submission within that domain converges on one task, while the same application operation ID in
another profile or queue configuration is isolated instead of being claimed and failed by the
wrong worker. Changed request content under the same domain identity fails closed. Each retained
request also binds the complete curator configuration fingerprint,
generator and evaluator identities, governance/activation policy identity, knowledge access
scope digest, invocation provenance, retry policy, and queue byte/work ceilings. A worker with
a different profile cannot claim semantic authority from payload contents.

The durable request contains the bounded batch, exact trigger frontier, and no transcript or
tool history. `KnowledgeEnrichmentTrigger.completed_interaction(...)` only constructs provenance
from application-supplied identifiers; it does not read a session. If an application declares
that selected evidence includes recalled or model-visible knowledge, it must also provide
`KnowledgeEnrichmentFeedbackAuthorization` naming its stable policy and independently
attributable source fingerprints from the batch. This is a fail-closed declaration boundary,
not a claim that Cayu can detect undeclared copied text.

```python
queue = KnowledgeEnrichmentQueue(
    task_store,
    curator_config=curator.config,
    access_scope=curator.access_scope,
)
request = KnowledgeEnrichmentRequest(
    operation_id="deployment-42-enrichment",
    batch=LearningBatch(id="deployment-42", signals=(signal,)),
    trigger=KnowledgeEnrichmentTrigger.completed_interaction(
        session_id="deployment-session-42",
        interaction_id="deployment-interaction-42",
        terminal_event_id="terminal-event-7",
        occurred_at=terminal_event_time,
    ),
    profile=queue.profile,
    submitted_at=terminal_event_time,
)
submitted = await queue.submit(request)

# Run explicitly in application-owned worker infrastructure, possibly later
# and in a fresh process configured with the exact same profile.
settled = await KnowledgeEnrichmentWorker(queue, curator).process_next(
    worker_id="knowledge-worker-1",
    lease_seconds=300,
)
```

`pending`, `processing`, `retry_scheduled`, `completed`, `failed`, and `cancelled` are
projections of the complete bounded task retry series. A successful job retains the exact
`LearningBatchResult`; semantic no-candidate, evaluator rejection, policy rejection, and
candidate publication failures remain inside that result instead of being mislabeled as worker
crashes. Escaped infrastructure failures use a content-safe typed classification and retry only
when the built-in or application-supplied classifier explicitly says so. Raw exception messages
are not persisted. Attempt exhaustion remains visible separately from the per-attempt retryable
diagnostic.

Cancellation is intentionally conservative. Cancelling the local worker awaitable does not
release its lease while `KnowledgeCurator` may still own a publication; the worker keeps the
claim alive, settles the resulting durable outcome, and then redelivers caller cancellation.
An operator cancellation recorded by `TaskStore.cancel_task(...)` wins atomically if it races
normal settlement. Before invoking candidate generation, the worker first stores a deterministic,
non-claimable semantic-dispatch fence with one opaque process-local dispatch identity. Only the
process that durably admitted that identity may invoke the generator, candidate policy, evaluator,
or activation policy. It then stores the bounded immutable preparation in a separate deterministic,
non-claimable task record before any knowledge publication. After publication, that preparation
record is completed with the exact curation result before the root job settles. A hard process loss
after publication but before job settlement therefore reloads the preparation and replays only
idempotent publication; it does not invoke those semantic components again or invent another
proposal. Publication/activation receipts reconcile a knowledge commit whose acknowledgement was
lost, and the task retry settlement receipt separately reconciles a job-result acknowledgement
loss. A stale task worker can never write a terminal job result after losing its lease. As with
every remote write, process death cannot prove that an in-flight external transaction had no
effect; the preparation, completed curation result, and receipts establish the truth on replay. If
the dispatch fence exists but no preparation can be recovered, retries report the content-safe,
typed `semantic_outcome_unknown` failure and never redispatch semantic components. That uncertainty
remains retryable while another fenced process may still publish the preparation, then becomes a
terminal attempts-exhausted result under the job's finite retry policy.

A preparation keeps its candidates whole, including a `basis` and `valid_until` when they
have them, and binds them by its fingerprint. A preparation whose candidates carry either is
stored under its own contract (`cayu.knowledge-enrichment-preparation-validity.v1`); one
without them keeps the earlier contract and shape. A release from before candidates could
carry a basis can't resume such a preparation: its worker refuses the contract and fails the
job for good (`job_contract_conflict`, not retryable), even when the knowledge was already
published. So before rolling back to such a release, let the enrichment jobs in flight
finish. Jobs whose candidates carry no basis are unaffected.

`process_next(...)` returns `None` only when its execution-domain route is idle. If application
code inserts a malformed task directly on that private route, including a task without retry-series
evidence, the worker uses claim-fenced idempotent terminalization to durably fail it and
raises `KnowledgeEnrichmentJobRejected`; callers must not interpret handled invalid work as an
empty queue. `run(...)` counts that terminalized task and continues its bounded worker loop.

The default queue accepts at most 512 KiB for the complete task envelope. Its exact
curation-result envelope has a fixed 32 MiB ceiling. The same ceiling bounds the immutable
semantic-preparation task before publication: callers cannot lower the limit and risk publishing
knowledge before discovering that either durable recovery record does not fit. Before enqueue,
the queue conservatively combines the actual batch's signal fan-out with the curator's maximum
candidate batch, candidate count, evaluator-note, and metadata bounds. It rejects a request if
any result allowed by those limits could exceed the durable ceiling, and repeats that check on
load in a fresh worker. The batch is independently revalidated against the curator's signal,
source-reference, metadata, and byte limits before enqueue and again before execution. Retry
attempts are finite, one worker executes one
curation at a time, reclaim work is capped at 100 records per poll, leases are limited to
1–86400 seconds, and polling delay is greater than zero and at most 300 seconds. An empty
poll performs no generator, evaluator, policy, knowledge-store, or model call.
The enrichment retry policy accepts attempt and backoff bounds, but rejects cumulative
elapsed/token/cost fields it cannot truthfully account. Generator, evaluator, and policy
timeouts remain in `KnowledgeCuratorConfig`; any provider budget remains at the
application's actual provider-dispatch boundary. This avoids presenting a task counter as
hard authority over opaque application component calls.

The bounded request, semantic-dispatch fence, semantic preparation, and terminal result remain
ordinary task payloads. Their versioned envelopes reject unknown keys rather than silently
accepting changed durable content. They are not a new raw evidence archive. Access to them is
governed by the application's
task-store/database boundary,
while source authorization and redaction happen before submission. Applications that require a
shorter retention period should place enrichment tasks in an app-owned task-store lifecycle and
delete the root, retry-attempt, semantic-dispatch, and preparation records according to their policy
only after no replay/audit dependence remains.
Cayu does not silently prune records and this slice does not add per-job hard deletion to the
generic `TaskStore` contract. Reusing an operation ID after external deletion is the
application's explicit responsibility and no longer has Cayu's prior replay evidence.

See [`durable_knowledge_enrichment.py`](../examples/durable_knowledge_enrichment.py) for a
credential-free SQLite producer, fresh worker process, and durable pending-knowledge result.

## Derived-index identity and readiness

Every comparable durable embedding uses one immutable
`KnowledgeEmbeddingIdentity`. The identity binds the logical entry and exact
revision, optional exact chunk, projection type and the SHA-256 of the exact
projected UTF-8 text, embedding model and dimensions, preprocessing version,
generator and generator version, and index-representation version. The
projection hash is computed by Cayu rather than trusted from optional chunk
metadata. A content hash by itself is never a safe reuse key. Changing any
component creates a different projection space; an old row may remain auditable
but cannot be returned as a hit for the new identity.

`KnowledgeIndexReadiness` is a separate append-only publication sequence. A
new identity starts `pending`; the same attempt may then become `ready` or
`failed`. A retry publishes a new `pending` attempt through compare-and-swap
against the latest readiness sequence. Exact operation replay is idempotent,
while stale sequences, old attempts, and operation-ID reuse fail with
`KnowledgeIndexReadinessConflict`. Readiness publication is allowed only while
the named entry revision and optional chunk still match current canonical
state, so a slow worker cannot make an obsolete projection ready.

`read_index_readiness(...)` returns bounded, authorized event pages through a
store-owned high-water mark. `load_index_readiness(...)` resolves the latest
state for one exact identity. These are optional, non-abstract extension hooks:
lexical-only custom stores remain valid, while stores advertising semantic
search must implement equivalent identity, fencing, and readiness semantics.
Canonical knowledge commits do not claim readiness, and readiness publication
never creates or changes a canonical revision.

The built-in embedding stores consume that boundary explicitly with bounded
`process_embedding_changes(consumer_id, worker_id, limit=..., record_limit=...)`
calls. `limit` bounds canonical changes and `record_limit` independently bounds
the total chunk projections written, failed, or removed by one call. When one
change exceeds that budget, its claim is released without advancing the cursor;
the next call deterministically skips exact ready identities, retries failed
identities, and continues with the next chunk or stale-vector cleanup page.
Canonical writes first commit an outbox change
without calling an embedding provider. A worker claims the change, publishes
`pending`, commits the exact-identity vector, publishes `ready`, and only then
acknowledges the change. A crash after the vector commit leaves it invisible
behind `pending`; replay repairs `ready` without paying for the vector again. A
crash after `ready` replays without a duplicate visible projection. Provider
failures publish a non-sensitive `failed` state and can be retried through an
explicit bounded backfill.

`store_embedding_projections(...)` is the public persistence boundary for
already-computed vectors. Each submitted `KnowledgeEmbeddingProjection` binds
the vector to its complete identity plus the exact pending readiness sequence
and attempt. The store accepts it only if that identity is still current and
authorized and that pending attempt has not been superseded; stale records are
omitted from the typed write result. The caller then publishes `ready`
separately. Replaying the same attempt and vector is idempotent. Reusing that
attempt marker with a different vector raises
`KnowledgeEmbeddingProjectionConflict` and leaves the whole request unchanged;
the vector becomes replaceable only after a newer pending attempt wins the
readiness compare-and-swap. This allows an external projection service to
compute vectors without duplicating private store logic, while the built-in
workers use the same fenced path. `backfill_embeddings(...)` returns the same
portable bounded result shape for the in-memory and PostgreSQL embedding stores.
When more eligible records remain, `next_cursor` is an opaque keyset
continuation bound to the exact query, access scope, projection configuration,
and refresh mode. Pass it back as `cursor=...` to advance a large same-identity
refresh without revisiting the first page.

Semantic and hybrid reads never mutate the index. Each result carries
`KnowledgeIndexCoverage` for the exact eligible chunk set and complete
comparable projection space: model, dimensions, preprocessing, generator, and
index representation; ready vectors, pending or missing projections, failed
attempts, and the greatest matching readiness sequence. `complete` is true only
when every eligible record is ready.
Keyword lanes remain available during partial semantic coverage, but callers
can distinguish that result from a complete semantic search.

PostgreSQL materializes the complete readiness identity as typed columns for
bounded coverage and rebuild scans. Each vector row also records the exact
pending readiness sequence and attempt that accepted it, so a stale batch
cannot masquerade as the current write. Projection attempts are append-only
within an identity. Current search resolves the newest accepted vector no later
than the current READY event, while frontier search resolves the newest accepted
vector no later than the READY event at its captured sequence. A newer refresh
therefore cannot replace or hide the projection selected by an older frontier,
including across a crash between vector commit and READY publication. HNSW
indexes are partial to one complete compatible projection space, with separate
current-projection and historical-frontier graphs so retained attempts cannot
degrade ordinary current-search candidate budgets. Vectors from different
models, generators, preprocessing versions, dimensions, or index representations
never share an ANN graph. Schema validation rejects a cross-space HNSW index.
Projection publication locks the corresponding readiness-current rows before
acceptance and activation. New attempts enter as historical rows, and a partial
unique index enforces at most one current projection per complete identity even
under concurrent refresh and readiness publication.

Breaking schema revision 44 historically added the readiness event log and
current pointer while preserving revision-43 canonical state. Pre-identity
vector rows were deliberately discarded as rebuildable derived data. Current
revision-60 startup does not use that preservation path for a populated
pre-60 knowledge store.

Evidence prefixes and multi-entry expiration changes use the same scalar
identity ordering in every built-in backend. SQLite makes its binary collation
explicit and PostgreSQL uses the portable `C` collation, so bounded reads and
bulk cleanup do not change with the database locale.

Canonical entry IDs are limited to `MAX_KNOWLEDGE_ENTRY_ID_BYTES` UTF-8 bytes
and canonical chunk IDs to `MAX_KNOWLEDGE_CHUNK_ID_BYTES`. The same limits apply
to every receipt, evidence, and change reference, keeping identity behavior and
indexed storage portable across the in-memory, SQLite, and PostgreSQL backends.

Breaking schema revision 43 historically installed the evidence, change, and
consumer tables and the exact chunk-owner key used by evidence foreign keys.
That transition did not fabricate evidence or historical change events. It is
not a compatibility promise across the later revision-60 clean break.

## Revision-schema reset policy

The revision-first knowledge schema at database revision 42 is a deliberate
breaking contract:

- fresh databases and completely empty legacy knowledge tables may initialize;
- populated mutable-knowledge tables require an operator-approved database
  replacement/reset;
- startup and migration must not infer revision 1, silently delete knowledge,
  shadow-write, fall back to mutable reads, or expose a revision-optional API.

`require_empty_knowledge_revision_transition(...)` is the content-free decision
primitive used by each backend migration. The backend supplies the complete
required table set and population evidence. An incomplete inspection fails; any
populated table raises `KnowledgeRevisionResetRequired` before schema, data, or
migration-ledger mutation. The empty transition installs immutable entry
revisions, revision-bound chunks, and a current-revision pointer atomically.
Normal startup validates the complete authoritative revision layout, including
table columns and types, keys and revision bounds, foreign keys, the current
revision view, FTS structures, and required indexes. A recorded revision-42
database with a missing or conflicting object fails before serving traffic.
Revision 60 applies the same fail-before-DDL rule to every populated pre-relation
knowledge schema. Empty old schemas are replaced atomically with the relation-aware
outbox; populated schemas require an explicit application-owned replacement.

## Deterministic weighted rank fusion

`WeightedReciprocalRankFusion` is the versioned reference strategy. Each enabled
channel supplies a bounded ranked list with exact typed canonical identity,
representation, content hash, index version, truncation/continuation evidence,
raw diagnostic score, explanations, and normalized deterministic features.

For candidate `c`:

```text
score(c) = Σ channel_weight / (rrf_k + best_rank_in_channel)
           + Σ feature_weight × normalized_feature_value
```

Raw BM25, cosine, and provider scores remain diagnostics and never enter this
formula. Duplicate representations collapse to one canonical revision and one
contribution per channel while retaining every match. Channels and arithmetic
are evaluated in sorted order. Ties resolve by score, best rank, channel count,
then `(record_type, record_id, revision)`.

The configuration records a caller-owned version, strategy version, weights,
`rrf_k`, feature adjustments, per-channel candidate ceiling, fused-head limit,
and a canonical SHA-256 fingerprint. Construction rejects numeric values that
cannot enter that canonical durable representation, so every accepted
configuration is immediately fingerprintable. Weight maps remain deeply
immutable after construction, and updated model copies pass through the same
validation before receiving a new fingerprint. The result records channel/index
coverage, candidate/omission counts, truncation reasons, and continuation
availability. Inputs that omit a configured channel, add an unconfigured channel,
exceed a budget, duplicate a rank, or disagree on canonical feature values fail
closed.

## Current question resolution (v2)

Automatic recall no longer expands queries based on whitespace length. The fixed
`cayu.query_resolution.v2` resolver recognizes a bounded set of explicit follow-up
cues (English, Spanish, French, Russian, and Chinese regression examples). It
appends at most 2,048 UTF-8 bytes from the latest `user: ` context item, or explicit
caller work context when no user antecedent exists. Assistant text and untagged
conversation never supply terms. The complete current query comes first within
the existing 8,192-byte query ceiling. A missing or oversized antecedent remains
`insufficient_context`; unknown cues conservatively use the current query alone.
This is a deterministic heuristic, not a general multilingual intent classifier.

The resolver version participates in situation and automatic-context configuration
fingerprints. Durable receipts record the context-use decision, source, byte count,
and query/context clipping flags without copying private query text. The existing keyed situation
fingerprint binds current intent; retry/recovery retains the committed projection.
Generated automatic-context policies inherit this resolver and its configuration
identity. Custom callers now need `user: ` role tags for conversational antecedents;
explicit `work_context` remains supported. Scope and admission are independent.

### Shipped relevance eligibility

Generated projects select `cayu.query_concepts.v5` with calibration
`standard-local-recall-query-concepts-v6`. Rank fusion still orders candidates;
rank, list population, ties, repeated words, and channel agreement cannot establish
eligibility. The gate compares unique normalized current-query concepts against
bounded authorized candidate text and its revision-exact knowledge title (up to
1,024 UTF-8 bytes, included in the candidate admission byte limit): one exact
concept/identifier, or at least two
concepts covering 60% of a multi-concept query. The versioned vocabulary includes
limited release/rollback, authentication, and timeout paraphrases, plus cache,
retry, and bucket inflections. Exact path and hyphenated identifiers are not
stemmed.

V5 keeps internal ASCII and curly apostrophes within one lexical unit, so
`project's` cannot manufacture a separate `s` concept to complete a phrase.
Alphabetic possessives normalize to their base word (`project's` → `project`);
other contractions remain single units rather than expanding into independent
evidence. Alphabetic `'s` is stripped uniformly, without distinguishing possession
from contractions such as `server's` meaning "server is".
Standalone `S` remains a concept. Compound identifiers and paths are not stemmed.
The same tokenization applies to query, body, and title, for both coverage and
phrase support. Sentence/line and delivery boundaries remain unchanged.
This is a lexical correction, not a stale-knowledge or project-applicability
classifier. Existing v1–v4 policies retain their behavior and text identities;
select v5 explicitly to upgrade an existing application and recalibrate it.

V3 also accepts an exact contiguous phrase of three **distinct** normalized
concepts shared with the candidate body or title. This allows a specific topic
such as "release rollback procedure" to remain relevant when a user also asks
for JSON, a brief answer, or abstention. Sentence/line boundaries and a fixed
set of delivery/schema words (including `return`, `JSON`, `keys`, and `status`)
break phrases. Commas also break phrase windows, but preserve an ongoing delivery
classification: "write short, clear complete sentences" remains one excluded
instruction. A sentence, semicolon or line boundary resets that classification.
Boundaries include Unicode line separators and common full-width sentence
punctuation, not just ASCII newlines. For the additional phrase path,
recognized English delivery clauses are excluded in full: a leading imperative
and style/format descriptor (such as "be concise and clear" or "answer in short
simple sentences"), or a supported no-guessing prefix. Appended delivery commands
introduced by `and`, `then`, `also`, or `please` exclude the rest of that clause
without discarding the preceding factual topic. These exclusions apply
only to the query and do not remove material from the model's context. A format
word later in a factual clause, such as "return the approved maintenance window
in JSON", does not by itself exclude that clause. Title and body cannot be
joined to manufacture a match. Repeated
words, two-concept overlap, and matching formatting instructions do not supply
this additional signal. Receipts distinguish it as `query_phrase_support`.
The original 60% whole-query rule and all score, scope, freshness and byte
limits still apply to their respective paths. Phrase matching is a bounded
linear text scan, with no model call or embedding requirement.

The delivery vocabulary and prefixes are fixed, bounded heuristics, not complete
natural-language instruction detection. This is a relevance heuristic, not an
instruction parser, entailment check,
contradiction detector or general semantic-confidence estimator. It can support
one topic within a multi-topic request; it does not prove every requested
constraint is satisfied.

V4 retains the whole-query rule but allows ambiguous schema words (`key`,
`status`, `field`, `string`, `object`, and `value`) in factual phrases,
such as "artifact signing key alias". A phrase made entirely of those schema
words still cannot supply the additional signal. Literal markers such as `null`,
`known`, and `unknown` remain barriers. Recognized delivery commands,
including explicit object/field declarations and `use status
known/unknown/null/true/false`, are excluded even without an explicit connector.
Style imperatives are not classified at arbitrary interior query positions.
Inline `in/as/using JSON/YAML/XML/Markdown` ends the factual phrase portion only
when it denotes a delivery suffix (a terminal format, `only`, or `with keys/fields`),
not a technical subject such as JSON schema validation. This is a bounded
English heuristic, not general schema or instruction parsing. It neither
introduces semantic admission nor interprets negation or applicability.

`cayu.query_concepts.v1`, `v2`, and `v3` retain their original
vocabulary, behavior and policy identities. Existing applications opt into v4
with a new calibration name; captured old policies are not silently reinterpreted.
Re-anchoring's separate mandatory v2 gate is unchanged.

Lexical-only defaults remain useful. Supported semantic/hybrid hits use the same
text gate; raw embedding scores are never interpreted as universal confidence.
Semantic-only paraphrases outside the vocabulary can remain unadmitted. Missing
query evidence is explicitly insufficient. Timeout, unsupported semantic search,
and partial index coverage remain separate source diagnostics and do not veto
well-supported lexical evidence or promote weak matches. The gate uses the current
query plus an explicitly resolved user antecedent for genuine follow-ups.
Unresolved or clipped input remains insufficient evidence. Older assistant text
cannot become relevance evidence.

Existing custom policies retain `rank_only.v1` behavior and their policy fingerprint
unless they explicitly opt into the new relevance policy with a new calibration
name. The gate also binds its Unicode text-semantics version and rejects a captured
configuration from another Unicode version. Captured results without a current
query are insufficient under the new gate.
Admission diagnostics and durable receipts retain bounded candidate identities,
eligibility reasons, and final outcomes, separate from source coverage. Scope,
lifecycle, expiration, currentness, and revision checks still occur in retrieval.

Work remains bounded by the existing candidate and text ceilings (at most 100
candidates, 128,000 UTF-8 bytes per candidate and an 8,192-byte current query), with
no provider calls. Local tests exercise in-memory and SQLite stores, generated
configuration, deterministic replay, weak hybrid agreement and semantic timeout.
These are focused regression controls; broader held-out quality and real embedding
provider effectiveness require separate evaluation.

### Compact automatic-memory presentation (v2)

The model receives focused text and bounded offer previews, typed source references,
exact read arguments, completeness flags, and source coverage notices. Every value
remains untrusted reference evidence. Knowledge references use the existing
`read_knowledge` arguments (`entry_id`, exact `revision`, and `chunk_index` for
chunks); transcript references keep session/index/text-part semantics.

An offer preview is the first at most 240 UTF-8 bytes of the already authorized
candidate representation, with a completeness flag. No current-revision lookup,
title fallback, or extra store read occurs. Missing descriptions are explicitly
unavailable. The offer ticket and frozen projection bind the preview, and the
normal redactor and escaping run before provider exposure. Full hashes, scores,
channel matches, selection reasons, and configuration fingerprints remain in the
durable audit data. Per-item exposure hashes cover the exact escaped rendered JSON;
the receipt-to-manifest HMAC and complete composition fingerprint remain enforced.

There is one renderer/composer: its compact view is derived deterministically from
the frozen audit projection. Presentation v2 changes the configuration identity and
automatic-recall checkpoint version to 3. Old frames fail closed under the existing
schema transition policy; retry/recovery of current frames retains the exact output.
Context pressure and provider counting consume the rendered envelope.
