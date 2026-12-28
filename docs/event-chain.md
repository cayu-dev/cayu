# Event chain

A session's events are the record of what an agent did: every model step, tool
call, approval and policy decision. The SQLite and PostgreSQL session stores
chain-hash each session's events as they write them, so a later check can show
whether that record was changed after it was written. The chain is always on;
there is no setting.

## What is hashed

Each stored event carries `chain_hash`: the SHA-256, as 64 lowercase hex
digits, of one canonical JSON text holding the previous event's chain hash and
this event:

```json
{"event":{"agent_name":…,"environment_name":…,"file_attachment_attestations_runtime_owned":false,
"id":…,"input_contract_runtime_owned":false,"interaction_id":…,"payload":{…},
"session_id":…,"timestamp":"2026-01-01T00:00:00.000000+00:00","tool_name":…,
"type":…,"workflow_name":…},"prev":"<previous chain hash>","v":1}
```

The text is `json.dumps(value, sort_keys=True, separators=(",", ":"),
ensure_ascii=False, allow_nan=False)` encoded as UTF-8: keys sorted, no spaces,
non-ASCII characters as themselves. The timestamp is in UTC with microseconds.
The two `*_runtime_owned` flags are the authority the store's ingestion
recorded for the event's input contract and file attestations. The first event
of a session chains from 64 zeros.

Two kinds of stored event are changed on purpose after they are written, by
retention compaction ([Storage retention](storage-retention.md)), and the chain
is defined so neither breaks it:

- `model.text.delta` and `model.thinking.delta` events are not chained: they
  carry no chain hash and are skipped. Compaction deletes them. The
  `model.completed` event that ends each model step is chained.
- Compaction replaces the `result.content` of a `tool.call.completed` or
  `tool.call.failed` event with a marker naming the content's size and
  SHA-256. The hashed text always holds that marker in place of the content,
  so the content is chained through its SHA-256 and the event's hash is the
  same before and after compaction.

A fork starts its own chain: its first event chains from its parent's latest
chain hash at the moment of the fork, and the fork records the parent session
and that event's sequence.

SQLite's `prune_events` deletes old events. The chain then starts from the
hash of the last pruned event, so the events after it still verify; events at
or before that point that pruning kept are reported as before the chain's
start.

`EventChainHead.pruned_through` is that last pruned event's sequence, and None for a
session whose start nothing was pruned from. Events without a hash (streamed text and
thinking deltas, and those from before chaining) leave no such record when they are pruned.

Events written before the store reached the chain's storage revision carry no
hash. A session's chain starts at its first event written after the revision,
and verification reports the earlier events as before that start.

## Verifying a session

```bash
cayu session verify-chain SESSION_ID                       # the project's store
cayu session verify-chain SESSION_ID --sqlite data/cayu.db
cayu session verify-chain SESSION_ID --application NAME    # a Cayu Cloud Agent
```

The command walks the session's events in sequence order, recomputes each
hash and compares it with the stored one, then compares the last with the
session's recorded latest hash. It exits 0 when the chain holds and 5 when it
does not. The same check is `GET /api/sessions/{session_id}/chain` on a Cayu
server and `verify_event_chain(session_id)` on the SQLite and PostgreSQL
session stores. Verification is its own read; reading events never checks the
chain and costs nothing more.

The answer names:

- `holds`, and when it does not, `broken`: the first event `sequence` where the
  chain breaks and the `reason`:
  - `changed`: the event, its position, or an event before it differs from
    what was chained. An edited event breaks at itself; a removed event breaks
    at the next one; two swapped events break at the first.
  - `unchained`: an event after the chain's start has no hash, as one written
    by a Cayu that predates the chain.
  - `unreadable`: the stored event can no longer be decoded.
  - `missing`: the session's recorded latest event is gone.
  - `head`: the recorded latest hash does not match the events.
- `checked`: how many events were recomputed.
- `starts_after_sequence`, `uncovered` and `start_hash`: events at or before
  that sequence are not covered (written before the chain, or kept by
  pruning), how many there are, and the hash the chain starts from.
- `sequence` and `chain_hash`: the last verified event and the hash
  recomputed there. `--through-sequence N` (`through_sequence=N`) stops the
  walk at event N, to compare its hash with one recorded elsewhere.
- `fork_parent_session_id` and `fork_parent_sequence` for a fork.

Sequences are the event sequence numbers `cayu session events` shows.

## Keeping the latest hashes outside the store

Something outside the Agent's database keeps the hashes by reading them:

```bash
cayu session chain-head SESSION_ID          # one session
cayu session chain-heads                    # every session, from the start
cayu session chain-heads --after CURSOR     # those whose hash changed since
```

On a Cayu server these are `GET /api/sessions/{session_id}/chain/head` and
`GET /api/event-chains?after=CURSOR&limit=N`; on the stores,
`read_event_chain_head(session_id)` and `list_event_chain_heads(after=..., limit=...)`.

A head names the session's latest chained event `sequence` and its
`chain_hash`, with `start_hash`, `starts_after_sequence` and, for a fork, its
parent. A listing returns `heads` (each `session_id`, `sequence`,
`chain_hash`), oldest change first and each session once with its latest
hash, then `next_cursor` and `has_more`. The cursor is opaque; pass
`next_cursor` as `after` to continue, and keep it for the next read: it is
returned on an empty page too, so a reader that polls never lists a change
twice or skips one. A listing reads one index of one row per session, however
many events the sessions hold. On PostgreSQL it reads only up to the sequence
every committed transaction has reached, so a session whose events are still
committing appears on a later page.

`limit` is at most as many heads as fit in the largest answer the Cayu client
reads from an Agent (64 MiB): each head takes at most
`2 × 2048 + 64 + 20 + 46 = 4226` bytes of JSON (a session id of at most 2048
bytes, each escaped to at most two, the hash, the sequence and the item's keys).
A reader that relays answers under a smaller cap asks for its cap divided by
4226.

A session export (`cayu storage export`) names the chain hash it was taken
at: its `snapshot` carries `chain_hash` and `chain_sequence`, those of the last
chained event it holds.

## What the chain shows, and what it does not

The chain detects an edit, a removal or a reordering of stored events by
anyone who does not recompute it. It does not stop someone with write access to
the database from rewriting the events and recomputing every hash after them:
the hash and the canonical text are public, and nothing secret goes into them.
What closes that is a copy of each session's latest hash kept where the
Agent's database credentials cannot write: once a hash has been recorded
outside, a rewrite of anything before it no longer matches. Events written
after the last outside copy are covered only by the chain in the database.

The chain covers each event as reads return it. It does not cover the
transcript, checkpoints, the session row, or columns the stores keep beside
the event to index or project it (PostgreSQL's `payload` copy, the
pending-action and trace projections); those are derived from the event and
are not the record. Deleting a whole session deletes its chain with it.
