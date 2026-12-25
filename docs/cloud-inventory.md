# Tools, knowledge and use reported to Cloud

When its server starts, a Runtime that Cayu Cloud deployed tells Cloud which tools
and knowledge the running Release has, then reports how often its specialists use
them. This is the Runtime side of Cloud's **`cayu.agent-registry/v1`** contract
(`docs/contracts/agent-registry-v1.md` in the Cloud repository). Cloud shows what
the Runtime sends on the Agent's Tools and knowledge tab.

`/cloud/contract` also lists `tool_knowledge_registration` and
`tool_knowledge_usage` in `features`; an older Runtime that lacks them never
registers.

## Enrollment and lifetime

Cloud binds these variables on the Agent's web process:

| Variable | Meaning |
| --- | --- |
| `CAYU_CLOUD_API_URL` | HTTPS Cloud API base URL |
| `CAYU_CLOUD_APPLICATION_ID` | The Agent's id in Cloud |
| `CAYU_CLOUD_REGISTRY_TOKEN` | The Agent's own registry credential (`cayu_reg_…`) |
| `CAYU_RELEASE_ID` | The running Release; `CayuApp(release_identity=...)` also works |

Without the registry token, nothing is started. With it, a missing or invalid URL,
Agent id or Release fails server startup. The token works only on this Agent's
registry write routes and reads nothing; it is separate from the sandbox token,
the Cloud reader's token and the Developer dashboard login.

`create_server`, `mount_cayu` and `cayu serve` own the reporter's lifetime. A
custom host can enter `cayu.cloud_inventory.cloud_inventory_lifespan(app)` after
registering its specialists and before serving work, and exit it before closing
the app's stores. Pass `project_root` so project tools are classified correctly;
`cayu serve` passes its resolved project root. Environment factories are not
materialized for discovery.

The reporter registers at once, then reports use every 30 seconds, draining a
backlog without waiting. Network and server failures log one content-free warning
and retry after 30 seconds without stopping agent work. When Cloud refuses the
credential, the Agent or the registration itself (401, 404, 413 or 422), the
reporter logs a warning and stops until the service restarts. Shutdown cancels it
before the app closes. Requests have a 10-second timeout, ignore proxy variables
and never follow redirects.

The reporter registers again when what it would register has changed: a scoped
store built since, or an entry added, edited, approved, archived or expired. After
each 30-second wait (never while draining a backlog), and before that pass's usage
report, it checks cheaply first: the session store's newest event sequence, then the
stores registration reads and each store's `KnowledgeStore.newest_change_sequence()`,
one indexed read per store. Every write to
an entry, a person's review approval included, adds to the store's change log, so the
knowledge is listed again only when that check moved or a reported entry's
`expires_at` has passed; an unchanged app lists no knowledge. A write in a scope
registration doesn't read moves the sequence too and costs one listing that sends
nothing. The tools, settings schema and slots are compared in memory. The reporter
sends the registration only when it differs, without the cursor fields, from the last
one Cloud accepted. A failed registration is retried on the next pass.
Reports stop at the event sequence read before the last check: a lookup is recorded
after the entry it names was written, so every event up to there names only knowledge
that check could see, and a later lookup of a new entry waits for the next check
instead of being counted against a registration that leaves the entry out. A Release
that isn't current reports without that stop, since it doesn't register changes.
Registering again doesn't move the store's usage cursor: the body carries no
`replaces_cursor`, so Cloud keeps the cursor and answers it. Cloud keeps one
registration per Release, the last one sent, so processes of one Release whose
knowledge differs (each built different scoped stores) show the knowledge of
whichever registered last. A custom knowledge store that doesn't override
`newest_change_sequence()` is checked by reading its newest change through
`read_changes`; one whose `read_changes` isn't implemented is listed again only
when another store's check moves.

## Register

`PUT {CAYU_CLOUD_API_URL}/v1/applications/{application_id}/agent-registry/releases/{release_id}`

The body (`cayu.cloud_inventory.CloudRegistration`) names the Runtime version,
`store_id` (the session store's identity from `SessionStore.read_store_identity()`,
left out when the store has none, such as a database still at storage revision
124), `start_cursor` (the newest event sequence in the session store when the
process started, or, when it registers again, where its own reports reached), the
specialists, the tools and the knowledge entries. Cloud keeps a usage cursor for
each session store of the Agent and answers with the registering store's, which the
reporter then follows. The same store registering again keeps its cursor; a store
Cloud has no cursor for (an in-memory store after a restart, a replaced database)
starts at its `start_cursor`. If the store's identity changes under a running
process, the reporter registers the new store, counting from its newest event.

The body also carries `settings_schema`, the Release's managed settings schema
(`cayu.managed-settings-schema/v1`, see [managed-settings.md](managed-settings.md)).
If Cloud refuses it with 422, the reporter logs a warning and registers again
without it for the rest of the process's life.

When the Release declares model slots (`CayuApp.require_model`), the body carries
`model_slots`, `[{"name", "default", "label"?}]`; it is left out when there are
none. Cloud answers 422 `model_slots_invalid` for slots it refuses, or
`settings_schema_invalid` with the slots' refusal in `detail.also` when it refuses
both; either way it keeps the rest, and the reporter registers again without what
it refused for the rest of the process's life. An unnamed 422 leaves out the model
slots first, then the settings schema. See [Model slots](cayu-cloud.md#model-slots).

When the Release declares connection slots (its agents' toolkit tools, or
`CayuApp.require_connection`), the body
carries `connection_slots`, `[{"name", "connectors", "scopes", "description"?,
"events"?}]`; it is left out when there are none. A slot's `events` are those its
`on_connection_event` handlers take, and only a slot with handlers carries them. Cloud
answers 422 `connection_slots_invalid` for slots it refuses (or names that refusal in
another part's `detail.also`) and keeps the rest. A Cayu Cloud from before slot events
refuses slots that carry them for that unknown field; the reporter then declares the
slots without their events for the rest of the process's life and logs a warning naming
the slots whose connection events that Cloud won't send. A Cayu Cloud from before connection slots (or model slots) refuses the whole
registration for the unknown field, `registration_invalid` on `registration` with a
message naming it; the reporter then registers again without the field it names, and
raises such a refusal that names none it sent. Either way it
leaves them out for the rest of the process's life, so after Cloud is upgraded under a
running Agent its declarations appear only once the Agent restarts. An unnamed 422
leaves out the connection slots before the model slots. See
[Connection slots](cayu-cloud.md#connection-slots).

A slot that `require_connection` gave `settings` carries that JSON object as `settings`. Cloud
refuses settings with `connection_slots_invalid`, either for the unknown field `settings` or with
`detail.field` naming a place in them (`connection_slots[0].settings.topics`). The reporter then
leaves out every slot that has settings for the rest of the process's life, logs a warning naming
them, and keeps the other slots.

Each tool is reported once by name, with every specialist that has it, its
declared description, effect, approval and source:

- `approval` comes from the manifest's static policy coverage: `never`
  (allowed), `always` (approval required), `sometimes` (the policy decides per
  call), `blocked` (denied) or `unknown`.
- `source.kind` is `agent` for the project's own tools, `cayu` for built-in
  tools, `package` with the installed distribution and version for a tool from
  another package, `mcp` with the configured server name (not its URL, command,
  environment, credentials or instructions), `provider` for a model provider's
  hosted tool, or `unknown`.
- If specialists disagree about a same-name tool, approval and source become
  `unknown` when those fields differ, the most consequential declared effect is
  retained, and differing descriptions are omitted.
- An MCP tool's own description is sent, without the server instructions Runtime
  adds for the model. Argument schemas are not sent.

An entry is reported when it is active and unexpired, has shared visibility
(global, organization, project or workspace) and was not written by Cayu's curator
or knowledge maintenance, whichever kind of actor created it. An entry a specialist
(a model) created is reported only when its current revision was activated by a
person's review approval: its activation receipt records a review approval for that
exact revision.
A revision that a person's keep of a proposed correction published has no receipt of
its own and counts on the keep's: the proposal's review approval, named by the
operation the revision records, must be of a correction of the revision just before,
by the person the revision names as its editor, with the revision's own title, kind
and text. A store bound to a scope reads that receipt through the scope's review scope,
since the applied proposal is archived.
An edit, a check's or a model's correction published without review, and an archive
and restore each write a revision no review approved.
A specialist's note that automatic governance
(`KnowledgeGovernanceMode.AUTONOMOUS` or `POLICY_AUTOMATIC`) made active, a later
revision no review approved, and any model-written entry in a store that keeps no
activation receipts are never sent, and their lookups are not counted. Pending
proposals, per-user, per-session and per-task entries, and archived, deleted or
expired entries never leave the Runtime. For each reported entry Cloud receives its id,
title, kind, update time and the kind of actor that created it (`created_by`:
`app`, `user`, `model` or `system`), never its text, previews, labels, sources,
metadata or who wrote it.

Registration reads the app's knowledge store under the app's knowledge scope, each
store the app built with `ApplicationStores.knowledge_store_for(scope)` under the
scope it is bound to, and statically registered environments' stores under theirs;
it does not elevate them. The app reaches its scoped stores as
`app.application_stores`, so they are listed only when the `ApplicationStores` was
handed over in `owned_resources`. A store built after the server started is listed
when the reporter next checks for changes. Cloud keys entries by id, so an id found in more than one store
is reported once, from the first store that holds it, and only that store's
namespace counts its lookups.

Cloud refuses values over its limits instead of truncating them, so Runtime fits
the body first: at most 100 specialists, 500 tools and 500 entries (`truncated`
is set when more entries qualify), descriptions cut to 2,000 characters and titles
to 300, and a body under 1 MiB. It drops entries before shortening descriptions,
then keeps only the largest prefix of tools that fits if specialist associations
still exceed the byte limit. Usage is counted only for the transmitted tools.
Workload secrets and the registry token are redacted before normalization or
truncation. Tool names and entry ids containing secrets are omitted rather than used
as usage identifiers.

## Report use

`POST {CAYU_CLOUD_API_URL}/v1/applications/{application_id}/agent-registry/releases/{release_id}/usage`

A report (`CloudUsageReport`) counts the events with a sequence in
`(after, through]`, where `after` is Cloud's cursor. It holds totals, never
events: `calls` (completed or failed tool calls), `failures`, `approved` and
`rejected` (people's approval decisions) and the last use per tool, and `lookups`
and the last use per knowledge entry. Use is counted only for the tools and
entries this Release registered, so the body is bounded by the registration and
the ids of unregistered entries never leave the Runtime. Provider-hosted web
searches count terminal calls, with failed calls also counted as failures.

Knowledge lookups count each distinct entry one search returned. Both
`search_knowledge` and automatic knowledge recall record content-free
`knowledge.lookup` events with only the namespace, the entry ids and the revision
returned for each. Application tools that search a store themselves can call
`await cayu.knowledge.usage.record_knowledge_lookup(namespace, entry_ids,
revisions=...)` after a search; outside a Runtime context it does nothing. Pass only
returned ids and revisions, never queries or text. Cloud receives the ids only.
A lookup also names the revisions it put in front of the model (`shown_ids`), which
`read_knowledge`, `list_knowledge` and `find_knowledge` record too; those count toward
[rejected work](memory-foundation.md#what-the-model-was-shown), not toward use here.

Each report names the same `store_id` as the registration and is counted against
that store's cursor, so every event is counted once across retries, restarts,
several processes, rollouts, and session stores that start over or run side by
side. When Cloud answers 409:

- `usage_cursor`: another process moved the cursor; the reporter counts again
  from `detail.cursor`.
- `store_not_registered`: Cloud keeps no cursor for this store (it drops one
  silent for 30 days); the reporter registers again, starting where its reports
  reached.
- `not_registered`: the reporter registers again.
- `release_not_current`: a newer Release counts the Agent's use; the reporter
  backs off and tries again later without registering again.
  It doesn't register again for a change either, so an older Release still running
  during a rollout that has been told doesn't take counting back. An older process
  that has reported nothing since the newer Release started can't know, and may
  register one change; the newer Release's reports are then refused until it takes
  over (Cloud lets it once the older one is silent), and it registers again then. Once
  its reports are counted again, a Release registers again on its next pass.

A database restored from a backup keeps its `store_id`, so Cloud's cursor can be
past the store's newest event. When the reporter finds nothing to report and
Cloud's cursor is beyond the newest event in its store (read after Cloud answered
it), it registers again with `replaces_cursor` set to that cursor and
`start_cursor` at its newest event, and Cloud moves the cursor back if it still
holds that value and hasn't replaced it before. The same covers a store without an identity that started over
below Cloud's cursor. A store without an identity that starts over above Cloud's
cursor can't be told apart from the old one; migrate it (`cayu storage migrate`)
to count it exactly.

Retained history bounds what can still be counted: deleting sessions or events
before they are reported removes their use.
