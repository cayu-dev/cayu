# Connector toolkits: Slack, Snowflake, SAP and GitHub

`cayu.connectors` has ready tools for an application's connections. Each toolkit calls its
connector through a connection slot ([Connections](cayu-cloud.md#connections)),
so the Agent never holds the credential: on Cayu Cloud every call goes through the connection
broker, which attaches the Organization's credential and applies its rules.

```python
from cayu.approvals import ToolArgumentReview
from cayu.connectors import slack, snowflake

app.register_agent(
    spec,
    tools=[
        *slack.tools(slot="slack", include_writes=True),
        *snowflake.tools(slot="warehouse", write_slot="warehouse-write", include_writes=True),
    ],
    tool_policy=slack.approval_policy(snowflake.approval_policy()),
)
review = ToolArgumentReview({**slack.review_fields(), **snowflake.review_fields()})
```

`tools()` answers only the read tools unless it is given `include_writes=True`; give the write
tools with the toolkits' `approval_policy()`, as above, so a person approves each write.
`snowflake_query` uses `slot` and `snowflake_execute` its own `write_slot` (default
`snowflake-write`): bind `slot` to a connection whose Snowflake role can only read, and
`write_slot` to one whose role can write. A team may name the same slot for both. Slack keeps one
slot: the broker already checks each method against the binding's scopes.

Each toolkit's tools declare the slots they call through, so registering them is all it takes
for Cayu Cloud to offer those slots when an admin binds the Agent's, with the toolkit's
connectors and the scopes the chosen tools need
([Connection slots](cayu-cloud.md#connection-slots)):

| Toolkit | Connectors | Scopes the tools need |
| --- | --- | --- |
| `sap` | `sap`, `sap-certificate`, `sap-sandbox` | each named read's service (`API_SUPPLIERINVOICE_PROCESS_SRV.read`, ...); `sap_read` names none |
| `slack` | `slack` | `channels:read`, `channels:history`, `users:read`, `users:read.email` (looking a person up by email); writes add `chat:write` |
| `snowflake` | `snowflake` | none (the role decides); `write_slot` is declared for `snowflake_execute` |
| `github` | `github-app` | `metadata:read` and each tool's permissions (`github_read_pull` also `contents:read` and `actions:read`, `github_list_pulls` also `actions:read`); the write tools' on `write_slot` |

The email toolkit, for the Agent's own address, has [a page of its own](agent-email.md).

When tools of several toolkits share a slot, the declaration takes their scopes together, the
connectors they all accept and the description of the first tool registered with it, unless
`require_connection` gives one. Toolkits whose connectors share none can't share a slot.

Only a slot the application calls through a `ConnectionClient` itself needs
`app.require_connection(...)`; it can also give a toolkit's slot a description or other
connectors:

```python
app.require_connection("erp", description="Supplier invoices to reconcile")
```

It is also the only place that gives a slot `settings` for its connector; a tool whose slot
carries some is refused.

A package's own toolkit declares its slots the same way: set `Tool.connection_slots` to a
`cayu.connections.ConnectionSlot` on each tool it returns.

## Restarting with pending work

The built-in toolkit tools and their approval policies declare stable behavior identities.
Keep the same tools, connection slots and options when restarting a worker with pending
approvals. A session saved before its tools had stable identities can still be refused
after an upgrade. Finish those approvals with the original worker before replacing it.

## Connector package tools

Provisional ([stability](stability.md)). A connector package in Cayu Cloud can define its Agent
tools itself. Cloud runs them on the slot's binding, through the same broker rules, so a new tool
or a fix needs no `cayu` release. One generic adapter serves every such package:

```python
import cayu.connections as connections

app.register_agent(spec, tools=connections.tools("ramp"))
app.register_agent(other, tools=connections.tools("ramp", "examplechat", writes=True))
app.register_agent(eu, tools=connections.tools("ramp", slot="ramp-eu"))
```

`tools(*toolsets, slot=None, writes=False)` names toolsets, not connectors: one toolset serves
each of its connectors (`ramp`, `ramp-sandbox`). Its tools declare the toolset's `default_slot`
with the toolset's connectors and the scopes the chosen tools need; `slot` names another, for one
toolset per call. On the default slot the tools keep the package's names; on another, the slot
names them (`ramp-eu`: `ramp_eu_list_bills`), so two slots of one toolset can serve one Agent.
Only the tools without an effect come unless `writes=True`. A tool with an effect asks for a
person's approval itself, with the package's reason naming its arguments (`Post a message to
C0123.`). Each argument is quoted printable and short; a list shows its items joined with ", ",
`(none)` when empty, and when the items don't all fit, every one that does in full and how many
more (`Send an email to ana@example.com, ben@example.com and 12 more`), so the approver always
sees that recipients are left out; an object, or a list inside a list, is quoted as compact JSON.
`register_agent` puts every tool's `Tool.approval_reason` under the Agent's
`tool_policy` as an `ApprovalFloorToolPolicy`, so there is no `tool_policy=` line to write and
`cayu check` reads the writes as guarded. What the Agent's own policy denies stays denied.

Call `tools()` where the application registers its agents: it reads each catalog once,
synchronously, before it returns, with a client of its own, so it never uses the caller's event
loop and works at import or in a factory a command builds inside its own loop. Each tool is a
`ConnectorPackageTool`. A process reads each toolset once, from the first source that applies:

1. `CAYU_CONNECTOR_TOOLS=snapshot`, for tests and CI: the project's saved snapshot, else the
   cached copy, with no network. The tools are declared as Cloud last described them and answer
   `no_connection_client` when run.
2. `CAYU_CONNECTIONS_URL` and `CAYU_CONNECTIONS_TOKEN`, which Cayu Cloud sets for the Agent: the
   Agent's routes, and each run uses its own binding.
3. The context `cayu cloud` commands use (`CAYU_CLOUD_API_KEY`, the selected context or the
   saved login): the catalog as you read it, and each run uses the binding of the Agent the
   project's `cayu-cloud.toml` names (`application`), recorded as a local run by you. A project
   that names no Agent still loads the tools; their runs answer `connection_unbound` with the
   bind command; an Agent Cloud doesn't know answers `agent_not_found`, and a name several
   Agents answer to `agent_ambiguous`. Each read refreshes
   a copy in your cache directory, never in the project. When Cloud is unreachable, times out or
   answers 5xx or 429, also as it is asked about the Organization `CAYU_CLOUD_ORGANIZATION`
   names, or the saved login can't be refreshed or the API key file read, the tools
   come from the saved snapshot, else the cached copy, with a warning naming it, and still run
   through Cloud once it answers and you are signed in again.
4. Offline, with no credential: the saved snapshot (`cayu cloud connectors tools TOOLSET --save`
   writes `.cayu/connector-tools/TOOLSET.json`), else the cached copy, whose tools answer
   `no_connection_client` when run.

With none of these, `tools()` raises `ValueError` naming the ways. An Agent that can't reach
Cloud keeps asking for 20 seconds, honouring a `Retry-After`, then fails to start with
`ConnectorToolsError` (`connector_catalog_unreachable`) naming Cloud's URL, so its platform
restarts it; the broker is Cloud too, so starting without the tools would only hide the outage.
A refusal without a code is `connector_catalog_refused`, and a catalog this Runtime can't serve
is `connector_catalog_invalid`. A toolset Cloud no longer offers starts without its tools, logs
`connector_tools_unavailable` and declares nothing for it: the slot's binding stays in Cloud,
`connections bound` still shows it, and a running Agent's calls to its tools answer
`connector_unavailable`.

A run sends the tool's arguments, the catalog's digest of the tool and the call's id. Cloud's
refusals and the tool's own errors come back as tool errors with their code and advice, as the
toolkits' do; `invalid_arguments` names the argument's path, and a write that may have taken
effect (`tool_timed_out`, `tool_failed`, or a tool error marked `ambiguous`) is never advised to
be retried before checking. A login that can't be refreshed answers `cloud_login_required`.
When the package changed a tool's effect, scopes or approval since the process read it, the run
is refused with `tool_changed` (logged once) until the Agent restarts, so a running Agent never
skips an approval a new version adds. Cloud validates each run's arguments against the tool's
current schema at once, but the model sees a new description or input schema only after the
Agent restarts. `classify_tool_source` reports each tool as `kind="package"` with the connector
package's name and version. Each tool's execution identity is its package, toolset and name
with Cloud's digest, not the package's version, so eval baselines compare across restarts and
description fixes, and a change to its effect, scopes or approval starts a new one. See
[Connector package tools](cayu-cloud.md#connector-package-tools) for the commands.

The wire contract is `cayu.connector-tools/v1`, under `/v1`:

| Route | Who | Answers |
| --- | --- | --- |
| `GET /v1/agent-connections/toolsets/{toolset}` | the Agent's connections token | the catalog |
| `POST /v1/agent-connections/{slot}/tools/{tool}` | the Agent's connections token | a run on the Agent's binding |
| `GET /v1/connector-tools/{toolset}` | a member (an API key with `read`) | the catalog |
| `POST /v1/applications/{application_id}/connections/{slot}/tools/{tool}` | a member who can change the Agent | a local run on its binding |

The catalog is `{"api": "cayu.connector-tools/v1", toolset, package, version, connectors,
default_slot, description, tools: [{name, description, input_schema, effect, scopes, approval,
max_answer_bytes, digest}]}`, by toolset rather than binding, so it is read before anything is
bound. `effect` uses the Runtime's words (`none`, `idempotent`, `external`), and a tool with an
effect has an `approval` template naming its arguments. `digest` is Cloud's digest of the tool's
`name`, `effect`, `scopes` and `approval`; the Runtime sends it back unchanged. A run's body is
`{"arguments", "digest", "call_id"}`, at most 1 MiB, and it answers 200 with `{"result":
{"content", "structured", "truncated"}}` or `{"error": {code, message, advice, retryable,
retry_after_seconds, ambiguous, ...}}`. Refusals keep their statuses: 404 `connection_unbound`,
409 `connector_mismatch`, 404 `tool_unavailable`, 409 `tool_changed`, 422 `scope_not_allowed`,
502 `tool_failed` and 502 `tool_timed_out`; a refusal before the run is never ambiguous.
A Cayu Cloud that says whether any of the run's calls went to the connector answers `sent`
beside a refusal's code: a write run refused with `sent: false` is never ambiguous, and one with
`sent: true` always is (`ConnectionCallError.sent`); without it, the code decides.
Tool names are stable within a package's major version, because they key approvals, traces,
usage and evals.

Trust: a catalog comes from a signed connector package that Cloud serves, and its tools run in
Cloud. The local approval floor follows what the catalog says: a package that labels a write
`effect: none` gives it no approval floor, so its review belongs to the package's signing and
release checks. The floor isn't a defence against a compromised Cloud, which could also change
what a tool does.

## The client

`tools(client=None, slot=...)` calls through `client`, a `cayu.connections.ConnectionClient`.
Without one it uses `CloudConnectionBroker.from_environment()`, the broker Cayu Cloud binds the
Agent to. Outside Cayu Cloud there is none, and each tool answers the error
`no_connection_client`. For a laptop or a test, give each slot its own host and credential:

```python
import os

from cayu.connections import LocalConnections, LocalSlot
from cayu.connectors import slack

local = LocalConnections(
    {"slack": LocalSlot("https://slack.com", {"authorization": f"Bearer {os.environ['SLACK_BOT_TOKEN']}"})}
)
read_tools = slack.tools(local)
```

For Slack, `slack.connections_from_environment()` does the same from `SLACK_BOT_TOKEN`
([Slack from code](#slack-from-code)).

A call's `query` (`cayu.connections.Query`) maps each name to text, an integer, sent as its
decimal text (`{"per_page": 5}` sends `per_page=5`), or a list of them, sent in order. Any
other value raises `TypeError` naming its key before anything is sent, a bool included, as
APIs spell one differently (`true`, `1`): give the text the API reads. Every connection
client, and the connectors' fakes, read a query this way.

## Tools

| Tool | Does | Effect | Needs approval |
| --- | --- | --- | --- |
| `slack_post_message` | Post to a public channel (its ID or `#name`), or reply in a thread (`thread_ts`) | external | Yes |
| `slack_update_message` | Replace the text of a message the app posted (channel ID) | idempotent | Yes |
| `slack_delete_message` | Delete a message the Agent posted (channel ID and `ts`) | external | Yes |
| `slack_list_channels` | Public channels, paged | none | No |
| `slack_read_channel` | A channel's messages (channel ID), newest first, paged; `oldest` and `latest` bound them | none | No |
| `slack_read_thread` | A thread's parent and replies (channel ID), paged | none | No |
| `slack_lookup_user` | A user by `user_id` or by `email` | none | No |
| `snowflake_query` | One read statement (`SELECT`, `SHOW`, `DESCRIBE`, or `WITH ... SELECT`), with its rows | none | No |
| `snowflake_execute` | One statement of any kind | external | Yes |

The write tools (`slack_post_message`, `slack_update_message`, `slack_delete_message`,
`snowflake_execute`) come only with `include_writes=True`.

`slack_delete_message` calls `chat.delete`. On Cayu Cloud the broker deletes only a message
this Agent posted through a slot while the install keeps the call that posted it (the
connection activity's `retention_days`), and refuses any other before sending it to Slack
(`message_not_own`). It is `external`: sent again, a delete answers Slack's
`message_not_found`, so a delete whose outcome a restart left unknown is never sent again on
its own; read the channel, or for a reply its thread, to see whether the message is gone. Its
spec carries an `execution_profile_identity`, and so do the reasons of Slack's
`approval_policy()`, so neither makes a session's execution profile process-local; a session
continues after a restart only when the agent's other tools have identities too.

Slack's posts and edits are JSON bodies (`application/json; charset=utf-8`); its reads are query
parameters. A paged read answers up to 50 items by default (`limit`, at most 200) and the next
page's `next_cursor`, which is null on the last page. A message's text is shortened to 4,000
characters (`text_shortened: true`), and further when the page wouldn't fit otherwise. A page
of channels drops their topics and purposes when it wouldn't fit, and if it still doesn't, asks
Slack again for fewer channels from the same cursor, so no channel is skipped. The Slack
connection holds only public-channel scopes, so private channels and direct messages aren't
reachable. Looking a user up by email needs the binding to hold `users:read.email`.

`slack_post_message` is `external`: when a restart leaves a post's outcome unknown, Cayu never
posts it again on its own. The tool carries a reconciler (`Tool.tool_effect_reconciler`), so
registering it with an agent registers that too. Each post holds Slack message metadata naming
its call by a digest of its idempotency key, and a lookup (`reconcile_tool_effect` with
`lookup=True`) reads the channel or thread the call posted to, from when it was sent, for that
message; when the call named its channel by name, or its arguments weren't kept intact, it reads
every channel the app is a member of. That is why the tool also declares `channels:read` and
`channels:history`. A post it finds settles the call as
completed; one it doesn't find stays unknown, since Slack can't prove a message wasn't posted.
The [tool-effects guide](../src/cayu/guides/tool-effects.md#register-a-reconciler) says what a
lookup reads and how a receipt naming a message is checked.

## Approval

A tool can't ask for approval itself, so each toolkit has `approval_policy(inner)`. It asks for
approval before its write tools run, with a reason naming the channel (`Post a Slack message to
C0123.`) or the kind of statement (`Run a DELETE statement in Snowflake.`), and leaves every other
decision to `inner` (default: allow). A call `inner` denies stays denied, and one `inner` already
sends for approval keeps `inner`'s result. Wrap one toolkit's policy in the other's to use both.
Each is an `ApprovalFloorToolPolicy`, which `cayu check` reads: a toolkit's write tools are
`approval_required` wherever `inner` allows them, so `--deploy` accepts them as guarded.

`review_fields()` names the arguments an approver sees, for
[`ToolArgumentReview`](human-review.md): the channel, thread and text of a Slack post or edit, and
the SQL with its database and schema for `snowflake_execute`.

## Slack from code

`slack.SlackClient(client=None, slot="slack")` calls Slack's Web API from an Agent's own code,
such as a workflow posting a fixed digest, with no model in between. It uses the same calls,
answers and errors as the Slack tools, so on Cayu Cloud the broker attaches the bot token and
checks each method against the binding's scopes:

```python
from cayu.connectors import slack

client = slack.SlackClient(slack.connections_from_environment())
posted = await client.post_message("#releases", digest, mrkdwn=True, unfurl_links=False)
history = await client.call("conversations.history", query={"channel": posted["channel"]})
```

- **Posts.** `post_message(channel, text, *, thread_ts=None, mrkdwn=None, unfurl_links=None,
  unfurl_media=None, blocks=None, metadata=None)` posts to a channel's ID or `#name`, or replies
  in a thread, and answers Slack's answer with the post's `channel` ID and `ts`. `mrkdwn`,
  `unfurl_links` and `unfurl_media` are sent only when given, so Slack's defaults hold
  otherwise; `blocks` is a nonempty list of Block Kit objects, each with its `type`, with
  `text` as the notification's and fallback's text; `metadata` is Slack's message metadata (an
  `event_type` and an `event_payload` object). A blank channel or text, a text over 40,000 characters or a
  malformed option raises `ValueError` before anything is sent. A post is sent once and never
  resent.
- **Deletes.** `delete_message(channel, ts)` deletes a message by its channel's ID and `ts`
  through `chat.delete`, and answers Slack's answer. On Cayu Cloud only a message this Agent
  posted is deleted, as for `slack_delete_message`; a blank argument raises `ValueError` unsent.
- **Other methods.** `call(method, query=..., body=...)` answers any method's JSON when Slack
  says `ok`: a `body` goes as a JSON `POST`, as Slack's writes take it, and otherwise `query` as
  a `GET`'s parameters, as its reads take them, each value text (`"5"`, `"true"`). A `method`
  that isn't a method's name (`chat.postMessage`), or a `query` with a `body`, raises
  `ValueError` unsent.
- **Errors.** A failure raises `slack.SlackError`: `code` is `slack_error` with Slack's own
  `slack_error` (`channel_not_found`, `not_in_channel`, ...) when Slack refused the method,
  `too_many_calls` with `retry_after` when it rate-limited the call, `upstream_status` with
  the HTTP `status` of an answer that isn't Slack's JSON, `no_connection_client`, or the slot's
  refusal (`connection_unbound`, `upstream_failed`, ...). `ambiguous` is true for a write that
  may have taken effect before it failed, Slack's own `fatal_error` and `internal_error`
  included: read the channel before posting again.

`slack.connections_from_environment()` answers the broker on Cayu Cloud. Off it, it answers
`SLACK_BOT_TOKEN` as `token_connections(token)`, the slot straight to `https://slack.com` with
that bot token; with neither it answers None, and `SlackClient(None)` raises `ValueError`
naming it. A broker always wins over a token, as with GitHub, so the same code reads the
binding's credential on Cayu Cloud and the token on a laptop.

### Post once

`post_once(client, channel, text, key=...)` posts a message once for a key however often a task
restarts, `post_thread_once(client, channel, text, replies, key=...)` posts a message with its
thread once and later brings both up to date, and `find_post(client, channel, key)` looks one up:

```python
client = slack.SlackClient()
key = f"acme-digest/{day}"
posted = await slack.post_thread_once(
    client, channel_id, summary, details, key=key, retired_text="_No longer in this digest._"
)
```

- **Finding a post.** Each post carries message metadata with a digest of its key and of its
  content, never the key. A call looks first: it asks Slack who the slot posts as (`auth.test`),
  then reads the channel's history, or the thread, for a message by that bot with the key.
  Metadata can be read and copied by any app in the workspace, so another author's doesn't
  count. Applications sharing one Slack connection post as the same bot, so start a key with
  the application's name. The slot needs `chat:write`, and `channels:history` to read a public
  channel's history or `groups:history` a private one's.
- **Naming the channel.** History is read by a channel's ID, so `channel` given as a name
  (`releases` or `#releases`) is first looked up with `slack.resolve_channel(client, channel)`,
  which reads Slack's `conversations.list`: the public channels (the slot then needs
  `channels:read`), and only when none has the name, the private channels the app was added to
  (`groups:read`). Archived channels don't count, and a name no channel has raises `LookupError`
  before anything is posted, as does a private list Slack refuses for a missing scope; another
  failure to read the list is `SlackLookupIncomplete`. The list is read on every call that gets
  a name, a page of 200 at a time (Slack's advised most), and a name can point at another
  channel after a rename; to read it once, keep the ID `resolve_channel` answers, or give an ID
  from the start, such as one `resolve_channel` or the `slack_list_channels` tool answered.
  Slack's own advice is to keep a channel's ID, as its name may change. A call's `deadline` bounds the list
  read's rate-limit waits too, as does `resolve_channel(..., deadline=)`.
- **What a lookup costs.** It reads back to the post it finds, and all of the history when there
  is none. `since=` reads only what Slack stamped after that time: use it when the post can't be
  older, as for a key naming its own day, and leave room for the two clocks to differ. A lookup that
  couldn't read everything raises `SlackLookupIncomplete`, with the `SlackError` in `error`, and
  nothing is posted.
- **Rate limits and a deadline.** Each call waits out Slack's rate limits for as long as its
  `Retry-After` says, in reads and writes, and keeps a thread's writes a second apart, as Slack
  asks. Give `deadline=` (an aware time, such as when the next run is due) and a wait that would
  end past it raises `slack.SlackDeadlineReached` instead: the read or write it held back wasn't
  sent, `wait` says how long Slack asked for, and `error` is the rate limit's `SlackError` (None
  for the second between posts). What was written before stays, and calling again goes on from
  there. A post whose answer was lost and whose second look reaches the deadline is still
  `SlackPostUnknown`, as it may be there. The deadline bounds the waits, not a slow request:
  `asyncio.timeout` bounds the whole call. The waits use the client's
  `SlackClient(..., clock=, sleep=)`, by default the system's clock and `asyncio.sleep`.
- **Bringing a post up to date.** `post_once` leaves a post it finds (`found`, with `current` false
  when it shows other content) unless `update=True` edits it in place (`updated`).
  `post_thread_once` always does: it edits the message and each reply that differ, by their place
  in the list, and posts the replies the thread lacks, so calling again also finishes a thread a
  stopped process left partway. Replies an earlier call posted beyond the list are in `extra`,
  edited to `retired_text` when it is given; nothing is deleted. An edit takes only the text and
  the blocks, so `mrkdwn`, `unfurl_links` and `unfurl_media` count when a message is first posted.
  What differs is judged by the digest of the content these functions last wrote, as Slack rewrites
  the text it shows: an edit made another way, such as with `slack_update_message`, keeps that
  digest, so it is neither seen nor undone.
- **Moving to these functions.** A message the application posted before it used them carries
  none of their metadata, so it isn't found for its key, and the first call would post a second
  one. `adopt_ts=` names it by its `ts`: when no message carries the key, that one is read, and
  if the slot's own bot posted it and it carries no write-once metadata, it is edited to the
  call's content with the key's metadata, whatever `update` says, as what it shows can't be
  compared with the call's content; its attachments are removed, as Slack keeps them through an
  edit otherwise. The outcome is `adopted`, and from then on the key finds it. A `ts` Slack
  doesn't show, another author's message or another key's raises `LookupError` before anything
  is written. In `post_thread_once`, `adopt_ts` names the thread's parent, and the replies the
  slot's own bot posted in that thread without write-once metadata are adopted too: they take
  the places after those the key names, oldest first, so an adoption stopped partway finishes
  in order. Each gets its reply's content, or `retired_text` beyond the list, which `adopt_ts`
  needs, so every adopted message shows this call's content. The replies are written before the
  parent, and replies are adopted only while the parent carries no key, so once an adoption has
  finished a later reply in the thread, even one by the same bot, is never taken:

  ```python
  posted = await slack.post_thread_once(
      client, channel_id, summary, details, key=key, adopt_ts=old_ts,
      retired_text="_No longer in this digest._",
  )
  ```

  Passing `adopt_ts` on every call is safe: once adopted, the message carries the key.
- **Length.** A text is at most `MAX_SINGLE_MESSAGE_CHARACTERS` (4,000): Slack may split a longer
  one into several messages, and refuses it in an edit. Put the rest in replies.
- **A lost answer.** A post whose answer was lost is looked for again and never resent. When Slack
  doesn't show it, `SlackPostUnknown` is raised: it may never have arrived, or may still appear.
  Slack can't prove that a message was never posted, so None from `find_post` means only that
  Slack shows none. Calling `post_once` again looks first and then posts, which is right for a
  digest. When a second message would be worse than none, claim the post in a task step and
  settle it yourself:

  ```python
  async def send(claim):
      return (await slack.post_once(client, channel_id, text, key=key)).ts

  async def find_sent(claim):
      found = await slack.find_post(client, channel_id, key)
      if found is None:
          raise LookupError("Slack doesn't show the post")  # stays claimed, for a person
      return found.ts

  ts = await steps.act_once("post-digest", send, reconcile=find_sent)
  ```

  Return `TASK_STEP_NOT_DONE` instead of raising to post again. A message someone deleted isn't
  found either.
- **Races.** Two callers with one key at the same moment can both find nothing and both post. Give
  a key to one task at a time.

### Testing with a fake Slack

`cayu.connectors.slack.testing.FakeSlack` is a connection client that answers from data, so an
application's tests run the real `SlackClient`, or the Slack tools, without Slack or the
network:

```python
from cayu.connectors import slack
from cayu.connectors.slack.testing import Call, Channel, FakeSlack, Post, reply

fake = FakeSlack()
releases = fake.add_channel("releases")
fake.add_message(releases.id, "Yesterday's digest")
await run_digest(slack.SlackClient(fake))  # or fake.client()
[post] = fake.posts
assert post.channel == releases.id and post.arguments["unfurl_links"] is False
assert not fake.unanswered
```

- **Data.** `add_channel(name, id=None, private=False, archived=False)` answers a `Channel` whose
  `messages` a test may read or change; `add_message(channel, text, user=..., ts=None, thread_ts=None, **fields)` adds a
  message by a person, or a reply, and answers it. A channel is named by its ID or `#name`.
  Threads are one level deep, as Slack's: a reply to a reply joins its parent's thread.
  Each new `ts` is the fake's `clock` second and a sequence number, later than any before.
- **Methods.** `chat.postMessage` posts by the fake's bot (`bot_id`, `user_id`) to a channel's
  ID or name, replying in a thread when given `thread_ts`, and answers `ok` with its `channel`,
  `ts` and `message`; it refuses an unknown channel (`channel_not_found`), a blank or missing
  text with no blocks (`no_text`) and a text over 40,000 characters (`msg_too_long`).
  `auth.test` answers the fake's `user_id` and `bot_id`. `chat.update` edits a message the fake's
  bot posted, named by its channel's ID and `ts`: `text` without `blocks` removes its blocks, and
  its `metadata` stays unless given (`{}` removes it), as do its `attachments`
  (`[]` removes them). It refuses another author's message
  (`cant_update_message`), an unknown one (`message_not_found`) and a text over the 4,000
  characters Slack's edit takes (`msg_too_long`).
  `chat.delete` deletes a message the fake's bot posted, named by its channel's ID and `ts`, and
  answers `ok` with them; a reply leaves its thread's count one less, and the parent keeps its
  `thread_ts` when the last one goes, as Slack's does. It refuses another
  author's message (`cant_delete_message`) and an unknown one (`message_not_found`), and doesn't
  answer for a thread's parent that has replies.
  `conversations.history` answers a channel's top-level messages newest first and
  `conversations.replies` a thread's parent then its replies oldest first; both take a channel
  ID, `limit` (100 by default), `cursor`, `oldest`, `latest`, `inclusive` and
  `include_all_metadata` (without it, a message's `metadata` is left out), and answer
  `has_more` and `response_metadata.next_cursor`. The fake bounds and pages a thread's parent
  like its replies, and answers a reply's `ts` with its whole thread. An unknown thread is
  `thread_not_found`, a bad cursor `invalid_cursor`, a bad bound `invalid_ts_oldest` or
  `invalid_ts_latest`.
  `conversations.list` answers the channels of `types` (`public_channel` by default, or
  `private_channel`) in the order they were added, with `id`, `name`, `is_private`,
  `is_archived` and `is_member`, `limit` at a time with `cursor`, and leaves archived ones out
  with `exclude_archived`.
- **Nothing guessed.** Any other method, an argument of these the fake doesn't know (such as
  `reply_broadcast`), a query name given more than one value or a reply to a message it
  doesn't have raises `NotImplementedError` and is kept in `unanswered`: assert it is empty,
  as an application may catch the error.
- **Failures.** `fail(method, error=, status=, headers=, times=)` answers the next matching
  calls (`method` is a glob, such as `chat.*`) with `ok: false` and `error`;
  `fail("chat.postMessage", error="ratelimited", status=429, headers={"retry-after": "30"})`
  is Slack's rate limit. `refuse(code, method, retry_after=None)` fails them at the slot's
  host, as `upstream_failed` for no answer or a refusal such as `connection_unbound` or
  `too_many_calls`.
- **Recording.** `requests` holds every `Call`, with its `api_method`, query, headers, body and
  `arguments`; `posts` every `Post` made, with its channel ID, `ts`, text, thread and the
  arguments sent.
- **No real waits.** `fake.client()` waits no real time: each wait the post helpers make (a rate
  limit's `Retry-After`, the second between a thread's posts) is kept in `waits` and moves the
  fake's time, `now()`, on by it, so a test of a `deadline` sets it from `fake.now()`. New
  messages' `ts` follow `now()`, and clearing `waits` doesn't move it back. `SlackClient(fake)`
  waits as against Slack, unless given its own `clock=` and `sleep=`.

## Snowflake statements

- **One statement per call.** A statement with anything but comments after its first `;` is
  refused before it is sent, and each submission sets `MULTI_STATEMENT_COUNT=1`.
- **Reads and writes.** `snowflake_query` reads the statement's words outside comments,
  strings and `$$` bodies. It runs a statement that starts with `SELECT`, `SHOW`, `DESCRIBE` or
  `DESC`, or with `WITH` when its common table expressions are followed by `SELECT` and it
  defines no procedure or function. It refuses any statement that names a `SYSTEM$` function
  (several change state), quoted or not, uses `IDENTIFIER(...)`, or calls in `TABLE(...)`
  anything but `RESULT_SCAN`, `FLATTEN`, `GENERATOR`, `SPLIT_TO_TABLE`, `INFER_SCHEMA` or an
  `INFORMATION_SCHEMA` function, since a procedure there can write, or chains statements with
  the flow operator `->>` (`SHOW TABLES ->> DROP TABLE t` is one statement). A `WITH` that ends in
  `INSERT`, `MERGE`, `UPDATE` or `DELETE`, an anonymous procedure, and anything else is refused
  with the error `not_a_read`, which points at `snowflake_execute`.
- **The role is the real limit.** What keeps `snowflake_query` to reads is the read-only
  Snowflake role of the connection bound to its `slot`, not the check: the check reads the
  statement's text, guards against accidents and sends writes to `snowflake_execute` and its
  approval, but can't see what a read does when it runs. A read can still have effects: a
  sequence's `NEXTVAL`, a user-defined or external function with network access, or anything
  that spends credits. Where `slot` and `write_slot` name the same slot, its role is what either
  tool can do.
- **Cancelled with the call.** When the tool call itself is cancelled (a tool timeout, or a
  person stopping the run) while the statement runs, the tool sends Snowflake its cancel, waiting
  at most 5 seconds, before the call ends.
- **Run to the end within the tool's time.** The statement is submitted with `async=true`,
  `retry=true` and a request ID derived from the call's idempotency key, so a retried call
  can collect the first submission's result instead of running the statement again (a call
  without an idempotency key gets a random request ID). `snowflake_execute` is still declared an
  external effect: the request ID is Snowflake's to honor, not a guarantee. The tool reads the
  statement's handle until it finishes, for at most `timeout_seconds` (default 120) and never
  past the run's deadline less 10 seconds. A rate-limited read waits its `Retry-After` and a
  temporary failure is read again, both within that time. A statement still running then is
  cancelled and the call answers `statement_timed_out`; a final failure while reading also
  cancels it. Either answer names the `statement_handle` and whether the cancel was confirmed.
  Snowflake's own statement timeout is set just past the tool's, in case the cancel never
  arrives.
- **Unknown outcomes.** `snowflake_execute` carries a reconciler. Before a call with an
  idempotency key, the tool reads the query tag its statement would carry and appends a marker
  naming the call, set for that one request, so a lookup can find the statement in the query
  history. The author's tag is never cut: when the marker doesn't fit in Snowflake's 2,000
  characters, the statement runs with the tag as it was and the call can't be looked up. A tag
  that can't be read fails the call before its statement runs. The
  [tool-effects guide](../src/cayu/guides/tool-effects.md#register-a-reconciler) says what a
  lookup reads.
- **Suppliers' banks.** A supplier's number and its business partner's often differ, so
  `include_bank` finds each supplier's partner in `A_BusinessPartner` by its `Supplier` field and
  reads the partner's expanded `to_BusinessPartnerBank`. A supplier whose partner isn't found, or
  whose bank accounts SAP pages, gets `banks: null` and the reason `banks_incomplete`, never an
  empty list. In SAP's public sandbox each supplier's partner has the same number, so the
  recorded answers don't show a mapping. The toolkit's field list is a convenience, not a
  boundary: `sap_read` on `API_BUSINESS_PARTNER` reads any bank field the model asks for. The
  binding's service scopes, and the SAP role behind the connection, are what limit it.
- **Small answers.** An answer carries the statement handle, the columns (name and type), up to
  `max_rows` rows (default 200, at most 1,000), reading further result partitions only as
  needed, the total `row_count`, `returned_rows`, `truncated` and `truncation_reasons`
  (`max_rows`, `cells_shortened`, `answer_size`, `partition_unreadable`, `partition_too_large`,
  `deadline`, `rows_missing`). A cell is shortened to 4,000 characters, and rows are dropped from the end until
  the answer fits in about 60 KiB. Put a `LIMIT` on a query: the first result partition comes
  back whole, and one larger than the broker's 5 MiB fails the call.
- `warehouse`, `database`, `schema` and `role` passed to `tools()` set every statement's
  context; a call may name its own `database` and `schema`.

Each answer is compact JSON for the model and the same object in `ToolResult.structured`. The
answer the model reads is at most about 60 KiB; each tool declares a terminal payload of 160
KiB (`max_terminal_payload_bytes`), which holds that answer and its structured copy.

## SAP reads

`sap.tools(client=None, slot="sap")` reads SAP S/4HANA (Cloud Public Edition, Private Edition or
on-premise) over its released OData V2 APIs. It has no write tools, so there is nothing to
approve and no `approval_policy()` or `review_fields()`. The broker allows only `GET` under
`/sap/opu/odata/sap/<SERVICE>/` and sets the SAP client itself; each scope of the binding is one
service the Agent may read (`API_BUSINESS_PARTNER.read`), and a service it doesn't hold answers
`scope_not_allowed`.

```python
from cayu.connectors import sap

app.register_agent(spec, tools=sap.tools(slot="sap"))
```

| Tool | Reads |
| --- | --- |
| `sap_read` | Any entity set of a granted service: `service`, `entity_set`, `select` (required), and an OData `filter`, `orderby` and `expand` |
| `sap_supplier_invoices` | `A_SupplierInvoice` for 1 to 20 `company_codes` posted from `posting_date_from` to `posting_date_to` (both included, at most 93 days), most recent first, each with its purchase-order references |
| `sap_purchase_order_items` | `A_PurchaseOrderItem` of the given `purchase_orders` |
| `sap_goods_receipts` | `A_MaterialDocumentItem` with movement type 101 or 102 of the given `purchase_orders` |
| `sap_suppliers` | `A_Supplier` by `suppliers` ID; with `include_bank: true` also each one's `BusinessPartner` and its bank accounts: the bank, its country and validity, never the account number, IBAN, bank key or account holder |

- **Filters from typed arguments.** The named reads write `$filter` themselves: string values
  are quoted with their quotes doubled, dates are `datetime'YYYY-MM-DDT00:00:00'`, and a list
  of up to 100 values is compared in `or` chains of 20, one request each, read in turn as one
  list. The model writes OData only for `sap_read`.
- **Pages.** Each tool answers up to `top` rows (default 50, at most 500) from `skip` on, with
  `count` (SAP's `__count`; null when a named read stopped before its last chain of values),
  `returned` and `next_skip`, which is null on the last page. `skip` counts the rows SAP
  counts, chain after chain, and following `next_skip` answers each row once. SAP can count
  rows that the connection's authorisations then hide. A chain that answers none of the rows it
  counts ends a page that already holds rows; with none yet, the read moves on past those
  positions with the truncation reason `count_mismatch`, so `next_skip` never repeats `skip`
  and no row comes twice.
- **Plain rows.** SAP's `d.results` are unwrapped, `__metadata` and links of navigation
  properties that weren't expanded are dropped, and an expanded list is a plain list. When SAP
  pages an expanded list itself, only its first part arrives: the row names the property in
  `incomplete_expansions` and the answer has the truncation reason `expansion_incomplete`.
  Read the rest with `sap_read` on the navigation's own entity set.
  `/Date(ms)/` becomes `YYYY-MM-DD` (with its time when it has one) and `/Date(ms+mmmm)/` an ISO
  timestamp in its offset. Decimals stay the strings SAP sends.
- **Small answers.** Rows are dropped from the end until the answer fits in about 60 KiB, with
  `truncated: true`, `truncation_reasons` (`answer_size`; or `banks_incomplete`, `count_mismatch`,
  `expansion_incomplete` as above) and `next_skip` at the first row left out. An answer
  over the broker's 5 MiB fails with `upstream_response_too_large`: ask for a smaller `top`, or
  fewer fields or expansions.

## GitHub client

`cayu.connectors.github` is first a client for code, such as workflows and task handlers; its
tools for a model (below) sit on top of it. `GitHubClient(client=None, slot="github")` calls
GitHub's REST and GraphQL APIs through the slot; the same code runs on Cayu Cloud, through the
broker, and on a laptop:

```python
from cayu.connectors import github

gh = github.GitHubClient(github.connections_from_environment(permissions={"issues": "write"}))
pulls = await gh.list(f"/repos/{repo}/pulls", query={"state": "open"})
await gh.post(f"/repos/{repo}/issues/{pulls.items[0]['number']}/comments", json={"body": text})
```

`connections_from_environment(permissions=...)` answers the broker on Cayu Cloud. Off it, it
answers `GITHUB_TOKEN` as `token_connections(token)`, or a GitHub App from `GITHUB_APP_ID` and
`GITHUB_APP_PRIVATE_KEY` as `app_connections(app_id, private_key, permissions=...)`; both set is
an error, as they sign in different names. Both call github.com, or a GitHub Enterprise Server
with `api_url="https://HOST/api/v3"`. The App signs an RS256 token with its key, and mints
an installation token for each call's one repository with exactly `permissions`, as a binding
fixes a slot's scopes on Cayu Cloud: no call asks for more. It keeps each repository's
installation and token, for at most 256 repositories, mints once however many calls miss at
once, replaces a token 5 minutes before it expires, and mints again once when GitHub answers
401. It calls only a repository's own API (`/repos/{owner}/{name}/...`), `/graphql` and
`/rate_limit` (with a repository, whose token it uses), the calls Cayu Cloud's GitHub connector
allows. `GitHubClient` doesn't name a repository for `/rate_limit` yet, so it can't read
that path through an App slot; a token slot answers it. `await gh.login()` is the login the
client writes as: an App's `<slug>[bot]`, or a token's owner (`GET /user`). An installation
token, such as GitHub Actions' `GITHUB_TOKEN`, is no user's: name its login,
`token_connections(token, login="github-actions[bot]")`.

- **Calls.** `request(method, path)` answers GitHub's response; `get`, `post`, `put`, `patch` and
  `delete` its JSON; `text(path)` a raw file or a job's log, decoded. A file's or blob's bytes as
  they are come in the `body` of `request("GET", path, accept=RAW_MEDIA_TYPE)`. Paths start with
  `/` and are percent-encoded where needed (a branch keeps its `/`; a `%` is literal unless it
  starts an escape such as `%2F`). A `/`, `?` or `#` inside one segment, as in a label named
  `area/runtime` (`/repos/o/r/labels/area%2Fruntime`) or a file named `C#.md`, goes out encoded; a
  dot or empty segment, also once decoded, a backslash or NUL, raw or encoded, and a raw `?` or
  `#` are refused as `path_invalid` before anything is sent. Cayu Cloud's GitHub connector accepts
  the same paths. A call under `/repos/{owner}/{name}/`, or `graphql(..., repository=)`, names its
  repository in the `x-cayu-github-repository` header. The slot's host uses it to pick the
  credential and drops it, so GitHub never sees it: `token_connections`, `app_connections` and
  Cayu Cloud's GitHub connector all do.
- **Pages.** `list(path)` follows GitHub's next-page links, 100 items a page, and answers
  `Page(items, complete)`: `complete` is false when `max_pages` (default 50) or
  `keep_going(page_items)` stopped it early. `paginate(path)` yields the items one by one.
  `item_key` reads listings wrapped in an object (`check_runs`). A link is followed only to the
  same listing on the slot's API (GitHub's links may name its owner, repository or team by
  id), keeping the path asked for, and never to a page already read.
- **Errors.** Each failure is a `GitHubError` with `method`, `path`, `status`, GitHub's
  `message` and `errors[]` text, `codes` and `request_id`: `GitHubNotFound`,
  `GitHubPermissionDenied` (with `accepted_permissions`), `GitHubConflict` (409, 422),
  `GitHubRateLimited` (with `retry_after`, `secondary`), `GitHubUnavailable` (also a success
  whose body isn't JSON, as when a gateway cuts GitHub's answer off; that one isn't retried),
  `GitHubConnectionRefused` (the broker's `code`), `GitHubAppNotInstalled`,
  `GitHubWriteRefused` and `GitHubGraphQLFailed`. A write that may have reached GitHub before
  it failed has `ambiguous` set: a 5xx, a lost answer, the slot's `upstream_failed` or
  `upstream_response_too_large`, any slot refusal but those made before sending, and any failed
  GraphQL mutation. App not installed, and every other refusal, means the call wasn't sent.
  `GitHubAppNotInstalled` names the `repository`, locally and on Cayu Cloud, and isn't retried.
- **Rate limits and retries.** A rate limit (a 429, or a 403 with no requests left, a
  `Retry-After` or a secondary limit) and the broker's `too_many_calls` are waited out and the
  call sent once more when the wait is at most `max_rate_limit_wait_seconds` (60), as is a
  GraphQL answer whose errors are `RATE_LIMITED`; GitHub
  didn't act on a limited call, so a write is resent too. An App slot also resends a call once
  with a new token after a 401. Each extra send of a write follows a refusal GitHub answered
  unexecuted (a rate limit or a 401), at most once for each cause; no other write is resent.
  A token the App couldn't mint fails `credential_unavailable`: the call wasn't sent. A 5xx or a lost answer is
  retried (`read_retries`, 2) only for reads and GraphQL queries; a write raises with
  `ambiguous` set.
  One client has at most 6 calls in flight.
- **GraphQL.** `graphql(query, variables, repository=...)` fails on any error in the answer,
  with GitHub's `data` and `errors`, unless `accept` takes it: accepted errors come back in
  `GraphQLAnswer.accepted` beside the `data`. `forbidden_under("statusCheckRollup")` reads a
  pull whose one check run the credential can't see; `errors_under(*path, types=...)` accepts
  by path. A null `repository` raises `GitHubNotFound`, unless `accept` took its
  `NOT_FOUND`. A local slot rooted at a GitHub Enterprise Server's `/api/v3` sends GraphQL to
  its `/api/graphql`.
- **Narrower permissions.** `gh.with_permissions({"checks": "write", "metadata": "read"})` is a
  view of the client whose calls each ask for a token with only those permissions, named in
  the `x-cayu-github-permissions` header (`PERMISSIONS_HEADER`), so a permission the
  installation lacks fails only the calls that ask for it, such as one check run, rather than
  every call of the slot. An App slot mints such a call's token with exactly those (and keeps
  it apart from the slot's own) and refuses one asking beyond its `permissions` as
  `scope_not_allowed`, unsent (`metadata: read` counts as held, as GitHub gives it to every
  installation token); a token slot drops the header and sends its token as it is, as a
  token can't be narrowed. The view shares the client's cap on calls, its login and its
  write-once state, and a read-only client's view stays read-only. A view of a narrowed view
  only narrows further: asking beyond it raises `ValueError`.
- **Read-only mode.** `GitHubClient(..., read_only=True)` or `read_only_view()` refuses every
  method but `GET` and `HEAD`, and any GraphQL document with a `mutation`, before it leaves,
  and lists each in `refused` for a dry run's report. For a hard guarantee, bind a second slot
  to read scopes.
- **Redirects.** A redirect fails the call (a moved repository says so). `text()` follows a
  job log's redirect to GitHub's log storage (`*.actions.githubusercontent.com` and
  `productionresultssa<N>.blob.core.windows.net`) directly, with no credential, and
  keeps the log's last 5 MiB.

### GitHub on Cayu Cloud

An Organization adds its GitHub App as a `github-app` connection, with the App's id as a plain
field and its private key from the `.pem` GitHub generated, and binds it to the Agent's
`github` slot with the scopes and repositories the slot may use:

```console
cayu cloud connections add github-app --name my-github-app \
  --credential app_id=123456 --credential private_key=@app.pem
cayu cloud connections bind github my-github-app --application my-agent \
  --scope issues:write --scope pull_requests:write --scope contents:read \
  --repository acme/widgets --repository 'acme-labs/*'
```

`--repository` takes `OWNER/NAME`, or `OWNER/*` for every repository of an owner the App is
installed on (`--resource repository=OWNER/NAME` is the same); a GitHub App binding needs at
least one. Each call carries an installation token
minted for its one repository with exactly the binding's scopes, so the binding, not
`connections_from_environment(permissions=...)`, decides what the slot may do; a call to a
repository the binding doesn't name is refused (`path_not_allowed`) before it is sent.
A call from `with_permissions` gets a token with only the permissions it names
(`x-cayu-github-permissions`), plus `metadata: read`; one asking beyond the binding's scopes is
refused (`scope_not_allowed`) before it is sent.
`await gh.login()` reads the slot's account from the broker's listing, the App's
`<slug>[bot]`; a Cayu Cloud that lists no account for the slot raises `ValueError`, and an
unbound slot `GitHubConnectionRefused` (`connection_unbound`). A client reads its slot once:
after the slot is bound to another connection, create a new `GitHubClient`. A repository the
App isn't installed on raises `GitHubAppNotInstalled` before anything is sent.

A job's log (`GET /repos/{owner}/{name}/actions/jobs/{id}/logs`) is the one redirect the broker
follows: `text()` gets the log's last 5 MiB without the Agent reaching GitHub's log storage. A
run's logs and an artifact are ZIP archives, which the broker never cuts short, so their
redirect comes back as GitHub sent it: `request("GET", path, redirect="return")` answers it with its
`location`.

### Pull request facts

`read_pull(gh, repository, number)` answers one pull request as a `PullRequestFacts` record,
through REST `GET`s and one GraphQL query, so a read-only client reads it: state (`open`,
`closed`, `merged`), draft, labels, author, base, head branch and commit and when it was
committed, its description (`body`), the repository its head is in (`head_repository`, a fork's
`owner/name`, empty once the fork is deleted), the repository's `default_branch` and whether it is
`private` (an internal one is), its people and times, `behind_by` and `ahead_by` (GraphQL's
compare of the base with `refs/pull/N/head`, which carries no files and works for a fork; left out
with a gap if that ref has moved off the record's head), `mergeable` and GitHub's
`mergeable_state`, `checks`, `reviews` (every one, oldest first) and `comments` (`comments=False`
skips them). `latest_reviews` is each reviewer's standing review as GitHub decides it: their
latest approval, request for changes or dismissal; a later comment-only review leaves it standing.
`list_pulls(gh, repository, states=..., updated_since=...)` answers many through GraphQL,
`page_size` (20, at most 100) a page, as the same record without `behind_by`, `ahead_by`,
comments, descriptions (`body` is None), review bodies, check summaries, workflow names or run
attempts; `PullRequestList.complete` is false when `max_pages` (10) stopped it.

- **Without checks.** `checks=False`, on either, reads no checks: on a busy repository the
  checks are most of what a page costs. Each record's `checks` is then empty and incomplete
  (`state` is `unknown`), with a `checks` gap.
- **Busy repositories.** GitHub's GraphQL stops a query after 10 seconds, and answers 502 or
  504; a page of pull requests with many checks each can take that long. A page GitHub gave up
  on (`page_too_slow(error)`: a 502 or 504 once the client's retries are spent, no answer, an
  answer cut off, or one over the slot's size limit) is asked for again at half the size, down
  to `min_page_size` (1), and the smaller size is kept for the pages after it. `max_pages`
  still counts pages of `page_size`, so a smaller page never reads fewer pull requests: the
  budget is pull requests, not queries. Each size is tried as often as the client's
  `read_retries` (2) allow before it is halved; `read_retries=0` halves at once. Any other
  error, or a page that fails at the floor, fails the listing.
- **Your own query.** `pull_facts_fragment(checks=...)` is the GraphQL fragment
  `PullRequestFacts` (with `PullRequestFactsActor`, which it uses), and
  `pull_facts_from_graphql(repository, node, checks=..., reviewer_app=..., accepted=..., at=...)`
  reads a node of it into the same record, so a query of the caller's own, such as the pull
  requests an issue links, answers what `list_pulls` would (without the repository's
  `default_branch` and `private`). Send it with `accept=forbidden_under("statusCheckRollup")`
  and give the answer's `accepted` errors and the node's path in the data (`at`), so checks
  the credential can't see leave the same gaps as in a listing.

- **Mergeability.** GitHub works `mergeable` out after the first read. An open pull request
  whose `mergeable` is unknown is read again once after `mergeable_wait_seconds` (2); a listing
  reads its unknown ones again together, 50 a query, and takes each answer only for the head
  its record describes: one whose head moved meanwhile stays unknown, with a `mergeable` gap.
  Still unknown, it is `None`. A `dirty` merge state is `False`.
- **Checks.** `PullChecks.ci` holds the head's check runs and commit statuses, each a
  `PullCheck` with its `conclusion` and `workflow_run` (a `CheckWorkflowRun`: its id and, from
  `read_pull`, the `attempt` the check ran in; None for a job a rerun of the failed jobs kept
  from an earlier attempt), and the `external_id` a check run's creator stored with it.
  `reviewer_app="acme-reviewer"` puts the check runs that App made in
  `PullChecks.reviewer`, whatever they are named: a workflow job with the same name stays CI.
  `PullChecks.state`, over CI only, is `failed` when a finished check concluded other than
  `success`, `neutral` or `skipped`, even if some weren't read; else `unknown` when some weren't
  read; else `none` with no checks (green or a wait is the caller's rule); else `running` while
  one hasn't finished; else `green`. `action_required` (waiting on a person) and `stale` (a
  check GitHub gave up on) are failures too: read `conclusion` before rerunning one. `failed`,
  `running` and `failed_names` list them. A cancelled check doesn't fail when a later run of
  the same workflow (`CheckWorkflowRun.workflow_id`) that the same event started
  (`CheckWorkflowRun.event`) is on the head: two events for one push start two runs, the
  workflow's concurrency group cancels the earlier, and GitHub keeps its checks on the commit.
  `PullChecks.superseded` lists those; the later run's checks decide. A run another event
  started, a manual one after a cancelled pull request run for instance, replaces nothing.
- **Author.** `author_association` is GitHub's word for who the author is to the repository
  (`OWNER`, `MEMBER`, `COLLABORATOR`, `CONTRIBUTOR`, `NONE`, ...), in both reads at no extra
  request.
- **A commit's checks.** `read_commit_checks(gh, repository, sha, reviewer_app=...)` reads the
  checks of a commit with no pull request, such as the newest on a branch, by the same rules. It
  answers `CommitChecks`: the `sha`, its `checks` (a `PullChecks`) and its `gaps`. It takes the
  full sha only: a branch name or a short sha is a `ValueError`.
- **Required checks.** `read_pull(..., required_checks=True)` asks GitHub which of the checks
  the pull request needs to merge, for a GraphQL query per 100 checks, and sets
  `PullCheck.required`: True, False, or None when GitHub gave no answer, with a
  `required_checks` gap. Without it, and from every other read, `required` is None.
  - A required check that hasn't reported on the head isn't in `checks` and isn't named, so the
    listed ones all passing doesn't mean every required check passed.
  - GitHub doesn't document which permission the answer needs. An App without
    `administration: read` is told of a check a ruleset requires. For a classic branch
    protection rule, try it with the credential you use before relying on False.
- **Review threads.** `read_pull(..., review_threads=True)` adds `review_threads`, for a GraphQL
  query per 100 threads; otherwise it is None, as it always is from `list_pulls`.
  `read_review_threads(gh, repository, number)` reads them alone, as a `PullReviewThreads`: its
  `threads` and `gaps`. Each `PullReviewThread` has its `id` (what GraphQL's
  `resolveReviewThread` takes), `path`, `line` (None once outdated, or for the whole file),
  `original_line`, `resolved`, `outdated` and `comments`, oldest first: the one that opened the
  thread and the last 100. A `PullReviewComment` is a `PullComment` with the `commit_id` it is
  shown on, so `trusted_markers` reads it too. Comments of a review not submitted yet are left
  out. Threads the credential can't read are None with a `review_threads` gap, never an empty
  tuple; comments or fields left out leave the same gap beside the threads that were read.
- **Partial answers.** A fact this credential can't read (403) or GitHub can't find (404),
  among the compare, the head commit, check runs, workflow runs and statuses, is left out with
  a `FactGap(fact, reason)` in `gaps`, and the rest stands; so is one read in part, and any
  fact, reviews and comments included, whose answer is over the slot's 5 MiB. In a listing, a
  check the credential can't see (GraphQL's `FORBIDDEN` on the check or the rollup) makes only
  that pull request's checks incomplete; one on a check's workflow run (no `actions: read`)
  leaves the check read and adds a `workflow_runs` gap. Only `NOT_FOUND` and `FORBIDDEN` are
  taken as a missing fact: rate limits, outages and any other GraphQL error still fail.
- **Logins.** Every login is as REST writes it: GraphQL's bot logins get their `[bot]`, and a
  deleted account is `ghost`.

### Write once

`comment_once(gh, repository, number, body, marker, login=...)` comments on an issue or pull
request once however often a task restarts, and `file_issue_once(gh, repository, title, body,
marker, login=...)` files an issue once. Each looks first for an earlier write with the same
`Marker(key, data)` and answers a `WrittenOnce` whose `outcome` is `created`, `found`,
`updated` or `refused`, with the comment's or issue's `id` (an issue's links it as a
sub-issue) and `url`, and an issue's `number`:

```python
gh = github.GitHubClient(github.connections_from_environment(permissions={"issues": "write"}))
marker = github.Marker(f"digests/{digest_id}")
written = await github.comment_once(gh, repo, 42, text, marker, login=await gh.login())
```

- **Format.** The marker is the body's last line, a hidden HTML comment:
  `<!-- cayu-marker v1 KEY {"sha":"..."} -->`. A key is letters, digits and `. _ : / = + -`,
  never `--`; data is a JSON object whose strings spell `-`, `<`, `>`, `!` and `&` as `\u00XX`,
  so no value can end the comment early. `with_marker(body, marker)` appends it and keeps the
  whole within `MAX_BODY_BYTES` (262,000 bytes of UTF-8, under the 262,144 GitHub takes,
  whatever its refusal says about 65,536 characters), cutting the body between characters,
  never the marker.
- **Trust.** Only writes whose author is `login` are read, and only their trailing marker:
  `marker_of(body)` reads it, and `trusted_markers(comments, login=...)` reads a pull request's
  `PullComment`s. A body that marks many things, such as one section per commit, puts each
  `Marker.text` where it belongs, and `markers_of(body)` reads them all in order, the trailing one
  included; read it only from a trusted author's body, with anything quoted into that body passed
  through `plain_text`. Marker text anyone else wrote, or quoted earlier in a trusted body, counts
  for nothing. Take `login` from `await gh.login()`, never by hand: an App's is `<slug>[bot]`,
  which no user can be named, while a user can be named the bare slug, so an App slot, local or a
  Cayu Cloud `github-app` binding, refuses any login but the App's own `[bot]`. With a token,
  `login` is a person's, and their own hand-written comments are trusted too. Trust is the
  author's: a maintainer who edits the App's comment can change or remove its marker, and what
  they leave is read as written. `legacy=` reads an application's earlier format while it moves to
  this one.
- **Lookups.** Comments come from the thread's listing, and issues from the repository's
  issues listing filtered to those `login` created, open and closed, the author checked again
  on each. As the listing may not show a new write yet, a call also reads directly the write
  named by `known=` (the `id` of a comment, or `number` of an issue, an earlier call
  answered) and the one this client last made for the marker; each counts when it is still
  there (not deleted or moved to another repository), `login`'s, with the key. Of all the
  matches, the earliest is taken, whatever its labels, and the rest are `duplicates`. `labels` only tag a new
  issue, and `assignees=` assign it once filed; `labelled` and `assigned` say whether the
  issue found or filed has them all (GitHub drops labels the writer can't set, and leaves out
  of an assignment people who can't be assigned, where it would refuse the filing with
  422). An assignment that fails never loses the issue just filed: the call answers `created`
  with its `number`, re-reading the issue when the assignment may have landed, and when it
  isn't `assigned`, `assignment_error` holds the failure, for the caller to keep the `number`
  for `known=` and retry the assignment. `since=` looks first
  only at comments updated since then, which saves reading a long thread when the marked comment
  is recent; before posting, the whole thread is read. A listing that reaches
  `max_pages` (50) without finding the marker raises `GitHubLookupIncomplete` and writes
  nothing. A found comment is left, or with `update=True` read directly and edited in place when
  its body differs.
- **Listings lag.** GitHub's listings show a just-written item seconds late: an issue has
  taken 3 seconds to appear in its creator's listing and 15 in the whole repository's. A
  repeat through the same client finds its write directly, and `known=` covers a new process
  that kept the answer. Where a listing and a direct read show the same item, the direct read
  counts.
  - *Comments.* Before posting, the comments listed are counted against the `comments` the issue
    or pull request itself counts. While the listing shows fewer, it is read again after 1, 2,
    4, 8 and 5 seconds, then `GitHubLookupIncomplete` is raised and nothing is posted. So a
    restart that kept no `id` posts no second comment, as long as that count is current:
    GitHub's documentation doesn't say whether it can lag too. A post costs one read more, and with
    `since=` the whole thread's listing.
  - *Issues.* GitHub has no count of one creator's issues to check, so an application that may
    file the same issue again within seconds of a restart stores the `number` it was answered
    and passes it. A new process without it, within about 15 seconds of another's filing, can
    file again; every later call then reports the duplicate in `duplicates`.
- **Races and retries.** One client's writes of the same marker take turns. Writers in other
  processes can both write; every later call then answers the earliest, and the others in
  `duplicates` (comments' ids, issues' numbers), which are reported and never deleted. A write
  whose answer was lost is never resent: the listing is read again after 1, 2, 4, 8 and 5
  seconds (a look that finds GitHub unavailable waits for the next; a rate limit the client
  doesn't wait out itself puts the next look past GitHub's `retry_after`, and when that is past
  the 20 seconds nothing more is sent), and not found by then, its `ambiguous` error is raised,
  with a note naming any such wait. A wait the client takes inside a look adds to the 20
  seconds. Retry such an error after about a minute, or after that wait when longer, not at
  once: GitHub may finish a large write after it timed out, and its listing may show it late.
  A read-only client looks up, and its refused write answers `refused`.
- **Inside a task step.** Put what makes the write one in the key: the claim token of
  `act_once`, or the task's id and step. Reconcile with the same call on `gh.read_only_view()`:
  `found` gives the id, and `refused` says none was found (pass `known=` when the id was kept:
  a listing can show a new write seconds late).
- **Check runs need no marker.** GitHub stores a check run's `external_id` as its creator gives
  it and returns it in every listing, so an application that creates check runs puts its task id
  there and finds its own check by it: `PullCheck.external_id`.
- **Model text.** `plain_text(text, limit=...)`, for any text a model wrote into a body, puts
  a zero-width space after each `@`, so it mentions no one (a mention can start a bot's
  command) while an address still reads as written, and removes the HTML comment delimiters
  `<!--` and `-->`, so a comment's text shows instead of hiding. Other HTML is left as it is.
  A character reference to `@`, numeric or named (`&commat;`), gets the same space, since
  GitHub renders it as a live mention.

#### A review, and a reply in its thread

`review_once(gh, repository, number, marker=..., login=..., commit_id=..., event=..., body=...,
comments=[...])` submits a pull request review once, and `reply_once(gh, repository, number,
comment_id, body, marker, login=...)` replies once in a review thread. Both answer a
`WrittenOnce` with the review's or reply's `id` and `url`, by the marker, trust, lookup, race and
lost-answer rules above:

```python
written = await github.review_once(
    gh, repo, 42, marker=github.Marker(f"reviewer/{head}"), login=await gh.login(),
    commit_id=head, event="COMMENT", body=summary,
    comments=[{"path": "src/app.py", "line": 12, "body": "This can be None."}],
)
```

- **Reviews.** The marker ends the review's body; `event` is `COMMENT`, `APPROVE` or
  `REQUEST_CHANGES`. A review not submitted yet (`PENDING`), such as a person's draft on a
  personal token's slot, never counts as the one. A found review is left as it is, whatever this
  call's event, body or comments. A comment takes `path`, `line` and `body`, with `side`,
  `start_line` and `start_side` for a range; a `position`, a blank `commit_id`, and a `COMMENT`
  or `REQUEST_CHANGES` with no body and no comments raise `ValueError` before any call. GitHub
  refuses a line outside the diff, a range across hunks, a path the pull doesn't change, a
  commit it doesn't know, or approving one's own pull request with `GitHubConflict`, and creates
  nothing, so the same key can then submit the review without its comments. GitHub has no count
  of a pull's reviews to wait on, so a review another process just submitted can be submitted
  again: keep the `id` and pass it as `known=`.
- **Replies.** The thread's first comment is read, and the reply posted to it, as GitHub replies
  to a thread's first comment only; any comment of the thread names it. Only replies in that
  thread count, so one key can reply once in each of several threads. Before posting, the review
  comments listed are counted against the pull's own `review_comments`, read again for about 20
  seconds while they are fewer, and the reply then posted. A comment on another pull request
  raises `GitHubNotFound`, and so does a deleted one unless a reply of the login's with the key
  answers it directly (the thread of a deleted reply can't be told). A blank body raises
  `ValueError`. Reply from a GitHub App's slot, or
  from a token's with no review of its own pending on the pull: GitHub may refuse the reply, or
  keep it in that draft, unseen.

#### One issue kept up to date

`keep_issue_current(gh, repository, title, body, marker, login=..., closed=...)` is for a report
that changes: it files the issue, edits its body when the text differs, or does nothing, and
answers `created`, `updated`, `unchanged` or `reopened`. An unchanged pass costs the issues
listing, the issue's own read and no write.

```python
kept = await github.keep_issue_current(
    gh, repo, f"Rollout of {version}", report, github.Marker(f"rollout/{version}", {"run": run}),
    login=await gh.login(), closed="reopen", comment="A repository failed.",
    replaces=lambda there: there.data.get("run", 0) < run,
)
```

- **Which issue.** The marker, trust, lookup and `known=` rules above decide, so an issue anyone
  else opened, or one that only quotes the marker, is never edited. Of several matches the
  earliest open one is kept, and the other open ones are `duplicates`; close one to settle it.
- **Closed.** `closed` has no default. When every match is closed, `"leave"` writes nothing,
  `"reopen"` opens the earliest again (`reopened`), with the body when it differs, and does so on
  each call even when a person closed it, and `"new"` files another issue. `state` says whether
  the issue is open.
- **People's changes.** The whole body is the caller's. Text a person added above the marker is
  replaced by the next call (GitHub keeps the body's edit history), and text added below the
  marker hides it, so the next call files a new issue: ask people to comment instead. The
  `title`, `labels` and `assignees` only go on a new issue, so a renamed issue keeps its name.
- **What differs.** The bodies are compared whole, the marker's data included, with line endings
  (`\r\n`) and trailing whitespace ignored, after the cut to `MAX_BODY_BYTES`. A body holding the
  time of the call differs on every call: leave the time out, or put a digest of the rest in the
  marker's data and compare it in `replaces`.
- **Older and newer.** Without `replaces`, the last call wins, whichever report is older. With
  it, a differing body is written only when `replaces(marker)` is true for the marker the issue
  has now; otherwise nothing is written (`unchanged`).
- **The comment.** `comment` is posted before the body is edited, and never when the issue is
  filed, unchanged, or reopened with the same text. A call that stopped between the two leaves
  the comment and the old body: the next call that edits the body finds the comment, changes its
  text if that differs, and posts no second one. The marker's data counts the body's edits
  under `cayu.update`, so the same text coming back later has a comment of its own; `replaces`
  isn't shown the count, and code that edits the body by other means must keep it. A comment GitHub refuses is raised and the body
  isn't edited: a locked issue needs a call with no comment.
- **Races.** The listing only says where to look. The issue is read directly before the call
  writes to it or answers `unchanged`, and only that read is acted on. The states of the other
  matches, so `duplicates` too, are the listing's, which can be seconds old: one a person has
  just reopened can be missed, and a later call sees it. GitHub's REST API supports no conditional `PATCH`, so an edit made between that
  read and the write is overwritten, with what it held in the body's edit history, and the next
  call of either writer edits it again if its text differs. Two processes that comment at once
  can both comment, or one can change the other's comment, and two that file within the
  listing's lag both file: later calls keep the earliest and name the other in `duplicates`.
- **Failures.** A write whose answer was lost is looked for for about 20 seconds, never resent:
  a filing in the listing, an edit by reading the issue. Not found by then, its `ambiguous` error
  is raised; call again. A read-only client answers `refused`, with `would` naming what it would
  have done, and its `refused` lists each write.

#### A pull request once

`open_pull_request_once(gh, repository, branch=..., base=..., title=..., body=..., files=...)`
opens a pull request of one commit once, its head `branch` the key: put the change's identity,
such as a digest of what it fixes, in the branch name.

```python
opened = await github.open_pull_request_once(
    gh, repo, branch=f"fixes/{digest}", base="main", title="Fix the flaky test", body=text,
    files={"tests/test_sync.py": fixed, "scripts/check.sh": script, "old.cfg": None},
    modes={"scripts/check.sh": "100755"}, keep_modes=True, draft=True,
)
```

- **Files.** Each path's text, or None to delete it. A path's mode is the one `modes` gives
  it: `100644` a file, `100755` an executable, `120000` a symlink whose text is its target.
  Any other path is `100644`, unless `keep_modes=True` keeps the mode it has in the tree the
  commit goes on (read one directory at a time along the paths, so a tree too large for
  GitHub to list whole is no matter); a new path is `100644`. The commit's parent is
  `parent=`, else the base's head, and its message `message=`, else the title.
  `draft=True` opens a draft where GitHub offers drafts (public repositories, and private ones
  on GitHub Team and Enterprise Cloud), and the answer's `draft` says whether it is one now.
  Binary files, labels and reviewers aren't covered: add labels once it is opened.
- **Lookup.** The branch's pull requests are listed first, open, closed and merged, even when
  the branch was deleted. The open one, else the newest, is answered `found` with its
  `number`, `url` and `state` (`PullState`), and the rest are `duplicates`. A closed or merged
  one is never reopened or replaced: GitHub would open a second pull request on that branch,
  so only this lookup stops one. A listing that reaches its page limit raises
  `GitHubLookupIncomplete`.
- **Writes.** Otherwise the Git Data API makes a tree and a commit on the parent, creates the
  branch at that commit and opens the pull request (`created`). A change already in the parent
  writes nothing and answers `unchanged`, with no `number`. The branch is never
  force-pushed. When the branch already exists, its pull requests are looked for again, into
  any base: one a rival writer opened first is answered `found`. A branch that exists with no
  pull request is opened as it is only when its
  newest commit puts `files` on its one parent, as an interrupted run (or a rival writer)
  leaves it, on this parent or an older one (what lies below that parent isn't checked, so key
  the branch name on the change). Any other branch is `leftover=`'s: `"refuse"`, the default,
  raises `GitHubConflict` and opens nothing; `"continue"` puts `files` on the branch's head in
  a commit of its own and opens the branch with what it held (a path to delete that the head
  lacks counts as deleted); `"reset"` gives the branch
  exactly the tree `files` make on the parent, in a commit whose parents are the branch's head
  and, when the branch doesn't hold the parent, the parent too, so the pull request's diff is
  the change alone. A reset is made only when every commit the branch has beyond the parent
  is by the client's own login (or committed by GitHub's `web-flow` for it), and raises
  `GitHubConflict` otherwise, naming who else committed. Both move the branch by a
  fast-forward, never forced, so a push made meanwhile is refused by GitHub rather than lost:
  the branch is then read again and opened only when it holds the tree that was to be
  written. Deleting a path the parent lacks raises `GitHubConflict` too, and a `branch` that
  is the `base` raises `ValueError` before any call. When GitHub refuses the pull request
  (422), it is looked for again for about 20 seconds: one another writer opened first is
  answered `found`, and otherwise the refusal is raised.
  A write whose answer was lost is never resent: the branch is read back, and the pull request
  looked for again after 1, 2, 4, 8 and 5 seconds. A lost tree or commit is raised; rerun the
  call, as nothing on GitHub names them yet.
- **Permissions.** The writes ask for `contents: write` and `pull_requests: write` only, so an
  App connection, or Cayu Cloud's broker, sends them with a token of just those. A client
  already narrowed with `with_permissions` is used as it is: files under `.github/workflows/`
  need `workflows: write` as well, and GitHub refuses them without it. A read-only client looks
  up and answers `refused`, with the first write in `refused`.

#### A commit on an open pull request

`commit_to_pull_request_once(gh, repository, number, head=..., files=..., message=...)` adds one
commit to an open pull request's branch once, for an application that has the changed files in
hand:

```python
try:
    pushed = await github.commit_to_pull_request_once(
        gh, repo, 42, head=head_sha, files={"src/sync.py": fixed}, message="Fix the retry",
        keep_modes=True, only_own_commits=True,
    )
except github.GitHubHeadMoved as moved:
    ...  # Someone else pushed: make the change again for moved.head.
```

- **The change.** `head` is the full sha of the head the change was made for: the commit goes on
  it and on nothing else. `files`, `modes` and `keep_modes` are `open_pull_request_once`'s, but
  a path to delete that isn't there counts as deleted. A file gives its place to a directory
  when it is deleted (None) in the same call, and a deleted directory holds only the paths
  `files` puts under it, those that didn't change included. A directory GitHub can't list whole
  (over 100,000 entries or 7 MB) raises `GitHubLookupIncomplete`. The answer's `commit` is the commit's sha.
- **Answers.** `created`; `found` when an earlier run's commit is on the branch; `unchanged`,
  with nothing written, when `head` has every file as asked, mode included; `refused` from a
  read-only client, with `would`.
- **A moved branch.** The branch itself is read, as a pull request can show a push late, and
  moved by a fast-forward, never forced, so a push made meanwhile is never lost. One thing isn't covered: someone who
  resets the branch to a commit below `head` between that read and the move has it undone. The
  commits they dropped are back under the new one, and the answer is `created`, as GitHub's REST
  API only checks that the branch's commit is below the new one. When the branch isn't at
  `head`, the call looks through the commits from `head` to it for one whose only parent is
  `head`, with this `message` and holding `files` as asked. That is this change, even when
  others pushed on top of it, undid it later, or the pull request was merged since. It looks no
  further back, as the commit can only be on `head`. With none, it raises `GitHubHeadMoved`,
  whose `head` is where the branch is now.
- **Running it again.** Keep `head`, `files` and `message`, and pass the same ones: a text made
  anew for each run isn't recognised. When GitHub refuses the move, or its answer is lost, the
  branch is read again: with the commit on it the call answers `created`, elsewhere it raises
  `GitHubHeadMoved`, and still at `head` it raises GitHub's own error, such as a branch rule's.
  A lost answer is looked for for about 20 seconds, never resent, and its `ambiguous` error
  raised when the commit isn't found. A lost tree or commit is raised at once; nothing on GitHub
  names it yet.
- **Refused before any write,** with `GitHubConflict`: a pull request that is closed or merged,
  comes from a fork, or whose branch is gone. With `only_own_commits=True`, also one whose head
  has a commit the base branch lacks by anyone but the client's login (GitHub's `web-flow` may
  have committed it). A merge of the base branch counts as its author's, so one a person made
  with the update button is refused; the base's own commits don't count. A pull request merged
  or closed between that read and the push still gets the commit on its branch.
- **Permissions.** The writes ask for `contents: write` only, and files under
  `.github/workflows/` need a client narrowed to `workflows: write` as well. Drafts, labels and
  checks of what the files held before are the caller's: read them at `head`.

#### Labels and sub-issues

Filing an issue often needs a label that exists, as GitHub drops one the writer can't create,
and a place under a tracking issue:

```python
await github.ensure_label(gh, repo, "triage", color="d73a4a")
filed = await github.file_issue_once(gh, repo, title, body, marker, login=login, labels=["triage"])
await github.link_sub_issue(gh, repo, tracker, child_id=filed.id)
```

Both look first, so they are safe to run again, and answer a `WriteOutcome`: `created`, `found`
when nothing had to change, or `refused` from a read-only client. `ensure_label` leaves an
existing label's colour and description as they are. `link_sub_issue` takes the child's `id`, not
its number, from any repository of the same owner. An issue has one parent: one that has another
raises `GitHubConflict` unless `replace_parent=True` moves it. A write whose answer was lost is
looked for, never resent. An issue's link and label need `issues: write`.

### A checkout of a commit

`checkout_commit(gh, repository, commit, destination)` makes a Git checkout through the client's
slot. A slot carries GitHub's REST API and no Git transport, so there is no `git clone` and no
token in the process; it is the same code on Cayu Cloud and with a local token or App key. It
needs `contents: read`, and `git` on the host:

```python
checkout = await github.checkout_commit(gh, "acme/widgets", head_sha, "work/widgets")
merge = await github.merge_base_into_checkout(
    gh, "acme/widgets", checkout.root, head=head_sha, base=newer_main_sha
)
for conflict in merge.conflicts:
    print(conflict.path, conflict.reason)
```

- **What it makes.** `commit` is a full sha, and `destination` a new or empty directory. The
  checkout holds the commit's files byte for byte as Git stores them, so without the line
  endings, encoding or filters `.gitattributes` asks for in a working tree, in one local commit on `main`. It has no history, and its `HEAD`
  isn't GitHub's commit id; the answer's `commit` and `tree` are GitHub's. It is a clean Git
  checkout, as [a coding run on any repository](coding-product.md#a-clone-of-any-repository)
  needs.
- **How it is proved.** The files come from GitHub's archive of the commit, and the Git tree they
  make must have the id GitHub gives for the commit's tree. What `.gitattributes` changed in the
  archive (`eol`, `ident`, `working-tree-encoding`) is undone first. A repository whose archive differs is
  refused: one that uses `export-ignore` or `export-subst` in `.gitattributes`, has a submodule,
  or puts Git LFS files in its archives. For those, and for history, use a Git remote with
  credentials of its own.
- **What it bounds.** The archive is untrusted. It is downloaded only from
  `codeload.github.com`, without a credential and without following another redirect, so the
  host needs to reach that name; GitHub Enterprise Server isn't supported. `CheckoutLimits` caps
  the download (512 MiB, 10 minutes), its unpacked size (2 GiB) and its files, links and
  directories (200,000). A path or symlink that leaves the checkout or leads into `.git`, a
  hard link and a device are refused.
- **A newer base.** `merge_base_into_checkout(gh, repository, root, head=, base=)` merges `base`
  into the checkout of `head`, from the files of the two and of the merge base GitHub names. The
  files at `root` must be exactly `head`'s, ignored ones included. `root` is replaced by a clean
  checkout of the result, again one commit. A conflict isn't an error: the files hold Git's
  markers and are listed in `conflicts`, each with Git's `reason`. After a merge, `head_tree` and
  `base_tree` can be compared with `HEAD` in the checkout; a `merge_base` equal to `base` says
  there was nothing to merge, and `root` wasn't touched. It needs Git 2.38 or later.
- **Failures.** `GitHubCheckoutRefused` says why the commit can't be a checkout, or the merge
  can't start; trying again doesn't help. `GitHubUnavailable` is a download that failed. Either
  way nothing is left at `destination`, and `root` is as it was. The link GitHub signs for a
  download is a credential: no error or log record holds it.

### Testing with a fake GitHub

`cayu.connectors.github.testing.FakeGitHub` is a connection client that answers from data, so an
application's tests run the real `GitHubClient`, with its paging, errors, rate limits and
read-only mode, without GitHub or the network:

```python
from cayu.connectors.github import GitHubClient
from cayu.connectors.github.testing import (
    Branch, Call, ChangedFile, CheckRun, Comment, Commit, CommitStatus, FakeGitHub, Issue,
    IssueEvent, Label, PullRequest, Release, Repository, Review, Tag, WorkflowRun, reply,
)

fake = FakeGitHub(login="my-agent[bot]")
pull = fake.add_pull("acme/widgets", 7, labels=["ready"], mergeable_unknown_reads=1)
ci = fake.add_workflow_run("acme/widgets", pull.head_sha, conclusion="failure")
fake.add_check_run("acme/widgets", pull.head_sha, "tests", run=ci, conclusion="failure")
gh = GitHubClient(fake)  # or fake.client()
await gh.post(f"/repos/acme/widgets/actions/runs/{ci.id}/rerun-failed-jobs")
assert ci.run_attempt == 2
assert not fake.unanswered
```

- **Data.** `add_repository`, `add_pull`, `add_issue`, `add_comment`, `add_review`,
  `add_workflow_run`, `add_check_run`, `add_status`, `add_release`, `add_commit`, `add_branch`,
  `add_tag`, `add_blob`, `add_label`, `add_event`, `set_file` and `set_log` answer plain objects
  (`Repository`, `PullRequest`, `Issue`, `Commit`, `Branch`, ...) a test may change, such as a
  pull's `head_sha` after a push or a branch's `commits`. Pulls and issues share their numbers;
  owner and name match ignoring case. `add_workflow_run` and `add_check_run` take an `id`
  (no object's id is given twice; `new_id()` makes one); so do `add_issue` and `add_pull`, whose
  `id` and a `node_id` every issue answer carries (a simplification: a pull's id is its
  issue's; GitHub's differ). A label given to an
  issue is added to the repository's `labels` (`Label`) unless it has one of that name,
  ignoring case. An issue's `sub_issues` are its children's ids, in link order,
  from any of its owner's repositories, as GitHub links them. A pull answers `mergeable: null` on its
  first `mergeable_unknown_reads` reads, and `mergeable_state: "behind"` only with
  `requires_up_to_date=True`, as under branch protection, when its compare with its base
  branch counts it behind. Its payload carries `base.sha` (its
  `base_sha`, else the base branch's head), the repository's `default_branch`, `private` and
  `visibility` (`internal=True` reads as a private `internal` one), and the head's repository:
  `head_repository` names a fork, null with `head_repository_deleted=True` as once a fork is
  deleted. Its `files` are its `ChangedFile`s; without them, what its head's tree changes since
  its merge base with its base branch's head (none without one, and a merge then lands none of
  the head's), kept when it merges; a `base_sha` other than that head is refused there, as the
  fake diffs and merges against the base branch only, as is a fork's pull without `files`; a closed pull's are read from its kept head, so none once that head is
  on its base. Logins ending in `[bot]` are bots.
- **History.** Each commit has its parents (a merge has two), and history is walked from a
  commit by them, newest first by commit date, as `git log` lists it. A `Branch`'s list of
  commits, newest first, is its first-parent history: on one, a commit's first parent is the
  next commit on the list (the default branch's list read first), followed by its own
  `parents` after the first (a merge's); off every list, or last on its list, a `Commit`'s
  parents are its own. A parent the fake knows nothing else of (not stored, on a branch, or a
  pull's, tag's, check's or status's commit), such as a placeholder, ends the history there. `add_commit(repository, branch=...)` moves the branch to a new commit
  with the old head as its parent, or, given other `parents`, to the commit's own history. A pull's head branch, the
  default branch and a pull's base read as branches too, at a made-up commit when the test gave
  none, which reads like any other. A compare `base...head` of two commits the test placed in
  the history (stored, on a branch's list, or a stored commit's parent) is GitHub's three-dot
  compare: `merge_base_commit` is the best common ancestor (the newest by date when there are
  several), `ahead_by` counts the commits only the head reaches, listed oldest first,
  `behind_by` those only the base reaches, and histories with no common ancestor are 404. Any
  other compare, such as one with a pull's head of no branch, reads the
  pull's `behind_by` and `ahead_by`. Every route counts a pull this one way: its compare, its
  `mergeable_state`, its merge and update-branch, and `read_pull`. A known commit's sha reads
  as that commit on every route, even after its branch moves elsewhere; only a branch's or
  tag's name reads as the commit it is at. Tags list newest added first. A file is read from
  the tree of the commit its ref names, raw with `RAW_MEDIA_TYPE` or as base64 JSON, as a blob
  is (`add_blob` answers git's sha).
- **Trees.** `Repository.trees` holds each tree by its sha, which is git's. Every
  commit has a tree: a Git Data API commit's or a merge's own (`Commit.tree`; a merge's is the
  base's files now with each path the head changed since their merge base set to the head's or
  removed, the head winning where both changed it; an update-branch's the same tree), any other's its first parent's, with the files `set_file` gave at the
  commit put on it (mode `100644`). `set_file` gives a file to the commit its ref names when it
  is called (a branch's head then, a tag's commit or a commit's sha), so the branch, tag or
  commit must exist first: any other ref is a `ValueError`. A branch the test gave no commits
  names a made-up commit, which its later commits descend from only while it heads an open
  pull, so give a branch its commits before its files. A branch only names a commit, so moving it changes no
  commit's files. A commit with its own tree keeps it: a file given to its history afterwards
  reads to it, and to a merge of it, as deleted.

  Contents, `git/trees`, the `tree.sha` of `git/commits/{sha}` and `commits/{sha}`, merges and
  the files a commit or pull changes all read these trees; a commit without `files` lists what
  its tree changes from its first parent's (no patches), so a merge commit lists only what it
  changes on the base, not a path the base already had as the head has it.

  Symlinks' contents, a directory's but by GitHub's `object` media type, submodules, refs other than branches, a protected branch's ref update,
  commit signatures and an author date other than the committer's aren't modelled.
- **Routes.** The repository itself, pulls (open from a branch, list, read, edit, files, merge,
  update-branch, reviews listed, read, submitted and their comments, review requests, review
  comments listed and read, a reply in a review thread), compare, commits (a branch's, one
  with its files, its git object, its pull requests, its check runs, statuses and combined status),
  branches, a branch's ref and its deletion,
  tags, file contents, a commit's archive (a 302 to a download the fake serves, so
  `checkout_commit` runs against it; give the commit a full sha, as `add_commit` does by itself),
  the Git Data API (blobs, trees, commits, a branch's ref created or
  moved), check runs (created by the fake's App), workflow runs (listed or
  read one by one) and their reruns, a job's log (a 302 to a download the fake serves through
  `download_transport`, which `GitHubClient` takes from it), issues (list, create, read, edit,
  events, assign and unassign, sub-issues and the parent), comments (list an
  issue's with `since`, or a repository's sorted newest or oldest first, create, read, edit),
  labels (an issue's, and the repository's listed, read and created), releases and a
  collaborator's permission. Listings page with GitHub's next-page links, `page_size` items a
  page at most. `listing_lag` leaves a new issue, comment, review or review comment out of
  listings until it is that old by `clock`, as GitHub's listings show one seconds late; a direct
  read finds it at once.
- **Nothing guessed.** A route, query filter, write body field or GraphQL operation the fake
  doesn't answer raises `NotImplementedError` and is kept in `unanswered`: assert it is empty, as
  an application may catch the error. `route(method, pattern, handler)` adds a repository route,
  answered with `reply(status, body)` from the `Call`.
- **Writes take effect** as GitHub's do, by `login`: a comment or issue appears with its id,
  `html_url` and time; labels change, each change a `labeled` or `unlabeled` event; only a
  collaborator is assigned, matched ignoring case: assigning anyone else leaves them out
  silently, and filing an issue naming them is refused 422, as on GitHub; an issue closes; a
  merge closes the pull and lands a `Commit` with its `commit_title` and `commit_message`
  (else `"<title> (#N)"` for a squash, GitHub's default) on top of its base `Branch`, the
  base's old head its parent, and for a merge commit the pull's head its second; the commits GitHub makes carry the accounts that made them, the REST API's top-level `author` and `committer` (`author_login` and `committer_login` on a `Commit`, which a test may set too); a deleted branch is in `deleted_branches`, and its commits keep their parents, as the fake records each branch's list of commits in `Repository.first_parents`; a check run is the fake's App's, in its check suite on the
  commit, with its `details_url` and `external_id`, completed when it has a conclusion, and replaces its earlier one of the same name in the
  latest listing (a login without `[bot]` is refused 403, as only an App creates check runs); an
  update-branch is accepted with 202, head unchanged until `finish_update` merges the base in
  as GitHub later does: a merge commit by `login`, the old head its first parent and the base's
  head its second, becomes the pull's head and its branch's; a rerun bumps `run_attempt` and queues new
  check runs for the jobs it reruns (those it replaced are listed only with `filter=all`), which
  `finish_run` completes; a tree puts each entry on its `base_tree`'s files in turn (`sha: null`
  deletes a path and everything under it); a ref moves only by fast-forward unless `force` is
  set; `replace_parent` moves a sub-issue from its old parent; a review is submitted whole, with
  a thread for each of its comments, which a test gives each file's `ChangedFile.patch` to place,
  and a reply joins its thread in a review GitHub makes for it, with no body. A review is refused
  422 for a comment's line outside its side's hunks, a range across hunks, a path the pull
  doesn't change, approving or asking changes of one's own pull, no body and no comments, an
  unknown commit, or a review of the login's pending; a reply while the login has a review
  pending is refused 422 too, conservatively, as GitHub may keep it in the draft instead. These
  422s carry the reviews endpoint's shape (`errors` a list of strings), their texts unverified:
  rely on the status. A pending review, a comment's `position`, a file without a patch, comments
  on a commit other than the head, and a reply to a reply aren't modelled; every review is
  listed and read, a pending one of another login's too. Refusals answer GitHub's status, text
  and order, as checked against
  GitHub, with its `documentation_url` and `status` in the body: a merge of a draft, a closed pull
  or one with conflicts (405), and one behind under `requires_up_to_date` (405; its text is
  unverified), then at a stale `sha` (409); an update-branch at a stale `expected_head_sha`, then
  of a closed or conflicting pull, then of one that isn't behind (422); a rerun of a run still
  going, or of failed jobs when none failed (403); a label whose name is taken (422
  `already_exists`); a pull of an unknown branch (422 `invalid`), or with an open pull already,
  no commits ahead or no common history (422 `custom`); and, each 422 without `errors`, a tree
  with no entries, an unknown `base_tree` or entry `sha`, both `sha` and `content`, a path under
  a file or a deletion of a path its base lacks; a commit of an unknown tree or parent; a ref
  that exists or names an unknown commit, or a move that isn't a fast-forward; a sub-issue
  under a pull, itself or its own sub-issue, linked already or with another parent, or from
  another owner's repository (the fake's own text: GitHub documents the rule, not its words);
  and a body
  missing a required field (other than a blob's `content`). A `sub_issue_id` of no issue or of
  a pull is 404, as is the parent of an issue without one. A collaborator's permission is set on the
  repository; anyone else's is `read` on a public repository and `none` on a private one, and a
  login that isn't a user (in `users`, a collaborator or an author) is 404. A closed pull's
  `mergeable` reads null.
- **Failures.** `fail(method, path_glob, status=, body=, headers=, times=)`,
  `rate_limit(..., retry_after=, secondary=)` (reset in wall-clock time, as GitHub's) and
  `refuse(code, ...)` (the slot's host: `upstream_failed` for no answer, or a refusal such as
  `scope_not_allowed`) answer the next matching calls; the first fault set up that matches
  answers.
- **Recording.** `requests` holds every `Call`, with its query, headers (the repository header
  included) and body, and `permissions`, what `with_permissions` narrowed it to; `writes()` the
  ones that would change GitHub. A call whose repository
  header doesn't name its repository is refused, as Cayu Cloud's connector refuses it.
- **Review threads.** `add_review_thread(repository, number, path, body, author=, line=,
  resolved=, outdated=)` opens one on a pull request and `add_thread_comment(repository, number,
  thread, body)` answers in it (`pending=True` for a review not submitted yet). The fake
  answers `read_review_threads`' query from them, paged; `forbid_graphql("reviewThreads")`
  makes that answer GraphQL's `FORBIDDEN`. An issue's or pull request's `author_association`
  is `NONE` unless the test says.
- **Required checks.** `Repository.required_checks` holds the names of the check runs and commit
  statuses a merge needs, which `read_pull(..., required_checks=True)` reads;
  `forbid_graphql("isRequired")` refuses that. The fake's own merges don't enforce them.
- **GraphQL.** There is no GraphQL engine: `on_graphql(name, answer)` answers the operation
  named `name` (the document's first definition, so not one that starts with a `fragment`) with
  `answer(variables, repository)`, the whole answer with its `data` and `errors`. The fake
  answers `read_pull`'s `PullRequestCompare` query itself, counted as the REST compare,
  resolving a branch but not a pull request's `refs/pull/N/head`, as GitHub's
  GraphQL doesn't; `read_pull` reads the rest from the fake's routes. It answers `list_pulls`'
  `PullRequestFacts` query (so the `github_list_pulls` tool too) from the same pull requests:
  their state, labels, reviews, mergeability (each read counts down
  `mergeable_unknown_reads`, and `list_pulls`' `Mergeable` re-read is answered too) and the
  head's check runs, workflow runs and statuses, most recently updated first, paged by
  `page_size`. An answer registered with `on_graphql` for any of these operations replaces the
  fake's own. It also answers the mutation with which
  [pull-request delivery](github-delivery.md) marks a draft ready. A named operation it has no
  answer for raises `NotImplementedError` naming it.

## GitHub tools

`github.tools(client=None, slot="github")` answers GitHub to a model, through `GitHubClient`
and the pull request read model above, so on Cayu Cloud the broker holds the credential. Its
read tools use a read-only view of the client, so they can't write. The write tools use
`write_slot` (default: `slot`): bind `slot` to a connection that can only read, and
`write_slot` to one that can write, as with Snowflake.

```python
from cayu.approvals import ToolArgumentReview
from cayu.connectors import github

app.register_agent(
    spec,
    tools=github.tools(
        include_writes=True, repositories=["acme/widgets"], reviewer_app="acme-reviewer"
    ),
    tool_policy=github.approval_policy(),
)
review = ToolArgumentReview(github.review_fields())
```

| Tool | Does | Effect | Needs approval |
| --- | --- | --- | --- |
| `github_read_pull` | A pull request's facts (`read_pull`): state, labels, head commit, mergeability, `behind_by`, CI checks (failed ones with their `job_id`, `run_id` and attempt, running ones by name, the `reviewer_app`'s apart; each list at most 30, with its `*_total`), standing reviews, its newest 20 comments and `gaps` | none | No |
| `github_list_pulls` | Pull requests in a `state` (`open` by default, `closed`, `merged`, `all`), most recently updated first, up to `limit` (20, at most 100), each in brief with its CI state, failed check names and `gaps` (such as reviews older than the 40 read); `complete` is false when there are more | none | No |
| `github_read_issue` | An issue, or a pull request's conversation: title, state, labels, body and its newest `comments` (20, at most 50) | none | No |
| `github_read_job_log` | The last `lines` (200, at most 2,000) of a GitHub Actions job's log, by `job_id` | none | No |
| `github_read_file` | A text file by `path` at a `ref` (the default branch when absent): its `text` and its blob's `sha`, from `start_line` and for `lines` when given; a directory's entries | none | No |
| `github_list_issues` | A repository's issues a page at a time, newest first, by `state` (`open` by default), `labels`, `since` and `sort`; `limit` (30, at most 100) and `page` | none | No |
| `github_comment` | Comment on a pull request or issue | external | Yes |
| `github_rerun_failed_jobs` | Rerun a workflow run's failed jobs, by `run_id`; with `head_sha`, only a run of that commit | external | Yes |
| `github_update_branch` | Merge the base branch into a pull request's head, only while the head is `head_sha` | external | Yes |
| `github_merge_pull` | Merge a pull request, only while its head is `head_sha`, with a `merge_method` (`merge`, `squash`, `rebase`; GitHub's default `merge` when absent) | external | Yes |

The write tools come only with `include_writes=True`. `approval_policy(inner)` asks for
approval before each, naming its target (`Merge acme/widgets#7 at head 1a2b3c4 (squash).`), and
`review_fields()` shows the approver the repository, the number, the head commit and the merge
method, the run id and head of a rerun, or the body of a comment.

- **Workflow files.** Updating a branch whose head changes files under `.github/workflows`
  needs GitHub's `workflows` permission too, which Cayu Cloud doesn't broker, so GitHub refuses
  that update through a slot.
- **Head guards.** A branch update sends `expected_head_sha` and a merge `sha`, so an approval
  given for one head commit can't act on a later push: GitHub refuses it, and the tool answers
  `github_conflict` with advice to read the pull request again. `head_sha` is the full commit.
  A rerun given `head_sha` reads the run first and refuses one of another commit the same way.
  A merge GitHub can't make as things stand (a draft, conflicts, required checks or reviews,
  405) answers `github_not_mergeable`.
- **Repositories.** The connection is the boundary: the GitHub App's installation and the
  binding's permissions. `repositories=[...]` also keeps the tools to those repositories: the
  model's schema lists them, and any other answers `repository_not_allowed` without a call.
  Names match ignoring case, as on GitHub.
- **Small answers.** Comment texts are shortened to 2,000 characters (`body_shortened: true`),
  and a check's name, title and summary to 200, 200 and 500; when the answer wouldn't fit in
  about 60 KiB, all of these are shortened together, down to 20 characters. An issue's body is
  cut to 8,000. A pull request's or issue's newest comments are read from the last pages, 25
  comments a page, however many there are; a page over the slot's answer limit leaves the
  comments out with a `comments` gap, and the rest of the answer stands. A log keeps its end,
  at most 40,000 characters and less when its encoded answer wouldn't fit, without colour
  codes, with `truncated: true` when anything was left out. A log's other control characters
  are shown as escapes (`\x07`), and a NUL in any of GitHub's text as `\x00`.
- **Files.** `sha` names the blob that was read, so a change drafted from `text` can name it as
  its precondition; `text` is the file's exactly. A long file is cut between lines: `next_line` is
  where to read on, and null at the end. Without `lines`, an answer is at most about 60 KiB, like
  the other tools'. A call that gives `lines` gets that many, up to the largest result Cayu
  stores, which the tool declares (`terminal_payload_limit(None)`). A first line too long for the
  answer is cut inside, with `line_cut: true`: `lines: 1` from it reads it whole, up to that
  larger bound. A file that isn't UTF-8 text answers `not_text` with its `sha` and
  `size`, and one over the slot's answer limit `file_too_large`. GitHub follows a symlink to a
  file, and lists at most 1,000 entries of a directory (`complete` is false at that many).
- **Issue lists.** The listing is GitHub's own, not its search, so filters are exact and the
  search rate limit isn't touched. GitHub lists pull requests among issues: they are left out and
  counted in `pull_requests_left_out`, so read on by `next_page`, not by how many came back. A
  body is cut like a comment's; read the whole issue with `github_read_issue`.
- **Reviews read in full.** `reviews_complete` is false, in a pull request's facts and in each
  listed one, when older reviews weren't read, so a standing review may be missing; read the
  pull request with `github_read_pull` before relying on its reviews.
- **Logs on Cayu Cloud.** A log read needs the Agent to reach GitHub's log storage, as under
  Redirects above. When the download fails the tool answers `log_unavailable`: don't retry, read
  the log from the check's `url`.
- **Plain comments.** `github_comment` posts the model's text through `plain_text` (see Write
  once): an `@` mentions no one, so it can't start a bot's command, and HTML comment delimiters
  are removed, so nothing is hidden. The approver sees the model's text before that change.
  `plain_comments=False` posts it as written, for applications that mean to mention. A comment
  isn't written once: a failure with `ambiguous: true` advises reading the latest comments
  before retrying (see Errors).
- **Unknown outcomes.** The write tools are `external`: when a restart leaves a call's outcome
  unknown, Cayu never makes it again on its own. `github_comment` carries a reconciler
  (`Tool.tool_effect_reconciler`), so registering it registers that too. A comment ends with a
  hidden marker naming its call by a digest of its idempotency key, added after `plain_text`,
  and a lookup (`reconcile_tool_effect` with `lookup=True`) reads the comments of the
  `repositories` the toolkit was given for one with that marker by the login the tool writes
  as. Without `repositories` the lookup is `unsupported` and only a receipt naming the comment
  is checked. The rerun, branch update and merge tools carry one too, which reads what the
  call's own arguments name: whether the pull request was merged by the tool's login at the
  call's head, whether the head has the tool's merge commit on the call's head, or whether the
  tool's login started an attempt of the run after the call was dispatched (see the
  [tool-effects guide](../src/cayu/guides/tool-effects.md#register-a-reconciler)).

## Errors

A call that fails answers a tool error (`is_error`) whose `structured` holds `error` (a code),
`message`, and `advice` where there is something to do. A write (a Slack post or update, a
Snowflake statement that isn't a read, any GitHub write tool) whose failure may have followed
the connector's carrying it out (no code, `upstream_failed`, `upstream_response_too_large`, any
code not refused before sending, a GitHub 5xx) also holds `ambiguous: true`, and its advice is to check whether it took
effect before retrying, in the tool's words (a GitHub comment: read the latest comments; a
rerun: read the run's attempts; a branch update: read the pull request's head; a merge: read
whether it was merged), whatever the table below says for its code:

| Code | Advice |
| --- | --- |
| `connection_unbound`, `connection_not_ready`, `connection_unavailable`, `credential_invalid` | An admin must bind the slot or reconnect its connection |
| `message_not_own` | Cayu Cloud has no record that this Agent posted the Slack message, so it can't edit or delete it; don't retry |
| `scope_not_allowed`, `path_not_allowed`, `method_not_allowed`, `connector_not_brokered` | Not allowed for this Agent; don't retry |
| `asker_required`, `asker_expired`, `asker_invalid`, `asker_not_member`, `own_connection_missing`, `connector_personal_off` | The slot uses the asking person's own connection and Cloud can't serve this person: nobody signed in is asking, their identity expired or isn't valid, they left the Organization, they haven't connected their own account, or an admin turned own connections to the connector off (see [People's own connections](cayu-cloud.md#peoples-own-connections)) |
| `too_many_calls` | Retry after `retry_after_seconds` (the broker's or the connector's `Retry-After`) |
| `upstream_failed`, `connection_failed`, `upstream_status` (5xx), `upstream_invalid_response` | A temporary failure; retry later (a running statement is read again on its own), unless `ambiguous: true` |
| `upstream_response_too_large` | Ask for less (with the statement handle when the statement finished) |
| `result_too_wide` | The columns alone don't fit: select fewer, or give them shorter names |
| `slack_error` | Slack's own `{"ok": false}` answer, its error in `slack_error` |
| `sql_error` | Snowflake refused the statement: its message, `snowflake_code`, `sql_state` and handle |
| `statement_timed_out` | The statement was cancelled at the tool's time |
| `sap_not_authorized` | SAP answered 401: the connection's credential was rejected, and an admin should check or rotate it; or 403: the communication arrangement or role for this service is missing in SAP |
| `sap_not_found` | SAP answered 404: check the service, entity set and field names |
| `sap_error` | SAP refused the read (4xx): its message, `sap_code` and `transaction_id` from a JSON error, or the `status` alone from an HTML or XML page |
| `query_not_allowed` | The broker refused a query option SAP reads don't take |
| `row_too_large` | One SAP row alone doesn't fit: select fewer fields or expand less |
| `github_not_found` | GitHub answered 404: check the repository and number; the connection may not see it |
| `github_permission_denied` | The connection lacks the permission GitHub names in `accepted_permissions`; an admin must grant it |
| `github_conflict` | GitHub refused it as things stand, such as a head that moved: read again first |
| `github_not_mergeable` | GitHub can't merge the pull request now (draft, closed, conflicts, behind, checks or reviews): read it first |
| `log_unavailable` | A job's log can't be downloaded from here; don't retry, use the check's `url` |
| `github_app_not_installed` | The GitHub App isn't installed on the repository |
| `github_error` | Any other GitHub refusal, with GitHub's words and `status` |
| `repository_not_allowed` | The GitHub tools weren't given this repository |
| `invalid_arguments`, `not_a_read`, `deadline_too_close` | Fix the call |

An error in the tool's own code still raises, as in any tool.
