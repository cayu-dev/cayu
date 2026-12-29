# Managed settings

An Agent deployed to Cayu Cloud can have its settings managed from the portal,
the API and the `cayu cloud` CLI. The code gives every default; a value set in
Cloud overrides it until someone clears it.

Cayu owns the schema of an Agent's own settings: each part of the application
declares the settings it has, and the running Release publishes the assembled
schema to Cloud when it starts. Cloud renders the portal's form from that
schema, so a new setting needs no Cloud or portal change. Platform settings
(sleep, CPU and memory, schedules, sign-in) are Cloud's own and use the same
descriptor.

## Declaring settings

A part declares its settings where it is registered, so an application
assembled by hand gets them as well as a scaffolded one. Keys are relative to
the part; registration puts the part's namespace in front and sets the owner.

| Where | Key | Owner |
| --- | --- | --- |
| `register_agent(spec, settings=[...])` | `agent.<agent>.<key>` | `agent:<agent>` |
| `register_provider(provider, settings=[...])` | `provider.<provider>.<key>` | `provider:<provider>` |
| `register_environment_factory(spec, factory, settings=[...])` | `environment.<environment>.<key>` | `environment:<environment>` |
| `app.declare_settings([...])` | `app.<key>` | `app` |

```python
from cayu import AgentSpec, CayuApp
from cayu.managed_settings import (
    ManagedSetting,
    model_setting,
    provider_option_setting,
    thinking_effort_setting,
)

app.register_agent(
    AgentSpec(name="reviewer", model="claude-sonnet-4-6", provider_options={"temperature": 0.2}),
    settings=[
        model_setting(),
        thinking_effort_setting(),
        provider_option_setting("temperature", type="number", label="Temperature", maximum=1),
        ManagedSetting(key="max_files", type="int", label="Files per review", default=20, minimum=1),
    ],
)
```

### Lists and maps

`list_setting` declares a list of strings, and `map_setting` a map from strings
to strings. Each item (a map's key) must match `item_pattern` or be one of
`item_choices`; a map's values must match `value_pattern` or be one of
`value_choices`. `max_items` caps the count and `max_length` (4096 unless given)
the length of the whole value. Patterns are Python regular expressions that must
match the whole item.

```python
from cayu.managed_settings import list_setting, map_setting

REPOSITORY = r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+"

app.declare_settings(
    [
        list_setting(
            "repositories",
            label="Repositories",
            item_pattern=REPOSITORY,
            max_items=100,
            applies="live",
        ),
        map_setting(
            "merge_modes",
            label="Merge modes",
            item_pattern=REPOSITORY,
            value_choices=("report", "approve", "auto"),
            default={"example/app": "report"},
            applies="live",
        ),
    ]
)

app.managed_setting_value("app.repositories")  # ("example/app", "example/web")
app.managed_setting_value("app.merge_modes")  # {"example/app": "approve"}
```

Both are `string` settings with a `format` (`list` or `map`), so a Cloud that
doesn't know `format` still takes them. The value is written and stored as text, items separated by commas or line breaks
and a map's entries as `KEY=VALUE`: `example/app,example/web` and
`example/app=approve,example/web=auto`. Spaces around items are
dropped, a repeated list item counts once, and a repeated map key is refused, so
items can't contain a comma or a line break and a map's keys can't contain `=`.
The application reads a tuple for a list and a dict for a map, empty when there is
no value. A value with an item that doesn't fit is refused with a reason that
names the item; `ManagedSetting.validate_value` gives the check and the stored
text, and `read_value` the tuple or dict.

### A value from the environment

`ManagedSetting(env="NAME")` names an environment variable whose value applies
when Cloud has none, so a setting declared once works on Cayu Cloud and on a
laptop or in a test. The text is read by the setting's type
(`ManagedSetting.parse_text`): a `bool` takes `true`/`false`, `1`/`0`, `yes`/`no`
or `on`/`off` in any case, an `int` or `number` a number, a list or map its
comma-separated text. Blank text counts as unset, except for `string`, `list`
and `map` settings, where it is the empty value. A variable whose text doesn't fit
is ignored with a warning, and the default applies.

```python
list_setting("repositories", label="Repositories", item_pattern=REPOSITORY,
             env="APP_REPOSITORIES")
ManagedSetting(key="introduce", type="bool", label="Introduce first",
               default=True, env="APP_INTRODUCE")
```

The order is Cloud's value, then the environment's, then the code's default. The
descriptor names the variable (`env`), but Cloud shows the code's default as the
Release's value even where the variable is set on the Agent, so on Cloud set the
value in Cloud rather than in the environment. The settings Cayu applies to an
agent itself (`model`, `thinking.effort`, `provider_options.*`) can't take `env`.

A `restart` setting keeps what its variable held when the setting was declared,
as it keeps Cloud's value from the build: changing the variable in a running
process doesn't change the value until the process starts again.

### Reading a value and its source

`app.read_managed_setting(key)` returns a `ManagedSettingReading`: the `value`
`managed_setting_value` would return, its `source` (`"cloud"`, `"environment"`
or `"default"`), the `env` variable it reads, and `refused`, why a value from
Cloud or the environment wasn't used when one was there.
`app.read_managed_settings()` returns one for every declared setting, sorted by
key, which is what a project's `status` command prints:

```python
for reading in app.read_managed_settings():
    if reading.key.startswith("app."):
        print(reading.key, reading.value, reading.source, reading.refused or "")
```

### Deciding a tool call from a setting

`SettingToolPolicy` turns an `enum` setting, or a `map_setting` whose values are
choices, into a tool policy decision. It reads the value as the setting's
`applies` says: a `live` setting when each call is authorized, a `next_session`
one (the default) when the session starts. The session keeps the
`next_session` values it started with in its metadata, under
`cayu:session_settings`, as it keeps its model, so a changed value applies to new
sessions and not to running or resumed ones. Route the policy to the tools it
decides with `ToolPolicyRouter`:

```python
from cayu.managed_settings import map_setting
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy, SettingToolPolicy, ToolPolicyDecision, ToolPolicyRouter,
)

app.declare_settings([map_setting(
    "merge_modes", label="Merge modes", item_pattern=r"[\w.-]+/[\w.-]+",
    value_choices=("report", "approve", "auto"), default={}, env="APP_MERGE_MODES")])
policy = ToolPolicyRouter(
    {"merge_pull_request": SettingToolPolicy(
        app, "app.merge_modes",
        {"auto": ToolPolicyDecision.ALLOW,
         "approve": ToolPolicyDecision.REQUIRE_APPROVAL,
         "report": ToolPolicyDecision.DENY},
        key_argument="repository")},
    default=AlwaysRequireApprovalToolPolicy())
```

A repository with no entry, a refused value or a missing argument gets
`otherwise` (deny by default), and so does every call while the setting's
declaration doesn't fit the policy. `cayu check` reports such a setting
(`TOOL_POLICY_SETTING_INVALID`) and says which values let the tool run without
approval.

When another tool runs the tool in a workspace it built, an allowing value from
Cayu Cloud means "needs approval" there, so the run is refused (see
[Running another tool in another workspace](runtime-contracts.md#running-another-tool-in-another-workspace)).

Presets and factories that register a part for you pass `settings` through
(`WebBridgeProfile.register_agent`, `register_coding_environment`) and never
declare settings of their own on the part's behalf.

A part's name becomes one segment of the key, so only parts whose name uses
lowercase letters, digits, `_` and `-` can declare settings. A declaration that
contains one of the application's secret values, repeats a key, or would push
the schema over its limits is refused when it is made.

### Settings Cayu applies for an agent

Some agent keys are applied by Cayu itself, with the agent's own value as the
default:

- `model` (`model_setting()`, deprecated): the model new sessions use. A string,
  or an enum when you pass `choices`. It applies at `next_session` (or
  `restart`). Declare a model slot instead (`app.require_model(SLOT,
  default=MODEL)` and `register_agent(..., model_slot=SLOT)`; see
  [Model slots](cayu-cloud.md#model-slots)), which Cayu
  Cloud binds per Agent. Calling `model_setting()` warns with a
  `DeprecationWarning`, and `cayu check` reports `MODEL_SETTING_DEPRECATED`.
  Until the setting is removed, an agent registered with it uses a model slot
  named after it (`_` as `-`) whose default is the agent's own model: a model
  bound to that slot wins, otherwise the setting's value applies.
- `thinking.effort` (`thinking_effort_setting()`): an enum of thinking efforts.
- `provider_options.<name>` (`provider_option_setting(name, ...)`): one scalar
  provider option.

Thinking and provider options apply only at `restart`, because a session's
execution profile fingerprints them: changing them between sessions would stop a
resumed session from matching the profile it started with. Any other key is the
application's own, and it reads the value itself.

### The Agent's timezone

`current_time_tool(app)` declares `app.timezone` (`timezone_setting()`), an IANA
zone name with default `UTC`, and returns the tool that tells the model the time
in it. The setting is `live`: the next call uses a changed value. A name that is
not an available zone leaves the tool answering in UTC and saying so.

### Settings the framework declares

Every application also declares, with owner `config`, these `CayuConfig`
fields, so a hand-assembled application has a schema even without declarations
of its own:

| Key | Applies |
| --- | --- |
| `config.run.max_steps` | `next_session` |
| `config.run.limits.max_input_tokens`, `max_output_tokens`, `max_total_tokens`, `max_tool_calls`, `max_elapsed_seconds` | `next_session` |
| `config.run.ceiling.max_steps`, `max_input_tokens`, `max_output_tokens`, `max_total_tokens`, `max_tool_calls`, `max_elapsed_seconds` | `next_session` |
| `config.run.retry_policy.max_attempts` | `next_session` |
| `config.run.thinking.effort` | `restart` |

Their defaults are the application's `CayuConfig`.

Each application budget limit (`CayuApp(budget_policy=...)`) declares its
amount, `budget.<name>.max_estimated_cost`, with owner `budget:<name>`. The
name is the limit's scope, its key and its window: `app`, `app-month`,
`agent-reviewer`, `agent-reviewer-86400s`. A limit whose name is not unique, or
that can't be part of a key, is left out.
The amount of a limit with a `reservation` is `live`: [a change holds for the next
call](#change-a-budget-while-work-runs). The amount of any other limit applies at `restart`.

The `config.run.ceiling.*` settings are maximums (`RunCeiling`): a request or
the code's defaults may ask for less, never more, and a request with no limit
gets the ceiling. Two budget ceilings are declared whether or not the code has a
budget policy, with no default: `budget.ceiling.app-day` and
`budget.ceiling.app-month`, the most the whole Agent may spend in a calendar day
or month (UTC), in US dollars priced with `default_price_book()`. One that is set
holds beside the code's own limits, so the lower amount wins. It isn't part of
`app.budget_policy` or the execution profile. They are `live`: a worker follows a new or
lower ceiling once it has read it, which it does every 25 seconds by default, so
setting one doesn't stop work at once. See [What a ceiling
holds](#what-a-ceiling-holds). Changing the application's
budget limits changes the execution profile, so a session started before the
change is refused on resume like after any other budget policy change.
The amount of a limit with a `reservation` is the exception: it isn't in the profile.

A budget ceiling uses Cayu's default price book, and the prices in the Cayu Gateway's
catalog for models served through it. The catalog is read when a ceiling's check needs
one of those prices, at most once every 300 seconds while it can be read:

- A step on a Gateway model needs its price from the current catalog. If the catalog
  can't be read, the step waits through the same retries as a call to the Gateway, and
  then the ceiling refuses it. Resume the session once the Gateway is back.
  A failure the Gateway call wouldn't retry, such as HTTP 403, refuses the step at
  once, and a `Retry-After` is waited out. A run's `max_elapsed_seconds` bounds the
  wait before each step, and the run stops at that limit as it does during a model call.
- A run on another provider needs the catalog only to count what the application already
  spent through the Gateway, and only when this process hasn't read those prices yet. It
  asks once, without retrying. If that fails, the ceiling can't count the spend and
  refuses the step.
  Spend without a price on any other provider doesn't ask the Gateway, since only
  that provider's prices could count it: the cost totals count such steps by provider.

Spend counts at the prices the process read last, also for a model that has since left
the catalog. Limits your code sets are priced the same way when they have no book of
their own, with a `reservation` or without; one with its own book keeps it (the
providers guide, "Optional catalog-priced local budgets").

### What a ceiling holds

Each model call first holds the most it can cost under every ceiling that is set, and
settles at what it did cost. Calls that run at the same time, on any number of workers
sharing a budget ledger, can't pass the ceiling together. This covers model steps, their
retries and failovers, context compaction, `ctx.inference` and `BudgetCharges`.

- **What is held.** The whole request at the input price, one token for each byte, and the
  most output the call can return: the output cap it sends, or else the model's own limit.
  In a session's later steps, what the provider counted for the messages it already got
  stands for their bytes, which is about a quarter for ordinary text. Input that isn't in
  the request is held at the model's context window: files until the provider has counted
  them, and always a conversation or prompt the options name and the results of hosted
  tools. A service that calls its tools several times in one answer can count more. `ctx.inference` holds the limits the tool gave it, and
  `BudgetCharges` its allowance.
- **A low ceiling refuses earlier.** A call is refused when what is left is less than it
  could cost, also when it would have cost much less. Most of what a
  call holds is usually its maximum output, so set an output cap in the agent's
  `provider_options` (`{"openai": {"max_output_tokens": 8000}}`), above all when many calls
  run at once, or raise the ceiling.
- **A call without a known price is refused**, never counted as free: a model without a
  price, or one with a fee per request when the provider's client may repeat a request.
- **A call whose size nothing bounds is only checked**, and a warning names the model and
  the setting that gives it a bound: a model without a known output limit or context window
  when the request sets no output cap, or such input without a known window.
- **A call whose end is unknown** counts at all it held.
- **What was spent before the ceiling was set** (or while it was cleared) is recorded as
  opening spend in the ledger before holds are taken, so calls that run at once across
  workers sharing a bundled ledger stay within the ceiling. Calls already in flight without
  a hold count once they finish; a custom `BudgetLedger` keeps the pre-call check.
- **The budget ledger has to be as durable as the sessions**, which `open_application_stores`
  takes care of. With a durable session store and a ledger kept in memory, a ceiling is
  only checked before each call, and a warning says so.
- **External agents are only checked.** Their CLI sends the model calls, so a ceiling can
  refuse to start or continue a run, but the calls in between aren't held. A changed
  ceiling counts from the next check.
  That also holds for a run that another process goes on with after a restart.

### Change a budget while work runs

A limit with a `reservation`, and a ceiling, reads its amount each time a model call
reserves, so a change needs no restart:

- **How soon.** Each process reads Cloud's settings every 25 seconds by default, and at
  most every 30. The first one that knows the new amount and is about to check a budget
  stores it in the budget ledger, also when the new amount stops that call. From then on it
  holds for the next call of every worker on that ledger, also of one that can't reach Cloud.
  Until then a worker follows once it has read the change itself. After a raise, a worker
  still refuses at the old amount until its own read.
- **Work in progress.** A call that was already sent finishes and settles. Reservations
  above a lowered amount stay and count, and the next call is refused until it fits. A
  retry is a new reservation, so it can be refused too.
- **Paused sessions** resume under the amount the limit has then, with nothing to adopt.
- **Clear the value** and the code's amount applies again. A worker keeps a cleared ceiling
  until its own next read.
- **During a deploy**, a worker on a Cayu version without this keeps the amount it
  started with.

Applications that share a ledger each have their own amount. A `BudgetLedger` of your own,
also one that replaces `reserve` or `reserve_batch` of a bundled one, gets the amount its
process read last and has to admit by it, so there each worker follows its own reads.
If Cloud's database was restored from a backup, its earlier settings hold once the stored
answer has expired, which takes at most 5 minutes.

### When a setting applies

- `restart`: read when the application is built. Cloud republishes the service
  when one changes.
- `next_session`: read when a session starts. Running sessions, and sessions
  that resume, keep the values they started with.
- `live`: read whenever the application asks for the value. Use it only for settings
  that are safe to change while a session runs. Of Cayu's own, the amount of a budget
  limit with a `reservation`, the budget ceilings and `inbox.ask_tools` are live.

### Scaffolded projects

`cayu new` declares a `primary` model slot in `agents/registration.py` and
registers the starter agent on it (and the coding preset's reviewer), so a
deployed Agent's model is bound in Cayu Cloud and defaults to the model in
`agents/agent.py`. The run limits and retries come with every application.
`configuration/settings.py` still reads `CAYU_MODEL` as a fallback default until
the model slots replace it; a model bound in Cloud overrides it. Add a project's
own settings in `build_app` with `app.declare_settings([...])`, and pass
`settings=` when registering further agents. A coding project declares them in
`configure_application(app)` in `configuration/application.py`, which `build_app()`
and `build_coding_product_application()` both run.

`inbox.ask_tools` says whether an agent asked about an inbox item may look things up
([Inbox](inbox.md#let-an-answer-look-things-up)). It is `live`: a change applies to the next
question.

## The Release's schema

`app.managed_settings_schema()` returns the assembled
`cayu.managed-settings-schema/v1` document. It is also the `settings` section of
`app.describe()`, which the manifest fingerprint covers. The settings are sorted
by key, and `digest` is the SHA-256 of their canonical JSON (keys sorted, no
spaces, UTF-8 without escaping):

```python
json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
```

A schema holds at most 500 settings and 256 KiB. Cayu refuses to assemble a
larger one, at the declaration that would exceed a limit, instead of truncating
it.

When the server starts in Cloud, the agent registry registration
(`PUT /v1/applications/{id}/agent-registry/releases/{release}`, see
[cloud-inventory.md](cloud-inventory.md)) carries the schema in its optional
`settings_schema` field, so Cloud has the schema of the Release that is actually
running, however the application was assembled. If Cloud refuses the schema with
422, the Runtime registers again without it and keeps reporting tools and use.
`cayu cloud deploy` still sends only the deployment manifest: building the
application on a laptop at deploy fails whenever its dependencies aren't
installed there.

## How the Agent applies Cloud's values

`ManagedSettings` (in `cayu.managed_settings`) reads the Agent's effective
values from Cloud and reports what the process applied. It is on only in Cloud:
`CayuApp` creates it from `CAYU_CLOUD_API_URL`, `CAYU_CLOUD_APPLICATION_ID`,
`CAYU_CLOUD_REGISTRY_TOKEN` and the Release id (`CAYU_RELEASE_ID` or
`release_identity`), the same credential the agent registry uses. Without them
the code's defaults apply and nothing polls. To supply your own channel, pass
`CayuApp(managed_settings=ManagedSettings(channel))`.

An app that shows people how to change a setting from the CLI can print
`cayu cloud settings set --application "$CAYU_CLOUD_APPLICATION_ID" KEY=VALUE`:
the Agent's id is the `application` slug in its `cayu-cloud.toml`, and
`--application` takes it as well as the Agent's name.

- When the application is built, it reads Cloud's values once (5-second
  timeout). `restart` settings come from that read for the life of the process:
  config fields and budget amounts in the `CayuApp` constructor, an agent's
  thinking and provider options when it registers. An agent's `restart` model
  is chosen, like a `next_session` one, when a session starts, from the value read
  at build.
- `create_server`, `mount_cayu` (so `cayu serve`) and `cayu worker` call
  `await app.start_managed_settings(role="web" | "worker")`, which reads again
  and then every 25 seconds. `app.aclose()` stops it. Custom hosts call the same
  method; one-shot processes such as schedules use the read made at build.
- `next_session` settings apply when a session starts. Config fields swap the
  application's effective `CayuConfig` (`app.config`), so
  `with_application_run_defaults` gives new runs the managed `max_steps`, limits
  and retries, and their provenance becomes `"managed"`. An agent's `model` is
  chosen in session preparation.
- The order is: an explicit `RunRequest` value, then the value from Cloud, then
  the code's default. The run ceiling then caps whichever applies.
- Running sessions, and sessions that resume, keep the values they started
  with: a session records its model, and a resume inherits the run controls the
  session was admitted with, so its execution profile still matches. A new run
  resolves its retry policy once, when its defaults are applied (a durable
  subagent gets it when it is submitted, so a queued child keeps it). A queued durable
  subagent keeps the model it was prepared with, and a participant session the
  model and run controls it was created with, as long as the process that runs it
  applied them.
- `session.started` records `managed_settings`: the snapshot's `revision` and the
  values from Cloud the session started with, leaving out any it doesn't use (an
  explicit request field, or a model or run control it kept from earlier).
- A value this process can't use is refused, and the code's default applies: it
  doesn't fit its descriptor, `CayuConfig` rejects it, the agent's provider
  refuses the model (`preflight_model_target`), or a `secret_ref` names an
  environment variable that isn't set.
- The application reads its own settings with
  `app.managed_setting_value("app.search_key")`: Cloud's value when it is set and
  usable, else the setting's `env` variable when it is set and valid, else the
  default. A `restart` setting returns the value read at build.
  `app.read_managed_setting(key)` also says where the value came from.

When Cloud can't be reached, the last good snapshot stays in use. When it never
got one, the code's defaults apply. When Cloud has no schema for the Release yet
(409 `settings_schema_missing`), the defaults apply and the next poll tries
again.

A Cloud-connected `cayu worker` waits for a current snapshot before starting
its entrypoint, recovery or evaluation work. It can still stop or drain during
this wait. An until-idle invocation reports an error if no current snapshot is
available. If a restart setting changed since the application was built, the
worker exits before starting work so a new process can build with that value.
After startup, polling keeps the last good values through an outage.

After each read the controller reports to Cloud when what it applied changed,
and at least every 5 minutes: `applied` with the snapshot's revision, `stale`
once the snapshot is past `valid_until`, or `unreported` (revision `null`) when
it never got one. Each declared setting is `adopted`, `default` (no value in
Cloud), or `refused` with a reason. A `restart` setting whose value changed since
the process started is refused with "takes effect when the service restarts"
until Cloud's republish replaces the process. Reports never carry values.

## Contracts

These are the documents of the `v1` contract between the Runtime and Cloud. All
are JSON in UTF-8, times are RFC 3339 in UTC, and readers ignore fields they
don't know, so either side can add optional fields within `v1`.

### Setting descriptor

One setting. The Runtime emits these for Agent settings; Cloud uses the same
shape for platform settings, which may also carry `admin_only`, `locked` and
`locked_reason`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "urn:cayu:managed-setting/v1",
  "title": "Managed setting descriptor",
  "type": "object",
  "required": ["key", "owner", "type", "default", "applies", "label"],
  "properties": {
    "key": {
      "type": "string",
      "maxLength": 128,
      "pattern": "^[a-z][a-z0-9_]*(\\.[a-z0-9_-]+)*$"
    },
    "owner": {"type": "string", "minLength": 1, "maxLength": 128},
    "type": {"enum": ["bool", "int", "number", "string", "enum", "secret_ref"]},
    "default": {"type": ["boolean", "integer", "number", "string", "null"]},
    "minimum": {"type": "number"},
    "maximum": {"type": "number"},
    "max_length": {"type": "integer", "minimum": 1, "maximum": 4096},
    "choices": {
      "type": "array",
      "minItems": 1,
      "maxItems": 100,
      "items": {
        "type": "object",
        "required": ["value", "label"],
        "properties": {"value": {"type": "string"}, "label": {"type": "string"}}
      }
    },
    "applies": {"enum": ["restart", "next_session", "live"]},
    "label": {"type": "string", "minLength": 1, "maxLength": 80},
    "description": {"type": "string", "maxLength": 500},
    "format": {"enum": ["list", "map"]},
    "item_pattern": {"type": "string", "minLength": 1, "maxLength": 500},
    "item_choices": {"$ref": "#/properties/choices"},
    "value_pattern": {"type": "string", "minLength": 1, "maxLength": 500},
    "value_choices": {"$ref": "#/properties/choices"},
    "max_items": {"type": "integer", "minimum": 1, "maximum": 500},
    "env": {"type": "string", "pattern": "^[A-Z_][A-Z0-9_]{0,127}$"},
    "admin_only": {"type": "boolean"},
    "locked": {"type": "boolean"},
    "locked_reason": {"type": "string"}
  },
  "allOf": [
    {
      "if": {"required": ["format"]},
      "then": {"properties": {"type": {"const": "string"}}},
      "else": {
        "not": {
          "anyOf": [
            {"required": ["item_pattern"]},
            {"required": ["item_choices"]},
            {"required": ["value_pattern"]},
            {"required": ["value_choices"]},
            {"required": ["max_items"]}
          ]
        }
      }
    },
    {
      "if": {"properties": {"type": {"const": "bool"}}},
      "then": {"properties": {"default": {"type": ["boolean", "null"]}}}
    },
    {
      "if": {"properties": {"type": {"const": "int"}}},
      "then": {"properties": {"default": {"type": ["integer", "null"]}}}
    },
    {
      "if": {"properties": {"type": {"const": "number"}}},
      "then": {"properties": {"default": {"type": ["number", "null"]}}}
    },
    {
      "if": {"properties": {"type": {"const": "string"}}},
      "then": {
        "required": ["max_length"],
        "properties": {"default": {"type": ["string", "null"]}}
      }
    },
    {
      "if": {"properties": {"type": {"const": "enum"}}},
      "then": {
        "required": ["choices"],
        "properties": {"default": {"type": ["string", "null"]}}
      }
    },
    {
      "if": {"properties": {"type": {"const": "secret_ref"}}},
      "then": {
        "properties": {
          "default": {"type": ["string", "null"], "pattern": "^[A-Z_][A-Z0-9_]{0,127}$"}
        }
      }
    }
  ]
}
```

An Agent setting's key has at least one dot, so each is namespaced by its part
(the Release schema below requires it); only Cloud's platform settings may be a
single segment, such as `sign_in`. Rules the schema can't express: `minimum` and `maximum` apply only to `int` and
`number`; a non-null default must be valid for the type (within bounds, at most
`max_length` characters, one of the `choices`); enum choice values are distinct;
a key is unique within its namespace. A `secret_ref` value is the name of an
environment variable on the Agent, never a secret value.

A list or map setting is a `string` setting with `format` (`list` or `map`); a
reader that doesn't know `format` treats it as plain text, so a Cloud or Release
without it still takes the setting and its value. Its value is the items joined
with commas, a map's entries as `KEY=VALUE`, and each item (a map's key) matches
`item_pattern` or is one of `item_choices`, each map value matches
`value_pattern` or is one of `value_choices`, at most `max_items` of them.
`item_pattern` and `item_choices` (and `value_pattern` and `value_choices`) are
not given together, and the `value_` fields only with `map`. Patterns are Python
regular expressions matched against the whole item. Cayu's
`ManagedSetting.from_descriptor(descriptor).validate_value(value)` is the check,
naming the items that don't fit. `env` names the environment variable whose
value the Agent uses when Cloud has none; Cloud only shows it.

### Release schema: `cayu.managed-settings-schema/v1`

Published by the Runtime in the registry registration's `settings_schema`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "urn:cayu:managed-settings-schema/v1",
  "title": "A Release's managed settings schema",
  "type": "object",
  "required": ["contract", "digest", "settings"],
  "properties": {
    "contract": {"const": "cayu.managed-settings-schema/v1"},
    "digest": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
    "settings": {
      "type": "array",
      "maxItems": 500,
      "items": {
        "$ref": "urn:cayu:managed-setting/v1",
        "properties": {
          "key": {"pattern": "^[a-z][a-z0-9_]*(\\.[a-z0-9_-]+)+$"}
        }
      }
    }
  }
}
```

`settings` is sorted by key with unique keys, the whole document is at most
256 KiB, and `digest` is computed as above. Cloud recomputes the digest and
refuses a mismatch, an over-limit or an invalid schema with 422, keeping the rest
of the registration. Older Releases leave the field out, and Cloud shows their
Agent settings as waiting for the Release to start.

### Effective values: `cayu.managed-settings-values/v1`

`GET /v1/applications/{id}/settings/effective?release={release_id}`, with
`Authorization: Bearer <registry token>`. Another Agent's token gets 404, and the
response is `Cache-Control: no-store`. If Cloud has no schema for the Release
yet, it answers 409 `{"code": "settings_schema_missing"}`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "urn:cayu:managed-settings-values/v1",
  "title": "Effective Agent settings for one Release",
  "type": "object",
  "required": [
    "contract",
    "application_id",
    "release_id",
    "schema_digest",
    "revision",
    "valid_until",
    "values"
  ],
  "properties": {
    "contract": {"const": "cayu.managed-settings-values/v1"},
    "application_id": {"type": "string"},
    "release_id": {"type": "string"},
    "schema_digest": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
    "revision": {"type": "integer", "minimum": 0},
    "valid_until": {"type": "string", "format": "date-time"},
    "values": {
      "type": "object",
      "additionalProperties": {"type": ["boolean", "integer", "number", "string"]}
    },
    "conflicts": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["key", "reason"],
        "properties": {
          "key": {"type": "string"},
          "reason": {
            "enum": ["unknown_key", "invalid_value", "type_changed", "secret_ref_missing"]
          }
        }
      }
    }
  }
}
```

`values` holds only the Agent settings set in Cloud that fit the Release's
schema; a key that isn't there takes the code default. Platform settings are
never in it. `revision` increases with every change to the Agent's settings, and
`valid_until` is about five minutes out.

### Applied report: `cayu.managed-settings-report/v1`

`POST /v1/applications/{id}/settings/reports`, with the same credential. Per
process, the highest `sequence` wins; Cloud answers 202 `{"sequence": 42}`,
ignores a lower sequence than the one it has, and treats a process silent for 10
minutes as gone.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "urn:cayu:managed-settings-report/v1",
  "title": "What one process applied",
  "type": "object",
  "required": [
    "contract",
    "release_id",
    "process",
    "sequence",
    "revision",
    "state",
    "settings",
    "reported_at"
  ],
  "properties": {
    "contract": {"const": "cayu.managed-settings-report/v1"},
    "release_id": {"type": "string"},
    "process": {
      "type": "object",
      "required": ["id", "role"],
      "properties": {
        "id": {"type": "string"},
        "role": {"enum": ["web", "worker"]}
      }
    },
    "sequence": {"type": "integer", "minimum": 0},
    "revision": {"type": ["integer", "null"], "minimum": 0},
    "state": {"enum": ["applied", "stale", "unreported"]},
    "settings": {
      "type": "array",
      "maxItems": 500,
      "items": {
        "type": "object",
        "required": ["key", "outcome"],
        "properties": {
          "key": {"type": "string"},
          "outcome": {"enum": ["adopted", "refused", "default"]},
          "reason": {"type": "string", "maxLength": 200}
        },
        "if": {"properties": {"outcome": {"const": "refused"}}},
        "else": {"not": {"required": ["reason"]}}
      }
    },
    "reported_at": {"type": "string", "format": "date-time"}
  },
  "if": {"properties": {"state": {"const": "unreported"}}},
  "then": {"properties": {"revision": {"type": "null"}}}
}
```

A report is at most 64 KiB. `process.id` is stable for the life of the process.
