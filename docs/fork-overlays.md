# Session fork overlays

A fork overlay lets an application outside the host, such as a supervisor,
fork a host session with its own instructions, its own tools, and its own
memory context. The host app ships no controller code. It enrolls the
controller once, and the controller sends overlays through an authenticated
entrance.

Every part of an overlay is optional, and the parts are independent:

| Part | What it does | Where it lives |
| --- | --- | --- |
| `instructions` | Text the model sees after the copied source history. | Child metadata, rendered per request. |
| `memory` | `ForkOverlayMemoryItem`s visible to this fork only. | Child metadata, rendered per request. |
| `tools` | `ForkOverlayToolGrant`s naming tools the controller serves. | Child ceiling and fork-controller body. |

Budget, stop conditions and the expected result shape are not new overlay
fields. Use the fork's `initial_invocation` or a later `ResumeRequest`:
`budget_limits`, `max_steps`, `limits` and `structured_output`. They are part
of the fork request identity when sent as `initial_invocation`. These are the
controller's own limits; the host's per-fork cap (see
[Running forks](#running-forks)) applies on top of them and the controller
cannot change it.

A fork starts with the loop settings its source was admitted with. When the
source was run with its own `max_steps`, `limits`, `retry_policy` or
`structured_output`, and the fork keeps the source's profile, as an
instructions-and-memory overlay does, the fork records those settings as its own
when it is created. A resume that omits them takes them, exactly as the source's
own resume would, and a fork of that fork carries them on. A resume that sets
one of them to another value is refused unless the host's `ExecutionProfilePolicy`
adopts it, as it would be for the source. A fork
with a new profile, such as one with served tools or another model, starts from
the host's defaults instead. An ordinary resume of any session never inherits
request `budget_limits`, `thinking` or `tool_completion` (the fork's record
holds `tool_completion`, but only a pending continuation reuses it): send them
again on every resume, as the source's caller does. A controller that doesn't
know those settings has no way of its own to resume the fork. A new fork whose
`initial_invocation` carries the turn may set its own `budget_limits`,
`structured_output`, `max_steps`, `limits`, `retry_policy` and `tool_completion`,
but that turn runs only when the host dispatches it (`app.dispatch` with the
fork's `initial_dispatch_id`); the controller's routes include no dispatch, and
its resume of such a fork is refused.

A fork created by a Cayu release that did not record these settings has none of
its own. Until it first runs, its resume takes them from the nearest session in
its fork lineage that has them, while that session still exists and its
settings still produce the fork's profile. The runtime reads that lineage, as
recorded by the store when each fork was created, from the same store with its
own reads, and only uses a record to fill the omitted settings; nothing from it
is returned. A caller learns only whether the resume was admitted, which for a
controller says nothing new, since it can read the source of its own fork. When
no session has usable settings, the resume is refused with
`run_settings_mismatch`. The controller can then only resume with settings it
sends itself, or ask the host to dispatch the turn as a new fork's
`initial_invocation`.

## Enrolling a controller

```python
from cayu.budgets import BudgetLimit, BudgetReservation
from cayu.fork_controllers import ForkController
from cayu.mcp import connect_mcp_toolset

compass_tools = await connect_mcp_toolset(
    McpServerSpec(
        name="compass",
        connection_id="compass",
        url="https://compass.example/mcp",
    )
)
app.enroll_fork_controller(
    ForkController(
        name="compass",
        subjects=("svc:compass",),
        agents=("finance-monthend",),
        host_tools=("lookup_ledger",),
        mcp_toolsets=(compass_tools,),
        allow_model_runs=True,
        fork_budget_limit=BudgetLimit.usd(
            2, reservation=BudgetReservation(max_input_tokens=200_000, max_output_tokens=16_000)
        ),
    )
)
```

Everything after `agents` is keyword-only.

- `subjects` are identities the host has authenticated. One subject acts for
  at most one controller.
- `agents` are the host agents the controller may fork. They must already be
  registered.
- `host_tools` are the only host tools any of the controller's forks may hold.
  The default is none. Each name must be a tool that at least one enrolled
  agent registers, so a misspelled name fails at enrollment. See
  [Host tool allowance](#host-tool-allowance).
- `host_tool_rule` is optional: with
  `ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL` a fork may also hold the
  tools its agent declares effect-free and lets run without approval, read
  from the agent's registration each time. `excluded_host_tools` keeps named
  tools out of the rule. See [Allowing tools by a rule](#allowing-tools-by-a-rule).
- `mode` is the controller's declared operating mode. Only
  `ForkControllerMode.OBSERVE` (`"observe"`, the default) exists; any other
  value is rejected. See [Operating mode](#operating-mode).
- `mcp_toolsets` is optional. A controller toolset must use a URL transport,
  so its tools run on the controller's side, and may not use `secret_env` or
  `secret_headers`, so no host secret is resolved for it.
- `allow_model_runs` is False by default: the controller can create forks,
  but not run them. Turning it on sets no cap of its own; `fork_budget_limit`,
  the host's spend cap for each fork, and `total_budget_limit` are options.
  See [Running forks](#running-forks).

When a controller serves tools, enrollment registers one extra body per agent,
named `<agent>@fork-controller:<controller>`. It is the host agent's exact
registration (prompt, policies, hooks, context policy) plus the controller's
tools. The body runs only as an overlay fork from that controller: ordinary
runs, ordinary forks that name it, and host forks of its sessions are refused.

### Enrolling from the environment

A host can enroll one controller without code. When `CAYU_FORK_CONTROLLER_NAME`
is set, `create_server` and `mount_cayu` (and so `cayu serve`) enroll that
controller on the app after its agents are registered, and serve the
fork-controller routes at `<api path>/fork-controller`: `/api/fork-controller`
for `create_server` and `cayu serve`, `/cayu/api/fork-controller` for
`mount_cayu` at its default path. The routes authenticate with the
controller's own bearer token, never the Developer dashboard login.

| Variable | Value |
| --- | --- |
| `CAYU_FORK_CONTROLLER_NAME` | The controller name. Unset means no controller is enrolled from the environment. |
| `CAYU_FORK_CONTROLLER_AGENTS` | Required. Comma-separated host agents it may fork. |
| `CAYU_FORK_CONTROLLER_TOKEN_SHA256` | Required. Comma-separated lowercase hex SHA-256 digests of its bearer tokens. Give two during rotation. |
| `CAYU_FORK_CONTROLLER_MODE` | Optional. Only `observe`. |
| `CAYU_FORK_CONTROLLER_HOST_TOOLS` | Optional. Comma-separated host-tool allowance; the default is none. |
| `CAYU_FORK_CONTROLLER_HOST_TOOL_RULE` | Optional. `effect_free_without_approval` to [allow tools by a rule](#allowing-tools-by-a-rule). Unset or empty means no rule. |
| `CAYU_FORK_CONTROLLER_EXCLUDED_HOST_TOOLS` | Optional. Comma-separated tools the rule never admits. Needs `HOST_TOOL_RULE`. A name no agent registers is ignored. |
| `CAYU_FORK_CONTROLLER_SIMULATE_HOST_TOOLS` | Optional. `true` or `false`; the default is `false`. `true` lets forks hold the agent's other tools as [simulated tools](#simulated-tools). |
| `CAYU_FORK_CONTROLLER_STAND_IN_TOOLS` | Optional. Comma-separated simulated tools whose [stand-in](#stand-ins) the host trusts to answer. Needs `SIMULATE_HOST_TOOLS=true`. |
| `CAYU_FORK_CONTROLLER_MAX_TOOL_CALLS_PER_FORK` | Optional. A whole number of at least 1: the [limit on each fork's tool calls](#a-limit-on-each-forks-tool-calls). Unset or empty means no limit. |
| `CAYU_FORK_CONTROLLER_MAX_FORKS` | Optional. A whole number of at least 1: [how many forks may exist](#a-limit-on-how-many-forks-exist). Unset or empty means no limit. |
| `CAYU_FORK_CONTROLLER_ALLOW_MODEL_RUNS` | Optional. `true` or `false`; the default is `false`. |
| `CAYU_FORK_CONTROLLER_FORK_BUDGET_USD` | Optional. The per-fork cap in US dollars, priced with Cayu's bundled price book plus the live prices of any Cayu Gateway the controller's agents run on, unless `CAYU_FORK_CONTROLLER_PRICE_BOOK` names a book. See [Running forks](#running-forks). |
| `CAYU_FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS` | The caps' reservation: the most input tokens one model step may use. Needs `FORK_BUDGET_USD` or `TOTAL_BUDGET_USD`, and each of them needs it. |
| `CAYU_FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS` | The caps' reservation: the most output tokens one model step may use. Needs `FORK_BUDGET_USD` or `TOTAL_BUDGET_USD`, and each of them needs it. |
| `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_USD` | Optional. The [controller total](#a-total-across-the-controllers-forks) in US dollars. It needs the two reservation variables and shares them and the price book with the per-fork cap when that is set too. |
| `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_PERIOD` | Optional. Set to `month` for a [monthly total](#a-new-total-for-each-period). Requires `TOTAL_BUDGET_USD` and excludes `TOTAL_BUDGET_EPOCH`. |
| `CAYU_FORK_CONTROLLER_TOTAL_BUDGET_EPOCH` | Optional. The total's [epoch](#a-new-total-for-each-period): a name for the period the total is for. Each epoch charges its own ledger, so changing it starts the total from nothing. Needs `TOTAL_BUDGET_USD`. |
| `CAYU_FORK_CONTROLLER_PRICE_BOOK` | Optional. The path to a price-book JSON file (as `dump_price_book` writes and `load_price_book` reads) that prices both the per-fork cap and the total instead of the bundled book and any Gateway prices. It is read once at startup. Needs `FORK_BUDGET_USD` or `TOTAL_BUDGET_USD`. |

```bash
token=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
export CAYU_FORK_CONTROLLER_NAME=compass
export CAYU_FORK_CONTROLLER_AGENTS=finance-monthend
export CAYU_FORK_CONTROLLER_TOKEN_SHA256=$(printf %s "$token" | shasum -a 256 | cut -d' ' -f1)
cayu serve
curl -H "Authorization: Bearer $token" http://127.0.0.1:8000/api/fork-controller/enrollment
```

- The controller acts as subject `fork-controller:<name>`, which
  `GET .../enrollment` reports. A fork's `profile_adoption.requested_by` names
  that subject.
- The host holds only digests, so the token never reaches its process. Cayu
  can't check a token's length from its digest; use at least 32 random
  characters.
- Malformed configuration stops the server from starting: a missing required
  variable, any of these variables set without a name, an empty list entry, a
  repeated or malformed digest, an unknown mode, `ALLOW_MODEL_RUNS` or
  `SIMULATE_HOST_TOOLS` value,
  a `MAX_TOOL_CALLS_PER_FORK` that isn't a whole number of at least 1,
  a `MAX_FORKS` that isn't one either,
  `FORK_BUDGET_USD` without both reservation variables, `TOTAL_BUDGET_USD`
  without them, a malformed cap or total, a reservation variable or
  `PRICE_BOOK` without `FORK_BUDGET_USD` or `TOTAL_BUDGET_USD`,
  `TOTAL_BUDGET_EPOCH` without `TOTAL_BUDGET_USD` or blank, a price
  book that can't be read or isn't valid, a
  durable session store without a durable budget ledger when model runs are on
  under a cap, an
  unregistered specialist, an unknown host tool, an unknown `HOST_TOOL_RULE`,
  `EXCLUDED_HOST_TOOLS` without the rule or naming a tool `HOST_TOOLS` also
  names, or a name or subject already
  enrolled differently in code. A rule that admits no tool is not an error.
  Errors never include digests.
- Mounting the same app twice reuses the one enrollment.
- Budget reservations, such as each fork's spend, go through the app's budget
  ledger. An app whose session store comes from `open_application_stores`
  already uses the durable ledger built beside it (`SQLiteBudgetLedger` locally,
  `PostgresBudgetLedger` with a PostgreSQL `CAYU_DATABASE_URL`), so enrolling
  from the environment needs no ledger code. A `budget_ledger` the app passes to
  `CayuApp` still wins.
- A `create_server` configuration with the API disabled serves no fork-controller
  routes and enrolls nothing.
- The parts are usable on their own:
  `cayu.server.fork_controller.fork_controller_from_environment()` returns the
  `ForkController` and its `ForkControllerBearerAuth`;
  `ForkControllerBearerAuth.from_token_digests({...})` authenticates from
  digests; and `environment_fork_controller_router(app)` enrolls and returns
  the router for a host that mounts it itself, with live Gateway pricing for
  its caps when its agents run on a Cayu Gateway and no price book is named.
- A controller enrolled this way serves no tools; enroll in code to attach
  `mcp_toolsets`.

## Forking with an overlay

```python
controller = app.fork_controller_access("svc:compass")  # after host authentication
events = controller.fork(
    ForkSessionRequest(
        source_session_id=trunk_id,
        session_id="compass-accruals",
        tool_capability_ceiling=ToolCapabilityCeiling(tool_names=()),
        execution_profile_selection="current_child",
        profile_adoption=ExecutionProfileAdoptionIntent(
            idempotency_key="compass-accruals",
            reason="Investigate the accrual variance.",
            requested_by=ResolutionActor(subject="svc:compass", source="request"),
        ),
        overlay=ForkOverlay(
            controller="compass",
            instructions="Investigate the September accrual variance only.",
            tools=(ForkOverlayToolGrant(tool_name="mcp__compass__lookup"),),
            memory=(ForkOverlayMemoryItem(id="aug", content="August closed at 2%."),),
        ),
    )
)
```

`controller.resume(ResumeRequest(...))` continues a fork this controller
created, while the host still enrolls the controller for that session's agent
and allows it to run forks (see [Running forks](#running-forks)). `controller.snapshot_source(session_id)` returns the exact
`ForkSourceSnapshot` an `initial_invocation` fork needs; the child's first
invocation then runs through the host's ordinary durable dispatch.

`controller.enrollment()` returns a frozen `ForkControllerEnrollment`: the
controller name, the authenticated subject, `mode`, the enrolled `agents`,
`host_tools`, `served_tools` (the names of the tools the controller
serves), `allow_model_runs`, `fork_budget_limit` (the cap's
`max_estimated_cost` and `currency`, without the price book, or `None`) and
`total_budget_limit` (the controller total in the same form plus its `epoch`,
which is `None` without one, or `None` without a total), `host_tool_rule`
(`None` without a rule), `excluded_host_tools` and `agent_host_tools` (see
[Allowing tools by a rule](#allowing-tools-by-a-rule)). It
describes only the caller's own enrollment. Other controllers,
other subjects of the same controller and agents outside the enrollment never
appear.

The enrollment also says what this process can fork before any fork is tried.
`agent_availability` has one entry per enrolled agent, in enrollment order,
with `forkable` and, when it is False, a `reason`: `hosted_tools_not_allowed`
when the agent carries a provider-hosted tool the `host_tools` allowance
doesn't name, `environment_not_registered` when the agent's default
environment is not registered in this process and the process registers no
environment rebuilders, or `model_unpriced` when model runs are allowed but the
per-fork cap or the total can't price the agent's model, so every fork model
step would stop at its first budget check. `rebuildable_environment_kinds` lists the rebuild kinds
this process can recreate. A session that ran in an environment this process
doesn't register, such as one a worker registered for a single job, is
forkable only when its rebuild record names one of those kinds; see
[Per-job environments](environment-factories.md#per-job-environments).

Hosts that expose the entrance over HTTP mount
`cayu.server.fork_controller.create_fork_controller_router(app,
authenticate=...)`, which serves `GET /fork-controller/enrollment`,
`GET /fork-controller/sources/{id}/snapshot`, `POST /fork-controller/fork`,
`POST /fork-controller/resume` and the read routes in
[Reading sessions and events](#reading-sessions-and-events). The host's
`authenticate` callback names the subject; request bodies never do. A body's
`profile_adoption.requested_by` must name that same subject, and the recorded
actor is rebuilt from it with `source="http_auth"`; body `tenant` and `claims`
are dropped. A missing or empty subject returns 401. Denials, unknown sessions
and foreign sessions all return the same 403; a conflicting fork, a rejected
profile, or a source that changed after its exact snapshot returns 409.

The snapshot, fork and resume routes answer an expected refusal of a session the
controller may fork with a reason it can act on: `{"detail": {"code": ...,
"message": ...}}`. The message is fixed per code and never echoes the
session, its tools or the host's code. A source outside the controller's scope
is checked first and still answers the bare 403, so a code never describes a
session the controller may not read. Anything else unexpected stays a 500.

| Code | Status | Meaning |
| --- | --- | --- |
| `source_not_settled` | 409 | The source is still running; fork it once it is completed, failed or interrupted. |
| `source_awaiting_approval` | 409 | The source waits on a tool approval. |
| `source_awaiting_user_input` | 409 | The source waits on a person's answer. |
| `source_pending_tool_round` | 409 | The source has an unsettled tool round; resume or recover it. |
| `source_operation_in_progress` | 409 | An operation, recovery or model step is still running on the source; retry later. |
| `source_needs_recovery` | 409 | The source has an incomplete interruption; recover it first. |
| `source_checkpoint_missing` | 409 | The interrupted source has no checkpoint to fork from. |
| `source_interrupted_needs_checkpoint` | 422 | An interrupted source keeps its checkpoint unless the fork starts at a `transcript_cursor`. |
| `cursor_requires_no_checkpoint` | 422 | A `transcript_cursor` fork needs `copy_checkpoint=false`. |
| `cursor_out_of_range` | 422 | `transcript_cursor` is past the end of the source transcript. |
| `max_forks_reached` | 409 | The controller already has as many forks as its host's `max_forks` allows. |
| `resume_already_admitted` | 409 | A resume with this `Idempotency-Key` was admitted before; read the fork for its outcome. |
| `resume_continues_pending_work` | 409 | The fork has an unfinished model or tool step, which a resume with an `Idempotency-Key` can't continue. Nothing was admitted. |
| `session_run_fenced` | 409 | The session's `run_epoch` is no longer the one sent, or another run took the session first. See [When an answer is lost](#when-an-answer-is-lost). |
| `fork_request_conflict` | 409 | The fork's `session_id` exists already, made by a different request. |
| `execution_profile_adoption_rejected` | 409 | The host's policy rejected the request's `profile_adoption`. |
| `session_status_conflict` | 422 | The session's status doesn't allow the request, such as a resume of a fork that is still running. |
| `session_awaiting_settlement` | 409 | The fork waits on an approval, an answer, a wake or a tool call of unknown outcome; resume it once that is settled. |
| `interruption_cascade_pending` | 409 | The fork has an incomplete background interruption cascade; retry the interruption before resuming. |
| `fork_workspace_unavailable` | 409 | The fork's isolated workspace is gone, so it can't run again; make a new fork. |
| `execution_deadline_expired` | 422 | The session's execution deadline has passed. A fork takes its source's deadline, except a controller's fork of a completed or failed source, which is bounded as a new run and by the controller's caps. |
| `shutting_down` | 503 | The host is shutting down. |
| `execution_profile_mismatch` | 409 | The session's execution profile differs from this resume's: the host changed since the session last ran or, for `provider_request_policy`, the resume leaves out the `thinking` or `failover` the session ran with; `changed_component_classes` lists where. |
| `execution_profile_migration_required` | 409 | The host's policy requires a migration first; `changed_component_classes` lists where. |
| `run_settings_mismatch` | 409 | The resume's run settings (`max_steps`, `limits`, `retry_policy`, `tool_completion`, `structured_output` or `budget_limits`) differ from those the session was admitted with; `changed_component_classes` lists where. Resume with the settings it last ran with; a controller has no other way. A new fork whose `initial_invocation` carries the turn runs only once the host dispatches it. |

Other malformed fork and resume requests still answer 422 with
`Invalid fork-controller request.`. In Python the codes up to
`resume_continues_pending_work` are
`ForkRefusalReason` values on a `ForkRefused` error, the next four are
`SessionRunFenced`, `ForkRequestConflict`, `ExecutionProfileAdoptionRejected` and
`SessionStatusConflict`, `session_awaiting_settlement` is the four
`Session...Pending` errors a resume raises, then come `ForkWorkspaceUnavailable`,
`ExecutionDeadlineExceeded` and `ApplicationAdmissionsSealed`, and the last three are
`ExecutionProfileMismatchError`, `ExecutionProfileMigrationRequired` and
`ExecutionProfileRunSettingsMismatch`, whose base is `ExecutionProfileMismatchError`.
A controller resume body that carries every field, defaults included, sets each
of them: serialize it with `exclude_unset=True` so omitted settings stay omitted.

### When an answer is lost

A timeout or a dropped connection doesn't say whether the request arrived. Each
request can be sent again unchanged:

- **Fork.** The same request returns the same child's `session.forked` event, and
  makes the child only if it doesn't exist. This holds without a `session_id` too.
- **Resume.** Send an `Idempotency-Key` header, a new one for each turn
  (`controller.resume(request, idempotency_key=...)` in Python), and send the same
  request with the same key again. A fork admits at most one resume under a key:

| The first request | The second answers |
| --- | --- |
| never arrived | runs now |
| was admitted: it runs, has ended, or others resumed the fork since | `resume_already_admitted` |
| was not admitted, and the fork's `run_epoch` moved | `session_run_fenced` when the request carries `expected_run_epoch`; otherwise runs now |

So `resume_already_admitted` proves that the turn ran, or is running, and the
fork's events show how it went. The key is recorded in the transaction that admits the resume, so
a crash can't separate the two. A key belongs to one turn: a different request
under a used key is refused the same way. A 403 or a 5xx says nothing about the
earlier request.
A resume refused for another reason, such as a fork that now waits for a person, is
answered only after its key was looked up again, so with a key any other 409 means that
no earlier send of it was admitted before the refusal.

The record lasts as long as the fork: pruning old events keeps it, and deleting the
fork deletes it. A fork made again under the same name is another session, where
the same key runs once more. A resume that finds its fork replaced on the way is
refused with `session_status_conflict` and runs on neither.

`expected_run_epoch` guards something else: that nothing ran on the fork since the
controller last read it. Take it from the `run_epoch` of
`GET /fork-controller/sources/{id}/snapshot`, with the fork's own id, and send it
back in the resume. The epoch moves when a run is admitted, when it ends and when the
host recovers the session. `session_run_fenced` alone therefore doesn't say
whose run moved it; the key does. After `session_run_fenced`, read the snapshot
again and decide whether the turn still makes sense. Sending it with the new
epoch and the same key can't run it twice.
Send both when the host may run a Cayu that doesn't know the key: it ignores the
header, and the epoch still stops a second run, with an answer that has no code.

A fork whose last run stopped inside a model or tool step is the exception: its
next resume continues that step instead of starting a turn, and nothing records
a key for it. With a key it answers `resume_continues_pending_work` and admits
nothing; without one it continues, and a lost answer stays unknown.

### A limit on how many forks exist

`ForkController(max_forks=50)` refuses a new fork with `max_forks_reached` while
50 of the controller's forks exist. It is unset by default, which is no limit.

- What counts is each fork session the controller made that is still in the
  session store, whatever its status: a fork that failed counts once. A request
  that was refused made no fork, and the same request sent again is
  the same fork, answered at the limit too. Deleting a fork, by hand or by
  retention, gives its place back.
- The count is read in the transaction that creates the fork, so two forks at
  once can't both take the last place. It reads the store's fork events, not its
  sessions, and only for a new fork of a controller with a limit.
- The limit comes from the current enrollment. A controller that already has
  more forks than a newly set limit keeps them all, and can still resume and read
  them; it gets no new fork until fewer than the limit exist.
- The enrollment answer reports `"max_forks"` when one is set and leaves it out
  otherwise.
- A custom session store declares `supports_controller_fork_limit = True` and
  applies `max_controller_forks` in `create_profiled_fork`; enrolling a limit on
  a store that doesn't is refused.

### Running forks

A fork runs the host's model, and possibly the controller's tools, at the
host's expense. Running a controller's forks is the host's explicit choice.
A spend cap is the host's option, never a requirement; a host that sets one
gets a hard cap:

```python
ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    allow_model_runs=True,
    # At most 2 USD per fork; each model step holds up to this many tokens'
    # cost until its real usage is known.
    fork_budget_limit=BudgetLimit.usd(
        2, reservation=BudgetReservation(max_input_tokens=200_000, max_output_tokens=16_000)
    ),
)
```

`allow_model_runs=True` without `fork_budget_limit` or `total_budget_limit`
runs the forks' model steps uncapped by the controller: nothing is reserved,
no request is held to a reservation, and the enrollment reports both as `None`.
The host's own budget limits and the controller's own `budget_limits` still
apply as they do to any run. The cap is an ordinary session-scoped
`BudgetLimit`, so it can use the bundled price book or the host's own
(`pricing=my_prices`). It must keep the defaults that make it a hard cap:
`scope="session"`, `action="interrupt"`, an all-time window and
`allow_unpriced=False`. A model the price book does not price, or a completion
without usage, stops the fork instead of running uncounted.

A model is priced under its provider's `billing_provider_name`, or the name the
provider was registered under when it has none. The bundled book prices only
the bundled providers' names, so an OpenAI-compatible endpoint registered under
its own name, or a Cayu Gateway provider (`cayu_gateway`), needs a book that
prices it. In code, pass that book as `pricing=`. A controller enrolled from
the environment takes its book from `CAYU_FORK_CONTROLLER_PRICE_BOOK`, read once
at startup. Its enrollment reports an agent `model_unpriced` while the caps
don't price its model. To follow the Gateway's prices as they change, see
[Live prices](#live-prices).

It also needs a `reservation`: the most tokens one model step may use. Before
each model step, compaction or auxiliary call, the budget ledger reserves that
step's worst-case cost against the fork's cap and refuses the step when the
reservation would not fit. The reservation is settled to the real cost when
usage arrives. A step that ends without usage, such as a stream the controller
abandons, stays charged at its reservation, so dropping requests cannot spend
past the cap. Choose a reservation the cap holds a few times over: one larger
than the cap stops every fork before its first step.

The runtime also holds every request of a capped fork inside the reservation,
so no single step can cost more than it reserved:

- Output is capped at the reservation's `max_output_tokens` through the
  provider adapter's own output-token option
  (`ModelProvider.output_token_option_path()`); a lower cap the request already
  sets is kept. The bundled adapters declare it. A provider that declares none
  cannot run a capped fork: the step fails before any request.
- Input is bounded by the request's serialized size in bytes, which is at least
  its token count for text. A request larger than the reservation's
  `max_input_tokens` fails before dispatch. Files, a conversation the provider
  keeps and provider options that only name input (`conversation`, `prompt`,
  `data_sources`, `cached_content`) count as the model's whole context window,
  so the reservation has to hold that much; without a known window the request
  fails. Options that let a service run its own tools (`mcp_servers`,
  `container`, `web_search_options`, `plugins`) have no bound and fail, as
  hosted tools do. Otherwise reserve input for the fork's whole context,
  measured in bytes.
- A provider-backed compactor's requests are checked the same way but are not
  rewritten, so a capped fork's compactor must set its own output cap within
  the reservation, for example `ModelCompactor(options={"anthropic":
  {"max_tokens": 4000}})`. An auxiliary call must
also fit in it (`InferenceLimits.max_input_tokens` and `max_output_tokens` at
most the reservation's). Reservations must outlive a restart as long as the
sessions do, so with a durable session store, enrolling a controller with
`allow_model_runs=True` fails unless the app has a durable `budget_ledger`
(`SQLiteBudgetLedger` or `PostgresBudgetLedger`). An in-memory session store
can keep the default in-memory ledger.
This applies only to a controller with a cap: an uncapped controller reserves
nothing, so it keeps the default ledger with any store.

A cap set after a fork has already spent without it, such as a per-fork cap
added to a fork that ran uncapped or under a total alone, cannot hold that
earlier spend, so the fork fails closed with `ForkControllerDenied` before its
next step. Fork again from the source to run under the cap.

With the default, `allow_model_runs=False`:

- `controller.fork(...)` with an `initial_invocation` is refused with
  `ForkControllerDenied` (403 over HTTP);
- `controller.resume(...)` is always refused the same way.

The refusal comes before any child is created or dispatched, so no model,
hosted tool or controller-served MCP tool is called. A fork without an
`initial_invocation` is still created.

#### Live prices

Gateway prices change, so a fixed book goes stale. A controller can instead have
its caps priced before each model step by a hook, an async callable that returns
the price book for both caps:

```python
from cayu.fork_controllers import gateway_fork_cap_pricing
from cayu.providers import GatewayPrices

app.enroll_fork_controller(
    controller,
    cap_pricing=gateway_fork_cap_pricing([GatewayPrices(gateway_provider)]),
)
```

`gateway_fork_cap_pricing` adds the Gateway catalog's prices to the bundled
book (or the `base=` book, whose entries win), and `GatewayPrices` reads the
catalog at most once per `refresh_after_s`, as it does for an agent's own run
caps. Any other async callable returning a `PriceBook` works too; return the
same book object until prices change, since a new object reprices the caps.
The hook is optional: without it the caps keep their own `pricing`, and a
`ForkController` is unchanged either way. The caps' amounts, reservation and
ledger identity stay as enrolled, so reservations already charged keep counting.

A controller enrolled from the environment gets this hook when
`CAYU_FORK_CONTROLLER_PRICE_BOOK` is unset; a named book overrides it. The hook
prices the caps from every Cayu Gateway provider the app registers, listed each
time it prices them, not only the ones the agents' models resolve to now: a fork
keeps the provider and model it started with, so forks already on the Gateway
keep its prices after a [model slot](cayu-cloud.md#model-slots) binding moves the
agent elsewhere, or after a restart under a new binding. A Gateway it has seen
is never dropped. Without any Gateway the caps keep the bundled book. While a
registered Gateway's catalog can't be read, the controller's forks are refused,
including forks on other providers.

What each path sees:

- Before each model step, compaction or auxiliary call of a fork, the runtime
  awaits the hook, then checks the total's unreserved spend and reserves
  against both caps with the book it returned. A step therefore reserves and
  settles at the prices the hook returns when it runs. Settled steps keep the
  cost they settled at in the budget ledger, while the budget check before a
  step estimates the session's past usage at the current prices, as it does
  whenever a host changes a cap's book.
- When the hook fails, as `GatewayPrices` does when the catalog can't be read,
  the step is refused with `ForkControllerDenied` before any request; it never
  runs on prices older than the hook allows.
- Synchronous readers inside a step, and `GET .../enrollment` when the hook
  fails, see the caps as last priced (as enrolled before the first pricing).
  They never refuse; the check before the step does.

#### How the cap and the gate are enforced

The host enforces both through Cayu's budget machinery, for every session in
the controller's [fork lineage](#fork-lineage): the controller's forks and
every session created under them, such as a subagent. It does not matter what
starts the run:

- the controller's own `fork(initial_invocation=...)` and `resume(...)`;
- the host's `app.resume(...)`, `app.dispatch(...)` and `app.dispatch_inline(...)`;
- a new run the host starts under a fork, a subagent, or a recovery.

Before each model step, compaction or auxiliary model call, the runtime looks
up the controller the session's lineage names in the current enrollment. If
that controller is not enrolled, or does not allow model runs, the step is
refused with `ForkControllerDenied`: resumes and dispatches are refused before
any work, and a new run under the fork fails before its first model request.
Otherwise the cap is evaluated with the app's other budget limits, against
the session's durable cost events and its ledger reservations. A fork that
reaches its cap stops with `budget.limit_reached` before the next model step;
the step that crosses the cap finishes. Every later resume stops at once.

- The cap counts each session in the lineage on its own: a subagent under a
  fork has its own cap, with its own ledger entry. That entry's identity
  names the controller, the currency and the session's id and instance id, so
  a new fork that reuses a deleted fork's id starts fresh, but not the amount, price
  book or reservation, so a host that changes the cap keeps charging the
  fork's earlier reservations against the new one. Budget inspection reports
  such a session's cost as `partial`, since its checks name two different caps. A
  host that also wants a bound on what all the forks spend together sets a
  [controller total](#a-total-across-the-controllers-forks). App and causal
  budgets still apply to forks as usual.
- The controller's own `budget_limits` can only tighten what a fork may spend.
- Spend is read from durable events, and the cap and the gate from the current
  enrollment. A host that restarts with a lower cap, or with
  `allow_model_runs=False`, stops forks created earlier.
- The cap is not part of a fork's execution profile, so changing it never makes
  an existing fork fail profile checks.
- Provider-hosted tools such as OpenAI web search have no hard per-response
  ceiling, so a cap cannot bound them. A controller allowed to run models
  cannot name a hosted tool type in `host_tools`; enrollment fails. A
  hosted-tool agent the host runs under a fork fails at its first model step.
  Both apply only to a controller with a cap; an uncapped controller may name
  hosted tool types, and its forks run them.
- A session without a lineage marker, such as one written before markers
  existed, settles its owner through its parents (see
  [Sessions without a marker](#sessions-without-a-marker)). One whose lineage
  does not settle cannot run.

#### A total across the controller's forks

The per-fork cap bounds each session, but a controller can open as many forks
as it likes. A host that wants to bound what the controller spends in all of
them sets `total_budget_limit`. It is optional, and nothing needs it unless the
host asks for a total:

```python
step = BudgetReservation(max_input_tokens=200_000, max_output_tokens=16_000)
ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    allow_model_runs=True,
    fork_budget_limit=BudgetLimit.usd(2, reservation=step),
    # At most 20 USD across every fork, resume and subagent of this controller.
    total_budget_limit=BudgetLimit.usd(20, reservation=step),
)
```

The total is a `BudgetLimit` with the same hard shape as the per-fork cap:
the default `scope="session"`, `action="interrupt"`, an all-time window, no
`allow_unpriced` and a `reservation`. Construction refuses anything looser.
It applies on top of the per-fork cap when that is set, and works the same
without one, through the same entrances and checks:

- Every session in the controller's lineage gets the same ledger identity for
  the total, keyed by the controller and currency. Each model step,
  compaction and auxiliary call in any of them reserves against that one entry,
  so concurrent forks cannot together spend past the total, and a request a
  fork abandons stays charged at its reservation. Like the per-fork cap, the
  identity does not depend on the amount, so changing the total keeps charging
  earlier reservations.
- The check before each step counts the spend of every session the
  controller's lineage owns, not only the session about to run. A session
  without a lineage marker counts through its parents. The host's own sessions
  and other controllers' lineages never count. A fork that brings the lineage
  to its total stops with `budget.limit_reached`, and every other fork of the
  controller then stops before its next model request.
- With a durable session store and durable budget ledger, spend before a
  restart keeps counting after it.
- The ledger entry can only hold spend that reserved against the total. Set
  the total before the controller's forks run models: if any session in the
  lineage has a model attempt that did not reserve against it, for example
  because the host added the total later, the controller's forks fail closed
  with `ForkControllerDenied` instead of running under a total they could
  jointly pass. To start a new total over such forks, give the total an
  epoch (below) or enroll the controller under a new name.
- Choose its reservation as for the per-fork cap. A total smaller than one
  reservation stops every fork before its first step. When the total's
  reservation is tighter than the per-fork cap's, each request is held to the
  tighter of the two.

#### A new total for each period

For automatic monthly renewal set `total_budget_period="month"` with a
`total_budget_limit`. All forks of the controller share one ledger for the
UTC calendar month. The host chooses the month when it admits a model step.
An outstanding reservation stays in that month even if its receipt arrives
later. The next month starts with the configured amount. Unused amounts
expire. Changing the amount or restarting the host keeps the same ledger,
and each fork's own lifetime cap still applies.

The enrollment reports the current month as its epoch in `YYYY-MM` form.
A monthly ledger is distinct from a manually named epoch, even one with that
name. Switching between the two starts separate accounting. Configure the
same policy and clock on all workers. Deploy a Runtime that understands the
period before setting it on a host. Omit the period for a lifetime total or
a manually named epoch.

Some hosts grant a total for a period and later grant a new one: the first
ends when it expires or is spent, and the next should start from nothing. The
ledger identity leaves out the amount on purpose, so raising the total alone
would keep counting the old period's spend. Set `total_budget_epoch` to a name
for the period instead, and change it when a new period starts:

```python
ForkController(
    name="evaluator",
    subjects=("svc:evaluator",),
    agents=("assistant",),
    allow_model_runs=True,
    fork_budget_limit=BudgetLimit.usd(2, reservation=step),
    total_budget_limit=BudgetLimit.usd(20, reservation=step),
    total_budget_epoch="period-2",
)
```

- Each epoch keys its own ledger entry by the controller, currency and epoch.
  The check before each step counts only the lineage's model attempts that
  reserved against that entry, so spend under an earlier epoch, or before the
  total had an epoch, never counts against the new one, and the
  `ForkControllerDenied` check for spend before the total was set does not
  apply.
- The controller stays the same: its forks, lineage, token, reach and per-fork
  caps don't change, and its forks keep running under the new total.
- A request that reserved under an earlier epoch settles against that epoch's
  ledger entry, even when it finishes after the epoch changed.
- The epoch is validated like the controller name and needs
  `total_budget_limit`. Repricing the caps, as `cap_pricing` does, keeps it.
- A total without an epoch keeps the identity it had before epochs existed,
  so adding this option changes no existing ledger. Setting an epoch on a
  total that had none starts a new ledger, just as changing the epoch does.
- `controller.enrollment().total_budget_limit.epoch` says which ledger the
  controller is charging.

`SessionStore.read_cost_accounting(..., fork_lineage_owner="compass")` gives
the same lineage-wide reading the check uses, on every built-in store,
`without_reservation_for=<budget_limit_id>` narrows a read to model attempts
that never reserved against that limit, and `reserved_for=<budget_limit_id>`
to those that did.

#### A limit on each fork's tool calls

The caps count model spend only. A tool a fork runs for real, such as a paid
or rate-limited read, costs whatever it costs outside them. A host can bound
those calls too:

```python
ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    host_tool_rule=ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL,
    allow_model_runs=True,
    fork_budget_limit=BudgetLimit.usd(2, reservation=step),
    # Each fork runs at most 20 tool calls for real, over its whole life.
    max_tool_calls_per_fork=20,
)
```

`max_tool_calls_per_fork` is unset by default, which is no limit, and no default
can be derived: a tool declares no price. The limit is per fork: it bounds one
probe, not what a controller's forks do together. Each fork, and each fork of a
fork, starts at zero, and a controller may make as many forks as its caps allow.
When it is set:

- What counts is each call's `tool.call.started` event: it is written before the
  tool runs, so a call that ran is always counted, once (a call recovery runs
  again after a crash writes no second start). A start is counted unless one of
  these holds:
  - the call is [simulated](#simulated-tools), names a tool the agent doesn't
    register, or is a dynamic tool search. A call a [stand-in](#stand-ins)
    answers is simulated: it is never counted and never refused at the limit,
    whatever the count;
  - the terminal under its key proves no dispatch happened: the
    `tool.call.blocked` the tool policy's denial writes beside the start
    (`denied_by` `tool_policy` and no `blocked_by`), other than one for invalid
    arguments. That covers a denial from before the fork had a limit, when every
    denial still started.

  Every other blocked terminal leaves the start counted, because a dispatch may
  have happened under it: a recovery retry blocked by a before-tool hook,
  refused when policy is asked again or by the fork's allowance; a refusal
  recovery publishes for a call that had started; a command a command tool
  refused after its dispatch. So does a call a before-tool hook blocked the first
  time it ran: the count can be high by a call that was blocked, never low by
  one that ran.
- In a fork with a limit, a call the plan refuses never starts, so it isn't
  counted, live or after a crash: a call refused at the limit, a call the
  agent's tool policy denies, a call with invalid arguments, and a call the
  controller's allowance refuses, including an orphaned call recovery closes as
  refused.
- The order is: the lineage, then the allowance, then the limit, live and when a
  paused round continues. A lineage that may run nothing now (its controller is
  gone or may no longer run models, or the fork's agent is no longer enrolled)
  refuses every call, the limit's refusals included. Planning checks the
  allowance before the limit, so a call the allowance refuses takes no room; a
  call the plan already refused at the limit keeps that refusal if only the
  allowance narrows before it is dispatched. Recovery after a crash dispatches
  no call that hadn't started and asks neither the lineage nor the allowance: it
  publishes the plan's refusals as planned.
- A round that pauses (a `sleep_until` wake, an approval) is checked again when it
  continues, once per continuation attempt and before its first call is
  dispatched, against the limit and the count as they are then. A refusal
  already published or staged is kept; one decided in memory and lost to a crash
  is decided again at the restart, against the limit then. On an approval every
  call the approval releases takes room in the model's order: each call the plan
  allowed, each other call its policy gated (one approval releases them all) and
  the approved call itself, which gets no approval event if it is past the room.
  A denied approval closes the round, so nothing in it runs or counts.

  | Call when the round continues | Limit unchanged | Lowered | Raised | Removed | Lineage may run nothing |
  | --- | --- | --- | --- | --- | --- |
  | Terminal published | Kept | Kept | Kept | Kept | Kept |
  | Started, no terminal | Kept, counted once; never refused at the limit | Same | Same | Same | Same |
  | A wake's paused `sleep_until` | Completes and counts | Same | Same | Same | Same |
  | The approved call, and its round's other gated calls | Run, count | Take room with the allowed calls in the model's order; past it, refused at the limit | Run, count | Run, count | Fork refusal, no hooks, doesn't count |
  | Planned to run, not started | Runs, counts | Runs while there is room, in the model's order; the rest are refused at the limit and don't count | Runs, counts | Runs, counts | Fork refusal, no hooks, doesn't count |
  | Refused at the limit when planned | Refusal at the limit, doesn't count | Same | Same, never reopened | Same | Fork refusal, no hooks, doesn't count |
  | Refused by the allowance, or denied by policy, when planned | Same refusal, doesn't count | Same | Same | Same | Fork refusal for an allowance refusal; a policy denial stays one |

  A refusal at the limit is published as when the round was planned
  (`denied_by` `fork_tool_call_limit`, after-tool hooks see it). Refusals in one
  round can quote different limits: one from the plan keeps the limit it was
  planned under.
- It counts each session in the controller's [fork lineage](#fork-lineage) on
  its own, like the per-fork cap, over its whole life: every resume, replay of
  the fork request and recovery keeps the count, which is read from the
  session's own events. A fork of a fork, or a subagent under one, starts its
  own count.
- It is applied when a round of calls is planned, before any of them starts.
  The calls the fork will run (valid arguments, allowed by policy) take what the
  limit leaves in the order the model made them; a round of parallel calls that
  crosses the limit runs its earliest calls and refuses the rest. A refused call
  never runs and its tool policy is not asked: it gets a `tool.call.blocked`
  terminal with `denied_by` `fork_tool_call_limit`, `decision` `deny` and
  `metadata` `{"fork_tool_call_limit": <the limit>}`, and its result tells the
  model that the fork's limit is used and to answer with what it has. The fork
  keeps running, so a probe still ends with an answer; the caps and `max_steps`
  bound any model steps spent after the limit.
- A call refused at the limit is a policy denial, not a call the fork had no
  authority to make: after-tool hooks see it, as they see any denial, and
  before-tool hooks don't run. Hooks are the host's own code and run in its
  process, so a hook that acts on a denial in a fork can act outside the fork,
  as it can for any other call there.
- A tool the agent must end its turn with (`RequireFinalTool`) is a real tool
  too: past the limit it is refused like any other, and `RequireFinalTool` then
  interrupts the fork after its reminders. Leave room for it.
- The refusal is written with the round's plan, and every path publishes the
  same terminal: a live round, a round continued after a pause (such as a
  `sleep_until` wake) and recovery after a crash, which marks it `recovered`,
  never replays it and never hands it to a person, whatever its tool's effect.
  A call that started before a crash stays counted whether or not it finished.
- The plan keeps the refusal in the call's policy metadata. The runtime removes
  the limit's two keys (`fork_tool_call_limit` and
  `fork_tool_call_limit_not_started`) from what a tool policy returns in every
  session of a fork lineage, a host's own fork without a controller included, so
  a policy's own metadata under those names is dropped there, and honours them
  only in such a session. A policy can't take this path, and a refusal planned
  at the limit stays one if the host later raises or removes the limit or
  unenrolls the controller. A plan written before the Runtime had this rule is
  read as it was stored.
- Like the caps, the limit is read from the current enrollment before each
  round and is not part of any execution profile, so a host can change it, and
  the agent's own sessions and every fork keep their profiles. A host that
  restarts with a lower limit holds existing forks to it.
- The enrollment answer reports `"max_tool_calls_per_fork"` when one is set and
  leaves it out otherwise; its absence means no limit.

## Reading sessions and events

A controller reads host sessions through the same entrance:

| SDK (`ForkControllerAccess`) | HTTP |
| --- | --- |
| `sessions(SessionQuery)` | `GET /fork-controller/sessions` |
| `session(id)` | `GET /fork-controller/sessions/{id}` |
| `events(id, after_sequence=, before_sequence=, order_by=, limit=, max_bytes=)` | `GET /fork-controller/sessions/{id}/events` |
| `query_events(EventQuery, exclude_forked_sessions=, max_bytes=)` | `POST /fork-controller/events/query` |
| `supervision_events(SupervisionEventQuery)` | `POST /fork-controller/supervision-events/query` |

The host enforces what a controller can read. A session is readable only when
all of these hold:

- its `agent_name` is one of the controller's enrolled `agents`, or the
  controller's own body for one (`<agent>@fork-controller:<controller>`);
- if it carries an overlay record, that record names this controller, so
  another controller's forks, including instructions-only forks, stay private
  to it;
- if it carries a fork-lineage marker, the marker names this controller or no
  controller, so everything created under another controller's fork stays
  private to that controller too;
- if it carries neither, its lineage settles through its parents (see
  [Sessions without a marker](#sessions-without-a-marker)).

A subagent child of an enrolled session is readable only when its own agent is
enrolled.

### Fork lineage

Every fork, and every session created under a fork or under any of its
descendants (a subagent, a delegated run, a grandchild), carries the
runtime-owned metadata entry `cayu:fork_lineage`:
`{"controller": <name or null>, "forked": true}`. A controller fork names its
controller; a host fork, and everything under it, names no controller. A child
copies the marker from its parent, or takes its controller from the parent's
overlay record, inside the same store write that creates it, so the marker is
durable on every store and survives restarts and the deletion of its parent.
Ordinary children whose parent row settles an unforked lineage carry
`{"controller": null, "forked": false}`. They inherit that marker through
further descendants, so deleting or detaching a parent keeps their controller
visibility and unforked supervision status unchanged.

- A session whose marker names another controller is unreadable, like that
  controller's fork itself. A marker that names no controller adds no limit.
- A marker that is present but malformed makes the session unreadable to every
  controller. The SQL clause and the memory predicate treat it the same way.
- Callers cannot set, replace or remove the marker. Run and fork requests that
  carry it are refused, metadata updates keep it, and subagent tool arguments
  drop it. The HTTP run body has no metadata field.

#### Sessions without a marker

Sessions written before markers existed have none: forks and descendants
already in a store when it is upgraded, and anything a writer from that
release still creates. No migration adds markers. Instead, a session that
carries neither an overlay record nor a marker settles its lineage through its
parents, using facts every release stored: the parent link, each overlay
record, and the `fork` invocation source every fork records. The walk climbs
parents until one carries an overlay record or a marker, which then decides as
above, or until it reaches a true root (no parent, and the root of its own
session tree), which is unforked unless the walk passed a fork. A host fork
passed on the way to a root puts the session in a host fork lineage.

- A session whose parents do not settle its lineage is unreadable to every
  controller and counts as forked. That covers a session whose parent was
  deleted, since only a marker would have kept its owner, and a chain longer
  than 256 parents.
- A child copies its parent's marker. An unmarked ordinary root also establishes
  an unforked marker for its children; other unmarked parents leave their children
  unmarked and settling through the same parent walk. A new fork resolves its source's
  lineage when it is created: a controller fork of a source that does not
  settle is refused, and a host fork of one gets no marker.
- SQLite and PostgreSQL walk the parents in the same SQL statement as the read,
  with a recursive query; the memory store walks them under its lock.

The session store evaluates this limit inside each read, in SQL on SQLite and
PostgreSQL and as a predicate in the memory store. Labels play no part, and no
read is filtered afterwards. Paging and counts are therefore exact. The limit
is rebuilt from the current enrollment on every read, so narrowing `agents` or
removing the controller when the host restarts cuts its reads at once. A store
that does not declare `supports_fork_controller_reads` refuses every
controller read with `NotImplementedError` (501 over HTTP).

- Absent sessions, sessions of other agents and other controllers' forks look
  identical: single-session reads raise `ForkControllerDenied` (403 over HTTP),
  and lists, event queries and supervision pages leave them out. A
  `session_ids` entry the controller cannot read matches nothing.
- `SessionQuery(created_after=...)` (`created_after` over HTTP, timezone-aware)
  lists only sessions created strictly after that instant, so a reader can
  poll for new sessions.
- Controller queries cannot set fields that carry host authority. Session and
  supervision queries refuse `causal_budget_id`. An event query accepts only
  `session_id`, `session_ids`, `event_type`, `event_types`,
  `exclude_event_types`, `agent_name`, `environment_name`, `tool_name`, `since`,
  `until`, `after_sequence`, `before_sequence`, `limit` and `order_by`; budget,
  workflow and private linkage fields are refused with `ValueError` (422 over
  HTTP).
- `since` may be omitted from an event query, so a ledger can read events
  older than its window, such as `session.execution_profile.decided`. Each page
  is bounded by `after_sequence`, `limit` (at most 1,000 over HTTP) and
  `max_bytes` (default 1 MiB, at most 4 MiB). A page over `max_bytes` raises
  `EventQueryResultTooLarge` (413 over HTTP). HTTP pages report
  `next_sequence` and `has_more`. `max_bytes` bounds only the records a page
  returns: `has_more` is a separate existence check past the last one, so a
  page whose records fit is returned even when the next record would not fit
  with them.
- An event query that is not for exactly one session reads in ascending
  sequence order only; a descending one is refused with `ValueError` (422 over
  HTTP). It starts after `after_sequence`, 0 when omitted, so on PostgreSQL
  every page, the first one included, stops below any event a still-open
  transaction holds, and continuing from the last returned sequence never
  skips an event that commits late with a lower sequence. Single-session reads
  keep both orders.
- `exclude_forked_sessions` on event and supervision queries drops every
  session in a forked lineage: a session with a `session.forked` event, an
  overlay record or a forked lineage marker, one whose parents lead to such a
  session or through a fork, and one whose lineage does not settle. That
  includes the controller's own forks
  and everything created under them, so a supervisor's investigations and
  their subagents are not counted as the supervised agent's work. A
  supervision record's `forked` is true for exactly those sessions.
- Supervision pages never include content, and controllers cannot ask for it.
  Every other filter the control plane accepts, `release_id` included, applies
  over HTTP exactly as through the SDK. Cursors are bound to the controller and
  to the query's filters: a cursor issued to another controller, by the control
  plane, or for a differently filtered query is rejected
  (`SupervisionEventCursorInvalid`, 422 over HTTP).
- HTTP responses use the control plane's serializers, so session ids and
  linkage are the same public values the control plane publishes. The routes
  do not mount the control plane.

### Correlation ids

Public linkage aliases such as `cayu_event_12:tool_call_id` name one record, so
they cannot pair a tool call's start with its terminal. Controller reads add
correlation ids that can:

| Event | Correlation fields in `payload` |
| --- | --- |
| `tool.call.started` | `tool_call_correlation_id`, `tool_round_correlation_id`, the proposing attempt's `model_step_correlation_id` and `model_attempt_correlation_id`, and `arguments_correlation_id` |
| `tool.call.completed`, `.failed`, `.blocked`, `.approval_denied`, `.approval_expired` | `tool_call_correlation_id`, `tool_round_correlation_id` |
| `model.started`, `model.completed`, `model.error` | `model_step_correlation_id`, `model_attempt_correlation_id`; a completion that proposed tools also has `tool_round_correlation_id` |
| `model.auxiliary.attempt_started`, `model.auxiliary.attempt_settled` | `auxiliary_operation_correlation_id`, `model_step_correlation_id`, `model_attempt_correlation_id` |

Supervision records from `POST /fork-controller/supervision-events/query` also
carry `tool_call_correlation_ids`, `tool_round_correlation_id`,
`model_step_correlation_id` and `model_attempt_correlation_id`, which are null
or empty when the touch has no such linkage.

A ledger joins records with these values:

- Every `tool.call.started` has exactly one terminal with the same
  `tool_call_correlation_id`.
- Every `model.started` has exactly one `model.completed` or `model.error` with
  the same `model_attempt_correlation_id`. A retried step keeps its
  `model_step_correlation_id` and gets a new attempt value.
- Auxiliary attempts pair on `auxiliary_operation_correlation_id` plus
  `attempt`.
- A supervision record's `tool_call_correlation_ids` follow the touched calls
  in order and equal those calls' `tool_call_correlation_id`. Its round, step
  and attempt values equal the same fields on the session's tool and model
  events.
- Two `tool.call.started` events in one session have the same
  `arguments_correlation_id` exactly when the model proposed the same
  arguments (canonical JSON), so together with `tool_name` it finds exact
  repeats. It says nothing about what the arguments were, and values from
  different sessions never match. Tools that don't publish their arguments,
  and starts recorded before this field existed, have none.

The rest of each record is the control plane's projection. `purpose` (for
example `context_compaction`), `usage_metrics`, `timestamp` and `sequence`
survive. So do the auxiliary attempt's `auxiliary_inference.purpose`,
`auxiliary_outcome` and `usage_metrics`, and a
`session.execution_profile.decided` event's `decision` and
`candidate_profile.fingerprint`. The private tool call, round, model step,
model attempt and auxiliary operation ids, the tool arguments and their
private digest never appear in controller-read output.

SDK reads return the store's own records, including the private
`arguments_identity_digest` on tool starts that controller HTTP reads never
show. It is an unkeyed SHA-256 of the session id and the arguments, so an SDK
reader could confirm a guessed argument for that session; it is recorded only
for tools that publish their arguments, whose terminals carry the redacted
arguments anyway. `event_correlation_ids(record)` and
`supervision_correlation_ids(event)` on `ForkControllerAccess` return the same
values the HTTP routes add.

Each value is an HMAC of the session id and the private id (for
`arguments_correlation_id`, the private arguments digest) under the host's
public authority alias keyring. Each kind has its own field name inside the
value, so values of different kinds never match. The values are the same on
every read and after a restart with the same key material. Rotating the active
key changes them, so a reader that joins records rebuilds its joins after a
rotation instead of mixing values from both keys. Because every value is
derived when it is read, all of a session's values change together: two starts
with the same arguments still match after a rotation, including when one was
recorded before it, and after a session is moved to another store.

- Correlation ids carry no authority. No session, interaction, approval, input
  or linkage resolver accepts one, and approval and user-input resolution
  refuse them.
- Only derived values are published. A payload field with one of these names
  that the host did not derive is dropped.
- `max_bytes` bounds each published page with its correlation values. A larger
  event or supervision page returns 413.
- Correlation values need a configured alias keyring. Without one they could
  only come from a process-local key that changes on restart, so a SQLite or
  PostgreSQL store with no keyring publishes none: controller reads still
  work, the correlation fields above are absent from every event and
  supervision record, and `event_correlation_ids` and
  `supervision_correlation_ids` return empty dicts. That includes the
  `tool_call_correlation_id` the control plane derives from its process-local
  key. An in-memory store always has a random key for as long as its data
  lives, so its reads carry the fields.

### Bearer-token authentication

`ForkControllerBearerAuth` is a ready-made `authenticate` callback that maps
bearer tokens to subjects:

```python
from cayu.server.fork_controller import ForkControllerBearerAuth

# CAYU_FORK_CONTROLLER_TOKENS='{"<token>": "svc:compass"}'
authenticate = ForkControllerBearerAuth.from_environment()
# or ForkControllerBearerAuth.from_file("/run/secrets/fork-controller-tokens.json")
# or ForkControllerBearerAuth({"<token>": "svc:compass"})
app_server.include_router(create_fork_controller_router(app, authenticate=authenticate))
```

- The configuration is a JSON object from token to subject. Two tokens may
  name the same subject, so a token can be rotated without downtime.
- Each token must be an RFC 6750 bearer credential of at least 32 characters.
  At most 64 tokens are accepted.
- The callback keeps only SHA-256 digests of the tokens. It compares the
  presented token with every entry using `hmac.compare_digest`, without
  stopping at a match.
- A missing, repeated, malformed or unknown `Authorization` header
  authenticates no one, and the router returns 401.
- Configuration errors raise `AuthConfigurationError` and name only the entry's
  position. Tokens never appear in errors, logs or `repr`.

An overlay that grants tools changes the child's body, so it needs
`execution_profile_selection="current_child"` with a `profile_adoption` whose
`requested_by.subject` is the authenticated controller. An overlay with only
instructions and memory keeps the inherited profile and needs neither. Send it
with the default selection: built-in adoption covers only forks that grant
controller tools, so an instructions-only fork that asks for `current_child` is
rejected unless a configured `ExecutionProfilePolicy` adopts it.

## Authority rules

- `CayuApp.fork_session`, scoped resource access, runtime hooks and message
  text cannot attach an overlay. Only `ForkControllerAccess` can, and only for
  its own controller name and enrolled agents. The source session's agent must
  be enrolled, and the child keeps that agent: a fork cannot retarget a source
  outside the enrollment to an enrolled agent.
- An overlay fork belongs to the controller that created it, with or without
  granted tools: only that controller can fork it or snapshot it. Other
  controllers and ordinary host forks are refused, because the fork's durable
  overlay record names its owner. The same holds for every session created
  under the fork, whose lineage marker names the same owner.
- Agent names containing `@fork-controller:` are reserved for the bodies that
  enrollment registers.
- The host ceiling is still inherited or narrowed, and then limited to the
  controller's `host_tools` (see [Host tool allowance](#host-tool-allowance)).
  Controller tools never come
  from `tool_capability_ceiling`; only the overlay's grants add them, and each
  grant must name a tool the enrolled controller serves. The store accepts a
  child ceiling wider than its source only by tools the overlay grants, on a
  body named for that controller; re-granting a tool the source already had is
  not a widening.
- Controller tools are never inherited. A fork of an overlay fork keeps only
  the tools its own overlay grants.
- Host tool policy, approvals and runtime hooks apply to controller tools as to
  any tool. Tool policies see the host agent's name. A fork that reaches an
  approval or a question stops there for its controller, not for a person (see
  [Gates in a controller's fork](#gates-in-a-controllers-fork)).
- Without an `ExecutionProfilePolicy`, Cayu adopts an overlay fork's profile
  only when the change is limited to the tool set (`direct_tools`,
  `tool_implementations`, `tool_view_grants`, `effect_authority`), the first
  invocation's budget, result shape and stop semantics
  (`invocation_budget_policy`, `structured_output`, `finalization`), and
  `runtime`, and only when the source's own registration is unchanged since it
  was created. If a host or controller registration changed in between, the
  change is not the overlay's, and adoption needs a configured policy. An
  unchanged profile, such as a re-fork of an overlay fork with the same tools,
  is adopted the same way. The decision is recorded with policy identity
  `cayu:fork-controller-overlay-adoption:v1`. With a configured policy, the
  policy decides.
- Agent-scoped budgets are counted by exact agent name, so they would not see a
  body's spend. While the host agent has an agent-scoped budget, runs of its
  fork-controller bodies fail closed. App and causal budgets apply as usual;
  forks share the source's causal budget.
- Scoped application subjects cannot resume or recover an overlay fork; the
  controller continues it through its own entrance.
- Tools in an overlay fork cannot publish to the host's knowledge store:
  `remember_knowledge` returns `publication_owner_closed`, so overlay memory
  never becomes host knowledge through an inherited tool.

## Host tool allowance

The host, not the controller, decides which host tools a controller's forks may
use. The controller's `tool_capability_ceiling` can only narrow that further.

- When a fork omits `tool_capability_ceiling`, the inherited host tools are
  narrowed to the enrollment's `host_tools`. With the default allowance, the
  fork has no host tools.
- When a fork's `tool_capability_ceiling`, its `initial_invocation`'s ceiling
  or a resume's ceiling names a host tool outside `host_tools`, the request is
  denied with `ForkControllerDenied` (403 over HTTP). This happens before any
  child is created and before any model or controller tool call. Cayu rejects the request instead of dropping the tool, so a
  controller never runs without a tool it asked for.
- Controller-served tools that the overlay grants are not part of the
  allowance and are unaffected by it.
- Provider-hosted tools such as OpenAI web search come from the agent's
  registration, not from the ceiling, so a fork cannot drop them. A controller
  can fork, replay or resume a fork of an agent registered with a hosted tool
  only when `host_tools` names that tool's type (for example
  `"openai_web_search"`). Otherwise the request is denied before any child or
  model request. Enrollment rejects a hosted type no enrolled agent registers,
  and any hosted type when the controller may run models, since the per-fork
  cap cannot bound hosted tools.
- Every replay of an existing fork and every resume through the controller
  entrance checks the child's durable ceiling against the current allowance.
  If the host has since removed a tool from `host_tools` that the child's
  ceiling still names, the replay or resume is denied and the child's ceiling is not
  rewritten. Restoring the allowance makes the same fork replay again.
- A request naming a host tool outside the allowance, by name or by the rule,
  answers the same bare 403 as any other controller denial, with no refusal
  code, since the check runs before the source is scoped. Read
  `agent_host_tools` from the enrollment to compare a request with first.
- `RequireFinalTool` is not enforced in a fork that cannot call any of its
  final tools. When the fork's ceiling leaves all of them out, as with the
  default allowance, a turn completes with the model's answer instead of
  being reminded and interrupted. Allow the final tool in `host_tools` and name it in the fork's
  ceiling to keep the requirement in the fork.

### Allowing tools by a rule

Instead of, or beside, naming tools, a host can give the allowance as a rule
over what each tool declares, so it follows every release without a list of
names:

```python
from cayu.fork_controllers import ForkController, ForkHostToolRule

ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    host_tool_rule=ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL,
    excluded_host_tools=("fetch_url",),
)
```

`effect_free_without_approval` admits a tool of the forked agent when all of
these hold in the agent's registration:

- it declares the effect `none` (see `cayu guide tool-effects`). An
  `idempotent` tool still changes something outside, and only its repeat is
  collapsed, so it is not admitted, and neither is an `external` one or a tool
  that declares no effect;
- the agent's tool policy lets it run without a person's approval: its policy
  coverage in `cayu inspect` is `allowed`, which Cayu Cloud's agent registry
  reports as approval `never`. A tool that sometimes or always needs approval,
  one the policy denies, and one under a policy Cayu can't read statically
  (`unknown`, such as a custom `ToolPolicy`) are not admitted. A fork that
  reaches an approval stops there (see
  [Gates in a controller's fork](#gates-in-a-controllers-fork));
- it is not an MCP tool. An MCP tool's effect comes from its server's
  `readOnlyHint`, which the application's author did not write, so the rule
  leaves every MCP tool out; name one in `host_tools` to allow it;
- it does not pause the session. A tool that declares `pauses_session`
  (`ask_user`, `sleep_until`) parks the session, and a person's answer or a
  timer's wake continues it later with no controller involved, so a fork
  holding one could run on outside its controller. The rule leaves them out; a
  fork that omits its ceiling isn't offered them, and a call to one anyway is
  answered "Tool unavailable for this model request." Name one in
  `host_tools` to allow it; the checks below still hold its fork;
- it is not one of the controller's served tools, and `excluded_host_tools`
  doesn't name it.

Provider-hosted tool types are never admitted by the rule; name them in
`host_tools` as above.

How the parts combine:

- A fork of an agent may hold the tools `host_tools` names (whatever their
  effect, as without a rule), the tools the rule admits for that agent, and the
  controller's served tools. A tool the rule admits for one agent is not
  allowed in a fork of another agent that registers the same name but doesn't
  qualify.
- `excluded_host_tools` only narrows the rule. A name no enrolled agent
  registers is ignored, so a later release may drop the tool. It needs
  `host_tool_rule`, and a name both `host_tools` and `excluded_host_tools`
  list is refused at construction: the configuration contradicts itself.
- A rule that admits no tool enrolls, and the server starts.

The rule is evaluated from the registration the process runs, each time a
fork is made, replayed or resumed through the controller entrance and each
time the enrollment is read, as `host_tools` is checked. Nothing is stored. A
tool that stops qualifying in a later release, because its effect, its policy
or its kind changed, is treated like a name removed from `host_tools`: a
replay or resume of a fork whose durable ceiling holds it is denied, and the
ceiling is not rewritten. A fork that omits its ceiling gets what the rule
admits, within the source session's ceiling.

#### Every continuation is checked, not only the controller's

A fork can be continued without its controller: a wake of a `sleep_until` the
host named, a crash recovery, or the host's own `app.resume` or a dispatch. So
the host's decisions are read from the current enrollment wherever a session
of the controller's [fork lineage](#fork-lineage) goes on, with or without a
rule:

- A wake is delivered as usual: the timer's result is the only thing it
  gives. Each call left in the woken round is refused before it starts, as
  below, and the next model step is refused, so the fork ends `failed` with
  the reason, exactly as when the gate stops any other step. The wake is
  closed and nothing is left pending or retried. If the woken round was the
  run's last step (`max_steps`), there is no next step: the run ends
  `interrupted` on its step limit. The refused calls' `tool.call.blocked`
  events carry the generic refusal text, not the exact cause; the exact cause
  is in the refusal the controller's next resume gets.
- Before each model step, compaction or auxiliary call, and in the budget
  evaluation after each step, a fork the controller made is refused with
  `ForkControllerDenied`, as the controller's own resume would be, when its
  agent is no longer among the controller's `agents`, or when its durable
  ceiling holds a host tool the allowance no longer admits. A run that
  reaches it fails (`session.failed` with `error_type` `ForkControllerDenied`
  and a message naming the tools or the cause and the way forward). Once the
  host restores what it took away, the controller can resume the failed fork:
  a call the model had proposed and the fork never ran is closed as refused,
  with one `tool.call.blocked` and no hook, whatever the tool's effect. It is
  never turned into an approval or an effect reconciliation nobody may settle,
  and the fork continues with a fresh step. A simulated call is closed with
  them, not answered as simulated. Forking again from the source
  works whether or not the host restores anything. Before a restore, a host's
  `recover_incomplete_sessions` sweep that takes failed sessions closes such a
  call the same way, as refused with no hook, and leaves the fork
  `interrupted` rather than `failed`. The `session.failed` event with the
  reason stays in the fork's events, and once the host restores what it took
  away the controller's resume continues the fork.
- Before each call, a round refuses a call that may no longer run, so it never
  waits for an approval or pauses the session, and it is answered with one
  `tool.call.blocked` event (`blocked_by` `fork_controller_allowance`, telling
  the model to finish with what it has) and nothing else: no start, no policy,
  no hook and no tool, live or in recovery. That holds for every call of every
  session in the lineage once the controller is no longer enrolled or may no
  longer run models, and for a host tool outside the allowance in a fork the
  controller made. A tool the fork
  [simulates](#simulated-tools) is not refused this way while the controller
  is enrolled with model runs: it runs nothing, and its call is answered as
  simulated.

A call already running when the host changes the allowance finishes. With an
unchanged allowance nothing differs: a fork's ceiling holds only what the
allowance admitted when it was made.

Dropping an agent from a controller's `agents` revokes the controller's forks
of that agent this way, with or without a rule: they are refused before each
step, every call left in a round is answered with the same blocked terminal,
and they no longer continue on a wake or a host's own resume. To let such a
fork go on, enroll the agent for the controller again and resume it. `agents`
can't be empty, and an environment enrollment is read once at startup, so a
restart that keeps the agent never drops it, even briefly. A fork that holds the
controller's served tools runs as the controller's body agent, which isn't
registered once its agent is dropped, so nothing can continue, interrupt or fail
it. Its continuations are refused with the reason before anything is consumed:
`deliver_session_wake` leaves the wake open, the host's own `resume` and the
controller's are refused, and a recovery sweep reports the sleeping fork
`skipped_unregistered_agent` with the reason and leaves it as it was. A fork in
any other state, such as one whose outcome was committed but not yet published,
is recovered as before. Once the agent is enrolled again, the next delivery
continues the fork. This case is only partly handled: if the
host never enrolls the agent again, the wake's retry window (24 hours) runs out
and the fork stays asleep and is never ended. Ending such a fork needs a way to
fail a session whose agent is not registered, which does not exist yet.

During a rollout, old and new processes run side by side, and each reads its own
enrollment. A release that keeps the same enrollment never fails a fork. A
release that adds an agent to a controller can fail one of that agent's brand-new
forks if an old process, which doesn't list the agent yet, continues it during the
overlap: an old web process serving a host resume, or a draining worker that
claims its wake before it learns it is draining. The controller's resume recovers
the fork once the rollout ends, but calls left in the woken round are lost. The
same overlap already exists when `host_tools` or the rule widens, and when model
runs are turned on.

A call is held to a revoked lineage from what its session's own record says.
A session created under a fork by a release that wrote no lineage marker
carries none, so its calls are not refused one by one; its next model step is
still refused, since that check walks its parents.

Sessions created under a fork, such as a subagent or a run the host starts with
the fork as its parent, keep their own agent's tools while the controller stays
enrolled with model runs: the allowance bounds the fork's own ceiling, not
theirs. So a child that is still running, or that its own wake continues, can
call its agent's tools after the host has narrowed the allowance and the fork
itself has been refused.

### Simulated tools

A host can also let a controller's forks hold the agent's other tools as
simulated ones, so a fork offers the model the same tools the agent offers and
still runs nothing outside its allowance:

```python
ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    host_tool_rule=ForkHostToolRule.EFFECT_FREE_WITHOUT_APPROVAL,
    simulate_host_tools=True,
)
```

With `simulate_host_tools`, a fork may hold every tool its agent registers
except tools that pause the session for a person or a timer (`ask_user`,
`sleep_until`). A tool in the allowance runs for real, as above; every other one
is simulated. A fork that omits its ceiling keeps all of its source's tools,
split that way; an explicit ceiling may name any of them. A pausing tool
outside the allowance is still refused, and a fork that reaches one in the
allowance stops there (see [Gates in a controller's fork](#gates-in-a-controllers-fork)).

A call to a simulated tool runs neither the tool nor any `before_tool_call` or
`after_tool_call` hook, and the tool's policy is never asked (a policy can have
effects of its own). What production would do is still decided, from what can
be read without running anything:

- A call production refuses before running it is refused the same way: a call
  whose arguments don't match the tool's schema, and a call to a tool the
  agent's policy always denies (its static policy coverage is `denied`). The
  fork gets production's `tool.call.blocked` terminal, with the same result
  text, decision and reason; only the policy's own metadata, which a static
  reading can't reproduce, is left out. It is planned as denied, as production
  plans it, so it adds no taint to the round's later calls.
- Every other call is planned as allowed, so it never becomes an approval and
  never stops the fork. The runtime records it (`tool.call.started`) and answers
  it with the tool's [stand-in](#stand-ins), when the host trusts it, or else with
  the result "This call was recorded and not carried out: the tool is simulated
  in this fork.", structured as
  `{"status": "simulated", "source": "not_carried_out"}`.

Every event of a simulated call is marked, so a reader can tell it from a real
one and see what production would have done:

- the start event and every terminal carry `"simulated": true`;
- a terminal carries `simulated_by`, where its result came from:
  `author_stand_in` for a stand-in's answer, `not_carried_out` for the fixed
  result, `blocked` for production's refusal. A
  call the fork was cancelled before answering gets the ordinary interrupted
  terminal, still marked `simulated`, with `simulated_by` `not_carried_out` (or
  `blocked` for a call production refuses);
- a terminal carries `policy_coverage`, the agent's policy for that tool read
  statically: `allowed` (production runs it), `denied` (production refuses it;
  the terminal is that refusal), `approval_required` (production would ask a
  person first), or `conditional` or `unknown` (production decides each call, by
  its arguments, taint or a policy Cayu can't read). For the last three the
  simulated answer stands, and the coverage says that in production the call
  would have waited for a person or a per-call decision.

A simulated call's arguments are published by the tool's own rule, as for a
call that ran, and controller reads carry these fields, so a controller can
count a fork's simulated calls, and judge them, from its events. A simulated
call taints the fork like the call it stands for, and counts for
`RequireFinalTool` when its result is not an error.

Which tools a fork simulates is fixed when the fork is created, in a
runtime-owned record (`cayu:fork_simulated_tools`) written with the fork. A tool
the fork's initial invocation narrows away (its `tool_capability_ceiling`) is
neither held nor simulated: the fork's ceiling, its record and its profile
all describe what the fork ends up with, so turning simulation on never changes
whether such a request is accepted. No
request can set, change or remove it, and a session without a controller's
overlay record never simulates anything. A tool that later joins the allowance
stays simulated in that fork, and a fork of a simulating fork keeps every tool
its source simulated. Turning `simulate_host_tools` off revokes every fork that
simulates a tool, even one whose simulated tools have since joined the
allowance: its replay and resume through the controller entrance are refused,
and so is a new fork of it.

The simulated tools are part of the fork's execution profile: its effect
authority records them, so the fork's profile differs from its source's only in
its tools. A
fork that keeps its source's profile (`inherit_parent`) needs no adoption, as
with a narrower ceiling; a `current_child` fork is admitted by the built-in
overlay adoption. A fork of a simulating fork that keeps its source's profile
and simulates none of its tools (narrowed to real ones) carries the effect
authority its source wrapped, which its source's record names, and its own
record says so; it is accepted with simulation on exactly as with it off.
Every other session, the agent's own included, keeps its profile byte for
byte.

After a crash, recovery answers a simulated call exactly as a live call is
answered (one function decides both, with the same argument validation and
policy coverage), since nothing ran: it never hands one to a person to
reconcile, never replays it, and never pauses a round to ask about it, whatever
the tool's declared effect. A recovery plan, such as the one a server runs at
startup, offers automatic repair for it and still checks the round's real
calls. The same holds in a round a wake continues (a fork
that holds `sleep_until` for real), including when the process is lost inside
it: a simulated call that started without an answer is answered again, never
handed to manual recovery, which nobody can settle in a fork. A call the
round's plan already refused (one the step didn't expose, or production
refuses) keeps that refusal after a crash: it is never answered as simulated. As for any session,
work a fork had in flight continues only under the profile it started with: a
release that drops a tool the fork holds is profile drift, and recovery refuses
it with an `ExecutionProfileMismatchError` until the tool is restored. Turning
simulation off doesn't change how
a round already in flight is recovered: its simulated calls keep their simulated
answers and never run.

With simulation on, the enrollment answer reports `"simulate_host_tools": true`,
and each `agent_host_tools` entry lists `simulated_tools`: the agent's tools a
fork may hold as simulated, sorted. With stand-ins it also reports
`stand_in_tools`, and each entry lists the agent's simulated tools whose
stand-in answers them. A fork's request may name any tool in
`host_tools` or `simulated_tools`. Without simulation both fields are left out,
and their absence means no simulation.

#### Stand-ins

A tool's author can write a typical answer for its simulated calls,
`Tool.stand_in(arguments)` (see `cayu guide authoring`, "Answer a simulated
call"). A stand-in is the author's code run for a call nobody approved, so
the host names each tool whose stand-in it trusts:

```python
ForkController(
    name="compass",
    subjects=("svc:compass",),
    agents=("finance-monthend",),
    simulate_host_tools=True,
    stand_in_tools=("post_journal",),
)
```

`stand_in_tools` (and `CAYU_FORK_CONTROLLER_STAND_IN_TOOLS`, comma-separated)
needs simulation on and an app tool timeout (`tool_execution.tool_timeout_seconds`):
a stand-in runs under the limit the real call would have, and without one it
could hold a call for ever. Each name must be a tool an enrolled agent registers
with a `stand_in` of its own; enrollment refuses any other name, as it refuses
an unknown name in `host_tools`. Names rather than one switch let a host trust
its own tools' stand-ins without trusting every installed package's.

A simulated call to a tool named there gets the stand-in's answer:

- called with a copy of the call's validated arguments; a call production refuses
  (invalid arguments, a denied tool) is refused before it is reached;
- run on a thread of its own, never on the event loop, in the call's context
  (its trace and logs belong to the call), for at most the call's own time limit
  (the app's tool timeout, within the run's remaining time). A thread can't be
  stopped: a stand-in that overruns keeps its thread until it returns, the call
  fails (`stand_in_timed_out`), and Cayu logs a warning with the count of such
  threads. The threads are daemon threads, so one that never returns doesn't
  keep the process from exiting;
- at most as many stand-ins run at once as the machine has CPUs, counted for the
  whole process (every app and fork in it share them), and one session holds at
  most half of them (at least one), so one fork whose stand-ins never return
  can't take them all. When its session's share or every thread is held, a
  simulated call fails without starting (`stand_in_capacity`). The call's result
  says only that: the counts, which are the process's and so about other
  sessions' stand-ins, go to a warning in the log. Overruns never block the
  event loop or other tools, but several forks' overruns together can still
  starve other stand-ins until they return;
- a raise, an awaitable or any other return fails the call (`stand_in_raised`,
  `stand_in_result_invalid`), without the exception's text, even when it raises
  after the call's time is up. Whatever it raises (`TimeoutError`,
  `StopIteration`, `asyncio.CancelledError`, `SystemExit`, `KeyboardInterrupt`)
  stays on its thread: the call reports `stand_in_raised`, never a timeout, and
  nothing of the exception's type or text reaches a result, an event or a log.
  Cancelling the call itself still cancels it; the thread runs on, counted,
  until it returns. A returned result that can't be serialized fails the call
  as `stand_in_result_invalid`;
- its answer is published only within two bounds, each with its own measure:
  its serialized size (the bytes the call publishes) within the app's inline
  limit for tool results (an `ArtifactExternalizingToolResultPolicy`'s
  `max_inline_bytes`, else Cayu's default), and its canonical durable size
  (numbers in canonical durable form, as the publisher measures a terminal)
  within the tool's terminal payload limit, when it declares one. The answer
  is serialized, a copy is built from those bytes, and the copy is prepared by
  the publisher's own function, as any tool's result is before its terminal:
  fields the runtime reserves for itself are stripped, and an error with blank
  content gets the text `Tool returned an error without details.`. Only that
  prepared answer is measured (the terminal size by the publisher's own
  measure, so the publisher never replaces it), recorded as the call's outcome
  and published, so a live call and its recovery can't disagree about it.
  Outside either bound the call fails
  (`stand_in_result_too_large`, with `limit_bytes`);
- its answer is never projected. A stand-in's answer is the tool author's
  typical result, bounded by its own limits: so it must also be content the
  app's `ArtifactExternalizingToolResultPolicy` (else Cayu's default one) would
  leave inline, by that policy's own measure (`max_inline_bytes`,
  `max_inline_token_estimate` with its `estimate_tokens`, and the projection
  ceiling), or the call fails as `stand_in_result_too_large` (with
  `limit_tokens` when the policy has a token limit). A custom projection
  policy is not applied to it, and it is held to Cayu's default inline limits.
  No projection policy is asked about a simulated call's result, live, when a
  paused round continues, before observational hooks or in recovery, so it
  carries no projection record, writes no artifact, and every path publishes
  the same bytes. Projection policies see only results already redacted of
  the session's secrets, so skipping them changes no redaction;
- a cheap count first refuses, without serializing, only an answer that counts
  over twice the inline bound (for JSON values it never counts more than 1.25
  times what is serialized), so a huge answer is never serialized whole, and
  the serialized bytes are held to the same twice before anything is prepared
  from them. It must be a plain `ToolResult`, not a subclass (whose own
  serializer would be the author's code); anything else fails as
  `stand_in_result_invalid`.
  All of this (closing a returned awaitable, the type check, counting the
  answer's size, which stops as soon as it passes the limit, and the validated
  copy the call publishes) happens on the stand-in's own thread, within the
  call's time limit and the thread bound, so no author code and no work that
  grows with the answer runs on the event loop;

Cayu can't stop a stand-in from reaching the network or the tool's credentials;
naming the tool is the host trusting its author not to. Which tools a fork's
stand-ins may answer is fixed when the fork is created, in its simulation record,
and is part of its profile, since it changes what the model sees. Trust is also
read at the moment of each call: a stand-in runs only while the fork's controller
is still enrolled naming it, with model runs. A host that stops trusting one
revokes the fork: a call a crash left is still answered, with the fixed result,
and every later continuation of the fork, the controller's and the host's own
alike, is refused with `ForkControllerDenied`. The model can't tell a
stand-in's answer from a real one; a controller judges from the terminal's
`simulated_by`.

After a crash, recovery calls the stand-in again for a call that had no answer
yet, so a stand-in that sometimes raises can fail that call. Every path answers
through the same function as a live call, a woken round that lost its secret
scope included, so a crash doesn't change what the model is told unless the
host stopped trusting the stand-in, and no path projects the answer, so the
model is told the same bytes on each. An answer already recorded or staged is
always the one that stands. A stand-in is asked only for a call its round's
plan let run: a call the step didn't expose, or one the plan refused, keeps
that refusal on every path, after a crash too.

What simulation doesn't cover: a provider-hosted tool runs at the provider and
still needs its type named in `host_tools`; a subagent the fork starts for real
holds its own agent's tools under the host's usual rules; and a simulated write
changes nothing, so a later real read won't see it.

## Gates in a controller's fork

A fork runs under the host agent's tool policy, so a host tool in `host_tools`
or a controller tool that the policy sends for approval stops the fork at a
gate, and so does a question (`ask_user`). The fork is then `interrupted`, and the controller
reads the proposed call from the fork's events (`tool.call.approval_requested`,
`session.interrupted`).

The gate is the controller's, not a person's:

- The host's inbox doesn't list or count it (`GET /api/inbox`,
  `GET /api/inbox/counts`), and the inbox routes answer 404 for its items, so
  no one can approve, deny, answer or dismiss it there. The human-attention
  handoff doesn't pass it to a receiver either.
- Every other way to decide it is refused as well: `resolve_tool_approval`,
  `resolve_user_input`, their recovery forms and human review raise
  `HumanReviewDenied` (403 over HTTP) for a controller's fork. No decision runs
  the tool, and none continues the fork with another model call.
- The controller entrance has no way to decide a gate either, and `resume`
  refuses a session that waits on one. A fork at a gate stays there; the
  controller can fork the same source again with a different overlay.

So give a fork a gated tool only to see what the agent would propose. A tool
whose call should run in the fork must be one the host's policy allows without
approval. With [simulated tools](#simulated-tools) a gated tool outside the allowance
doesn't stop the fork: its calls are simulated, and their terminals say
`policy_coverage` `approval_required`.

A wake is the one continuation that needs no decision: a fork holding a
`sleep_until` the host named in `host_tools` is continued by its wake. The
rule never admits it, and a woken fork runs only within the current allowance
(see [Every continuation is checked](#every-continuation-is-checked-not-only-the-controllers)).

## Operating mode

`observe` is the only operating mode. An observing controller forks host
sessions, continues its own forks when the host allows model runs, reads the
sessions of its enrolled agents, and describes its enrollment. The
controller entrance has no way to write to the session it forked from: it
cannot add messages to it, steer it, resume it or resolve its approvals, and a
fork cannot use it as the destination. Modes that write to the trunk are not
available.

## Instructions and memory

The overlay layer is one user-role message after the selected history:

```text
<cayu_fork_overlay version="1">
{"controller":"compass","instructions":"...","memory":[...],"scope":"this_fork_only"}
</cayu_fork_overlay>
```

It is rebuilt from the child's durable record for every model request. It is
not appended to the transcript, not written to any knowledge store, and does
not change the source session, its transcript or its registered body. Because
the source history and system prompt are unchanged, the shared prompt prefix is
preserved. The layer is added after context selection, so `instructions` and
`memory` together are capped at 32,000 characters
(`FORK_OVERLAY_CONTEXT_MAX_CHARS`). Overlay text containing a value from the
app's `SecretRedactor` is rejected; vault secrets that the redactor does not
know about are not checked.

## Identity, restart and results

The overlay is part of the fork request, so it is inside the fork request
digest that the child's lineage records. A generated child id is derived from
it. `session.forked` also carries `fork_overlay_controller`,
`fork_overlay_fingerprint` and `fork_overlay_tool_names`. The child stores the
exact overlay with its fingerprint under runtime-owned metadata.

- Retrying the same fork after a lost acknowledgement or restart returns the
  same child and the same `session.forked` event, while the controller is still
  enrolled for that child's agent; the source session need not still exist. A different overlay for the
  same `session_id` conflicts.
- A changed overlay record fails closed before any model request, and so does a
  fork-controller body session whose overlay record is missing.
- A changed controller tool contract changes the child's execution profile, so
  resume fails closed until the change is adopted. A missing enrollment makes
  the body unregistered and resume fails.
- MCP adapters with an explicit `connection_id` now have a portable
  execution-profile identity based on the server's tool contract, so controller
  tools keep their identity across processes.

Results come back as an ordinary child outcome. To deliver a finding to the
trunk, use the durable session-message path (`enqueue_session_message`), not
the overlay.
