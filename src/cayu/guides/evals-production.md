# Evaluate production sessions, scenarios, and memory

Use this guide when a completed or failed retained session is the behavior you
want to understand. Cayu can score the evidence already captured, save it as a
baseline, and—when the session can be reconstructed under current published
authority—run a controlled fresh scenario through the same evaluator.

## Check a native process evaluation

For a run launched with `cayu eval run --processes ...`, use its recorded
`--process-directory`:

```bash
cayu eval status .cayu/evals/run-001 --sessions
cayu eval failures .cayu/evals/run-001 --json
cayu eval export .cayu/evals/run-001 --output run-001-receipts.zip
```

These commands inspect retained receipts and explicit read-only session links
without loading the target. Recorded results, provisional trial progress, and
recent session activity are separate facts. An admitted launch or a persisted
`running` session does not prove a live owner. Missing or truncated evidence is
reported explicitly; export never resumes work or promotes an incomplete run.
Use `--case CASE_ID` to focus failure inspection. The ZIP contains native
receipts and worker results; preserve application session stores separately.

## Evaluate a retained session

Open the finished session's action menu in the Developer dashboard and choose
**Add to evals**. Select an existing authored or corpus suite, or create a new one.
**Add as a case** saves runnable input in a new immutable suite revision;
**Score this session** records one captured case without changing an existing
suite's runnable membership. Review the exact addition before saving. A saved
request can be retried after a lost response without creating a second operation.

From a terminal or a coding agent, `cayu eval add-session` makes the same addition through
the same server API; add `--application NAME` for a Cayu Cloud Agent's session:

```console
cayu eval suites list
cayu eval add-session SESSION_ID --suite SUITE --mode case --preview
```

`--mode score` scores the session instead, and `--new-suite ID` creates a suite. The
preview prints the exact plan and `commands.publish`, the command that saves it; running
that command again after a lost response returns the original receipt, and a plan the
session or suite no longer matches is refused (`eval_addition_changed`) rather than saved.

For the detailed capture, export and fresh-run tools, expand **Captured evidence,
export and fresh execution**, then choose **Open captured evaluation details**.

1. Review **Captured evidence** before adding expectations. Missing, redacted,
   truncated, or unavailable evidence is not a failed assertion and must not be
   replaced with a guessed value.
2. Give the suite and case durable names. Use **Add observed** only for behavior
   that should remain true; incidental wording or a mistaken tool call does not
   become correct merely because it happened once.
3. Choose the assertion kind that matches the claim: final output, tool called,
   bounded tool arguments/result, process event/order, child status,
   workspace/artifact structure, usage/cost, or memory attribution.
4. Choose **Preview score** after every edit. Preview rescans the retained
   evidence with the same compiler and evaluator used for fresh runs.
5. **Save evaluation** records the exact captured result. **Approve baseline**
   makes that immutable revision the default comparison only after human
   review.

**Run on current app** is available only when the captured input can be
reconstructed safely. It uses the current registered specialist, provider, tools,
environment, policies, and limits. A readiness message that names a missing
tool, environment, secret, fixture, approval path, or evidence field is a real
current dependency—not a request to fabricate it in the browser.

If the launch response is lost, **Retry exact launch** sends the original evidence,
execution profile, limits, budget and operation key. Catalog updates do not turn
that retry into a different launch. The private request remains in this open
workbench; it is not stored in the URL or browser storage. Closing, navigating
away or previewing different evidence requires explicitly abandoning its recovery
once the request is no longer pending. Abandoning is not cancellation, and the
original work may already be running. Reloading cannot restore private evidence.

From a terminal or a coding agent, `cayu eval capture` does the same through the same server
API; add `--application NAME` for a Cayu Cloud Agent's session:

```console
cayu eval capture preview SESSION_ID
cayu eval capture save SESSION_ID --expected-candidate-revision REV
cayu eval baseline approve --result RESULT_REVISION
cayu eval capture run SESSION_ID --expected-candidate-revision REV
```

`capture preview` is **Preview score**: it returns the retained `evidence` (in `candidate`),
the suite and case the capture proposes, their `captured_score` over that evidence, and
whether the session can run afresh (`runnable_conversion`). `--suite-id`, `--suite-name`,
`--case-id`, `--case-name` and `--assertion JSON` (repeatable, in the corpus assertion format,
in place of the proposed checks) edit them as the details do. The preview prints
`commands.save` and, for a runnable session, `commands.run`, both for that exact candidate.
`capture save` is **Save evaluation** and prints `commands.baseline`, which is **Approve
baseline**. `capture run` is **Run on current app**, with `--trials`, `--max-concurrency`,
`--trial-timeout-seconds`, `--max-steps`, the per-trial limits and `--max-cost`; after a lost
response its `commands.continue` repeats that launch and answers with the run it admitted. A
deploy changes the captured evaluation, so after one the continuation lists the runs instead
of repeating the launch.

## Build a controlled multi-stage scenario

Use **Production scenario** from a captured session, or choose **Multi-stage
scenario** on a case’s **Input** tab in **New suite** or **Edit suite**.
**Evals → Settings → Production scenarios** provides the same editor, a paginated
library of saved revisions, **New scenario**, and exact-revision downloads.
Select a saved revision to edit it or run it on its own. Save or discard edits
before selecting another scenario.

- The initial event creates one fresh session.
- **Queue input** delivers ordered follow-up input on the next turn or when the
  session is idle.
- **Resume input** supplies a typed user-input answer or an ordinary session
  resume at the authored checkpoint.
- **Approval** requires a new decision for the named current tool occurrence.
  A production approval is never replayed into the fresh trial.
- **Add part** can add structured JSON. A file part must refer to a retained,
  digest-bound artifact requirement; a browser path or upload cannot create
  server-side file authority.

In a suite draft from `cayu eval suites draft`, a case runs a saved scenario with
`"stimulus": {"kind": "scenario", "scenario_id": "ID", "scenario_revision": "REVISION"}`.

Choose **Check readiness** before saving. The preview binds the exact current
target, execution profile, scenario revision, environment, fixtures, secrets,
effects, evidence policy, limits, trials, concurrency, timeout, and cost bound.
Prepare retained artifacts only through the displayed server-owned **Prepare
fixture** action. **Run scenario** admits that exact reviewed binding. If its
response is lost, retry **Run scenario** here before switching tools; the original
request identity is retained. If recovery remains unavailable, **Abandon scenario
recovery** releases only this tab's recovery handle after confirmation. It keeps
your draft and settings and requires a fresh readiness check before a new run.
It does not cancel or erase accepted server work; a new run can duplicate that
work. Abandonment is unavailable while a request is in flight. Closing the
browser does not cancel server work.

From a terminal or a coding agent, `cayu eval scenario` checks, saves and runs a scenario
through the same server API; add `--application NAME` for a Cayu Cloud Agent:

```console
cayu eval scenario check --session SESSION_ID
cayu eval scenario run --scenario REVISION
```

`--session` takes the scenario a finished session's capture proposes, `--file FILE` a
scenario JSON file, and `--scenario REVISION` a saved revision from `cayu eval scenario
list` (`cayu eval scenario show REVISION` prints it). The launch settings are options such as
`--environment`, `--trials` and `--max-cost`. `check` runs nothing; `--save` saves the
checked revision. A ready check prints `commands.run`, which runs that revision under an
operation ID and the binding it reviewed. `run` saves the revision and admits the run, and
its `commands.continue` repeats that admission after a lost response. Repeating either
command answers with the run it admitted, even after a deploy, without starting a second
one.

A check that names a file requirement with `artifact_binding_required` needs **Prepare
fixture**. From a terminal, name the requirement and the same scenario source:

```console
cayu eval scenario prepare-fixture REQUIREMENT_ID --session SESSION_ID
```

It copies the retained file into a reusable fixture of the scenario's environment (from the
requirement's own reference, or `--artifact REQUIREMENT_ID=ARTIFACT_ID`), saves the scenario
revision that uses it, and, once that revision is ready, prints `commands.run`. Preparing
again changes nothing.

During execution, the run page shows queued, running, awaiting-input,
awaiting-approval, cancelling, and terminal trial phases. Approve or deny only
the displayed fresh request. Cancellation is a durable server request, not a
browser-only status change. From a terminal, `cayu eval runs show RUN_ID` lists each trial's
phase, and for a trial awaiting approval the tool and the checkpoint (`pending_event_id`)
it waits on:

```console
cayu eval runs show RUN_ID
cayu eval scenario approve RUN_ID --event CHECKPOINT_ID
cayu eval scenario deny RUN_ID --event CHECKPOINT_ID --reason "Not the reviewed action."
cayu eval runs cancel RUN_ID
```

`approve` and `deny` decide the checkpoint the trial awaits (`--trial N` when several do).
`--event` decides only while the trial still awaits that checkpoint, and a checkpoint takes
one decision. Every trial of a run has the same checkpoints, so after a lost answer run the
error's `commands.continue`: it names the trial, its session and the checkpoint, and records
nothing new if the decision was recorded, where the bare command would decide whichever
trial awaits approval by then.

## Check tool and process behavior

Prefer the narrowest truthful assertion:

- **Tool arguments contain** and **Tool result contains** use bounded JSON
  subsets. Result checks are available only for explicitly retained public-safe
  fields or text.
- Process assertions use Cayu's closed event vocabulary. Use exact order only
  when intervening events should make the case fail.
- Workspace and artifact checks are structural by default: declared path or
  filename, media type, digest, and size. Raw workspace content is not portable
  evidence.
- Usage and cost checks depend on complete runtime evidence and an applicable
  price book. Unpriced cost remains unavailable rather than zero.

## State the revision of the code you evaluate

A `WorkflowEvalTarget` or `ApplicationEvaluator` states an `implementation_revision`,
and results are comparable only while it stays the same. Compute it from the sources:

```python
from pathlib import Path

from cayu.evals import source_files_revision

ROOT = Path(__file__).resolve().parent.parent
revision = source_files_revision(
    ROOT, [Path(__file__), "app.py", "uv.lock", "agents", "prompts", "workflows"]
)
```

For a workflow target, include the Agent's own code, not only the eval file: list every
file and package that changes what the Agent does. Otherwise a changed prompt or tool
keeps the old revision, and results of different code look comparable. A directory counts
all its files except caches and hidden files. A missing path is an error. Leave out files
that trials can't read, such as `evals/private`, by naming the eval files one by one.

## Portable trials

A portable trial asks one self-contained question and records what the agent
submitted. In a convention project, choose the registered agent and the tool
that finishes its answer. For example, to use the tool `deliver_result`
on the agent `assistant`, run

```bash
cayu generate portable --agent assistant --answer-tool deliver_result
uv run --no-sync pytest tests/test_portable_adapter.py
```

Use `--dry-run` to inspect the changes. The generator writes `evals/portable.py`
and the test. Existing custom files are preserved. For a tool that requires
structured arguments, give the test a valid example in place of its string
values. Run the test, then redeploy the project. Select a case that checks the
same tool and argument names.

The generated binding uses the configured provider and follows the agent's
model slot on live trials. The coding preset needs a custom binding.
Each invocation gets a fresh application with in-memory session, task and
optional knowledge stores. The trial replaces just the selected answer tool
with a recorder that uses its input schema. The original writer never runs.
Ordinary runs keep their existing tools and approval rules. Other trial tools
keep their policies, with approval required for external effects. Only register
tools suitable for isolated evaluation. A refreshable MCP toolset can change
after registration, so the adapter requires a fixed tool list instead.
Trial sessions stay out of the live approval inbox. A trial that pauses for
approval or fails cannot supply a completed result. A final-tool reminder
within the same interaction still counts as one turn.

A probe without a model checks the binding, registration and revision. It
cannot show that a live provider is reachable, that the model will call the
tool correctly, or that the answer will pass a case. The scripted test exercises
one example through evidence projection without contacting a model.

For custom registration, pass your own `register(app, provider)` function to
`cayu.evals.portable.PortableAdapter`. Install the agent and its tools on the
fresh app and honor the scripted provider override. Keep the binding file and
any read-only fixtures fixed across candidates. Supply their content digests
in `fixture_revisions`. The adapter revision hashes the binding bytes, contract
version, agent and answer tool, answer or output schema, recordable tool names, evidence
policy, knowledge scope and declared fixture revisions. Changing a prompt
alone preserves the pin.

### Agents that return structured output

An agent whose run returns structured output has no final tool to record. Pass
the specification the production run uses, and leave the answer tool out:

```python
from pathlib import Path

from cayu.evals.portable import PortableAdapter

from agents.registration import register_agents
from configuration import configured_provider
from workflows.review import review_output

_adapter = PortableAdapter(
    agent_name="reviewer",
    answer_tool=None,
    output=review_output(),
    binding=Path(__file__),
    register=lambda app, provider: register_agents(app, provider_override=provider),
    provider_factory=configured_provider,
)

adapter_revision = _adapter.adapter_revision
output_contract = _adapter.output_contract
run_portable_question = _adapter.run_portable_question
project_portable_evidence = _adapter.project_portable_evidence
```

Export `output_contract` in place of `REQUIRED_TOOL` and `recordable_tools`.
Import the specification rather than copying it, so that a changed schema
changes the adapter revision. Give it a name of 1 to 64 letters, digits,
underscores or hyphens. If it names a check, register that check in `register`.

`output_contract()` returns the output's name and its JSON schema, unchanged.
When a person says what one field should have been
(`cayu cloud cases check-output`), Compass puts that value into the session's
own validated output and runs the schema check production runs. A value the
check refuses can't become a case, even if it would pass with other fields
changed too. A check you registered for the output isn't run.

A text value also needs `--exact`, because different wording can be equally
right. It doesn't when the check refuses other text in that field because the
field has a fixed list of values. Every comparison is exact, and numbers
compare by value, so `3` equals `3.0`.

One binding covers one agent and one output. The trial sends the question as
the only user message, so it suits a step that starts from a single message.

### Module interface

If you need a different application factory, keep this module interface:

- `REQUIRED_TOOL` names the final tool. `recordable_tools()` returns the set of
  names the trial can record. `adapter_revision()` returns a `sha256:` digest.
- For structured output, `output_contract()` replaces both names. It returns
  the output's `name` and its `json_schema`.
- `await run_portable_question(invocation, question)` returns an open app and
  its trajectory. Use the invocation as the root session ID, pass the exact
  question as the single user message, and finish without resuming. Close the
  app on error.
- `project_portable_evidence(app, trajectory)` returns the standard
  `AssertionEvidenceView`. The caller closes the app after projection.

## Evaluate memory without overstating causality

Memory evaluation has three different questions:

1. **Structural exposure:** did reviewed items enter the candidate context, and
   were they exposed to the provider? Add **Require memory exposure** and set
   admitted-item and provider-exposure bounds. This needs complete attribution
   evidence for the selected source lifecycle.
2. **Semantic use:** did the answer apply the relevant remembered facts
   correctly? Add **Reference-backed judge**, replace the blank expected fact
   with trusted evaluator-only truth, and calibrate the rubric. This judges the
   output; it does not reveal private memory content to the candidate.
3. **Causal contribution:** did memory cause an improvement? An ordinary run
   cannot answer that. Use the protected paired-intervention report only for a
   validated campaign that controls the memory variant and retains comparable
   trial evidence.

**Evals → Settings → Memory reports** accepts the campaign request JSON (up to
32 MiB). **Build report** validates it against stored results and shows paired
comparisons, availability and variant dispositions. Download **JSON** or **HTML**,
or **Clear report** before choosing another request. This tool builds reports;
it does not launch a memory campaign or fill in missing trial evidence.

**Evals → Settings → Import / export** imports a portable corpus JSON file (up to
8 MiB) and lists saved corpora for the selected specialist. **Download** exports
the exact stored revision, without running trials.

From a terminal, the same server API imports, lists and downloads corpora; add `--application
NAME` for a Cayu Cloud Agent. `cayu eval memory-report` builds the memory report from the same
request without a server, so it doesn't check the request against stored results:

```console
cayu eval corpora import evals.json
cayu eval corpora list
cayu eval corpora download REVISION --json-output evals.json
cayu eval memory-report request.json --format html --output memory-report.html
```

Session-scoped memory aliases are diagnostic labels, not stable case identity
across fresh runs. Results retain bounded source/lifecycle evidence and safe
immutable references, never raw private memory identity or content.

## Objectives for Compass

Compass on Cayu Cloud watches how an Agent runs and proposes changes, and it
judges every finding by the objectives the Agent's Release declares. Cloud
refuses to enroll an Agent whose Release declares none (`no_objectives`).
Declare them in `pyproject.toml`, next to the evals that check a change:

```toml
[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.agent:build_eval"]
```

`objectives` is a project-relative path; keep it outside anything a change may
edit. Name at least one of `eval_targets` (the `module:attribute` form of
`[tool.cayu].eval_target`), `corpora` (portable corpus files) or
`benchmark_packages`; the missions Compass makes ready evaluate on
`eval_targets`. `evaluator_only_paths` lists material a candidate must never
see, such as reference answers.

An eval target can also name a host scorer and a held-out split. The scorer
decides each case in the evaluator's process from what the agent's run
recorded, so a candidate never grades itself; the split names the sealed cases a
change is accepted on, and every other case is for development. Each key is one
of `eval_targets`, and `withheld` files and the `split` must lie under
`evaluator_only_paths`. The scorer's module is protected like an eval target's:

```toml
[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.agent:build_eval"]
evaluator_only_paths = ["evals/private"]

[tool.cayu.improvement.host_scorers."evals.agent:build_eval"]
entry_point = "evals.agent_scorer:build_scorer"   # returns the checks per case id
withheld = ["evals/private/answers.json"]

[tool.cayu.improvement.held_out."evals.agent:build_eval"]
split = "evals/private/held-out.toml"
```

A minimal objectives file, with the optional parts commented out:

```toml
schema_version = 1

# Required. The share of decisions granted autonomy that a person still
# reviews, in basis points from 0 to 10000 (500 = 5%).
sampled_review_rate_bps = 500

# Required, at least one. Suites whose compared results must not regress,
# each named once by the id its eval or corpus gives it.
[[correctness_floor]]
suite_id = "agent-output"
# metrics = ["status", "score", "reliability"]  # the default: all three

# Tools or approval gates that require a person under the current policy.
# An entry without approval_gate covers every gate on the tool. The tool
# policy enforces the requirement. `cayu check` warns when a tool listed
# without approval_gate can run without a person.
# [[mandatory_controls]]
# tool_name = "issue_refund"
# approval_gate = "refund-over-limit"

# Goals per verified completion. Recorded, not enforced.
# [targets]
# cost_per_verified_completion = { amount = "0.25", currency = "USD" }
# seconds_per_verified_completion = 90
# human_attention_requests_per_verified_completion = "0.2"

# This example limits changes to prompts.
[mutable_surfaces]
scope = "restricted"
body_paths = ["prompts"]
# execution_profile = true  # may change the execution profile
# model_per_step = true     # may change the model each step uses

# Who approves each kind of change. Schema version 1 accepts only "person",
# which is the default, so the table can be left out.
# [approval_rules]
# body_paths = "person"
# execution_profile = "person"
# model_per_step = "person"
# autonomy_grant = "person"
```

For presets with evals, `cayu new` requests `scope = "whole_agent"` without
`body_paths`. If you add a tool that always asks a person for approval, list it
under `[[mandatory_controls]]`. You can keep `scope = "whole_agent"`.

Use `scope = "restricted"` to limit edits to selected paths, such as the
`prompts` directory in the example. In either scope, evaluator inputs, scorer
dependencies, project configuration and any owner exclusions in
`protected_paths` stay protected even within editable directories. The host
must authorize the scope. Check the declaration before deploying.

```console
cayu objectives validate
cayu cloud deploy .
cayu cloud compass enroll my-agent --agent my-agent
cayu cloud compass verify my-agent --wait
cayu cloud compass findings list my-agent
```

`--agent` names a Cayu agent inside the Agent that Compass watches, and the
Agent must register it. Repeat it to watch several; each `enroll` sets the
whole list, so an agent left out is no longer watched. `cayu cloud compass
--help` lists the rest: `show`, `disable`, `pass`, `job`, `missions`, and
`findings show|accept|dismiss`. The full schema and the Python API are in
`cayu guide docs/evals`.

To make an Agent ready for improvement missions, and for who decides its
objectives, run `cayu guide improvable-agents`.

## Compare and automate

Captured, fresh simple, and scenario results share the same result, baseline,
report, and comparison contracts. Download JSON/HTML from the Developer dashboard, or from a
terminal with `cayu eval runs report`, and use the files:

```console
cayu eval runs report RUN_ID --json-output result.eval-result.json --html-output report.html
cayu eval report result.eval-result.json --html --output report.html
cayu eval compare baseline.eval-result.json result.eval-result.json \
  --json --output comparison.json
```

Read incompatibility reasons instead of overriding them. Changed assertions,
scenario material, memory evidence policy, execution/judge identity, trial
policy, or pricing may make two apparently similar runs unsafe to compare.

Use `cayu guide evals-first` for the smallest author-first workflow and `cayu
guide evals-ai-quality` for rubric, reference, calibration, and judge semantics.

## Show CI results in the Developer dashboard

Opt in when running an ordinary direct, corpus, workflow or multiprocess eval:

```console
cayu eval run --output result.json \
  --report-to https://dashboard.example/api \
  --report-target YOUR_REGISTERED_TARGET_KEY --report-file report.json
```

Use a dedicated reporting credential in `CAYU_EVAL_REPORT_TOKEN`. The server’s
`CAYU_EVAL_REPORTERS` digest grants bind it to a stable publisher and explicit
targets; operator credentials cannot publish reports. Remote URLs require HTTPS.
For a local server, explicitly enable `--report-allow-loopback-http`.

Reported series show the publisher and submitted branch, tested commit and PR.
They are read-only external evidence: an unknown declared suite revision stays
unknown, and reported runs cannot become native baselines or comparisons.
`--report-associate-corpus` only accepts an exactly matching already-stored corpus.
Benchmark campaign reporting is rejected before execution.

The normal result remains available when reporting fails; the command exits 2.
Retain the credential-free `report.json` as a CI artifact, then use
`cayu eval publish report.json` to retry the exact publication without rerunning
the workload. GitHub metadata defaults come from environment/event fields; use
`--report-commit` when checkout tests a different SHA from `GITHUB_SHA`.
See `cayu guide docs/recipes/ci-eval-reporting` for grants, metadata overrides, rotation
and the artifact-retention workflow.
