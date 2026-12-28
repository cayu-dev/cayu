# Runtime-Native Evals

Cayu evals are designed to test agent behavior through the Cayu runtime, not
only final model text.

The goal is two-part:

- provide stable abstractions so applications can bring their own eval stack
- provide a simple local/CI default for teams that want something built in

The built-in runner evaluates normal `CayuApp.run(...)` sessions and then
asserts over the durable runtime state Cayu already owns: sessions, events,
transcripts, tool calls, usage, workspaces, and artifacts.

Acceptance fixtures and reference campaigns load only when their supported
`cayu.evals` exports or implementation entry points are requested. Importing a
core contract such as `cayu.events.Event` does not initialize these optional
features; their public imports remain available from the installed wheel.

Ordinary and scenario trials share the scheduler that owns recovered slots,
per-run concurrency, shared capacity, ordered aggregation, and checkpoint
publication. Scenario drivers retain their stimulus/recovery state machine and
reconcile terminal progress before returning for publication. A completed trial
keeps its capacity slot through checkpoint contention retries, using the worker's
poll interval clamped to 0.05–1 seconds and the same retry/write diagnostics.
Ordinary sequential execution preserves direct exception/cancellation behavior;
scenarios retain their TaskGroup exception behavior even at concurrency one.

## Start with the workflow you need

For packaged suites with exact cohorts, native durable launch, bounded recovery,
selective retry, inspection/export, comparison, and saved-output rescoring, use
the [benchmark campaign command path](benchmark-campaigns.md).

The installed package includes three focused, version-matched guides:

- `cayu guide evals-first` creates a Developer dashboard suite, runs it, approves a
  baseline, and compares the next result.
- `cayu guide evals-ai-quality` adds bounded AI-judge authority, a rubric,
  reference truth, and calibration.
- `cayu guide evals-production` promotes retained sessions and covers
  multi-stage scenarios, tools, process behavior, and memory evaluation.

These are the onboarding paths. The rest of this document is the complete SDK,
schema, HTTP, storage, embedding, and operational reference.

## Minimal Example

### Spacing case starts from the CLI

`cayu eval run --stagger-seconds N` sets a minimum interval in **seconds**
between concrete case-trial admissions. The default is `0` (no pacing).
Values must be finite and nonnegative. For example, two minutes is
`--stagger-seconds 120`:

```bash
cayu eval run --max-concurrency 15 --processes 15 --stagger-seconds 30 \
  --output results.json
```

The first eligible trial starts immediately. Initial and replacement trials
share one launch-wide clock, including across process workers. Capacity must
be available before admission; missed intervals never accumulate into a burst.
Queue waiting does not consume a per-case timeout. Cancellation and existing
overall deadlines still stop admission, without extending those deadlines.
This experimental control paces trial starts, not provider requests, and does
not establish the cause of provider failures.

Direct JSON reports record a summary in `metadata.cayu_launch_scheduling`:
`stagger_seconds`, `admission_count`, `first_admitted_at`, `last_admitted_at` and
`minimum_interval_seconds`, the shortest measured time between two starts. Its size
does not grow with the trials; each trial's `started_at` says when it began. Corpus
execution JSON reports record `launch_scheduling` (included in the result's content
revision), with `stagger_seconds` and an `admissions` array with case ID,
trial number, UTC `admitted_at`, and host `monotonic_seconds`. Process directories
also retain the interval in `launch.json` and incremental `admissions-N.json`
worker evidence, including when a launch is interrupted. Monotonic timestamps
are comparable within a launch on one host, not between hosts or reboots.

### How many trials one process runs well

`max_concurrency` (`--max-concurrency`, a suite's trial policy, or a durable
run's `max_concurrency`) is how many trials run at once in one process. Their
model calls and commands overlap, but the runtime's own work between them
(preparing requests, recording tool results and evidence, store writes,
environment setup) runs on that process's one CPU core, shared by every trial.
On a review service that ran all its sessions in one process, the runtime's
own time per step went from about 1.2 s with one session running to about 7 s
with eight or more; see [one process is one CPU
core](project-workers.md#one-process-is-one-cpu-core). So past about four
concurrent trials in one process, a higher `max_concurrency` makes each trial
slower, and latency or timeout assertions can fail for reasons that have
nothing to do with the candidate.

To run more trials at once, run them in more processes:

- `cayu eval run --processes N` for a direct or workflow suite (below).
- For durable runs that `cayu serve` admits, an eval worker (`[tool.cayu.evals]
  worker`, see [server-attached durable
  execution](#server-attached-durable-execution)) started with `cayu worker
  NAME --processes N` spreads a run's trials across its processes, and across
  any other worker with the run's target registered, up to the run's
  `max_concurrency` in total; see [spread a run's trials across worker
  processes](#spread-a-runs-trials-across-worker-processes) for the runs that
  stay in one process.

Every process must use the same durable store. SQLite allows one writer at a
time, so sustained writes from several processes want PostgreSQL.

While trials run, the eval watches its process's event-loop lag. When the loop
stays a quarter of a second late or more for four samples in a row while
trials are running, it logs a warning from the `cayu.observability.event_loop_lag`
logger, at most once a minute per process, with the lag and the number of
running trials. See [watch for saturation](project-workers.md#watch-for-saturation).

### Multiple CPU cores from the CLI

For a project with a configured native `EvalPlan` factory:

```bash
cayu eval run --processes 32 --max-concurrency 100 \
  --process-directory .cayu/evals/campaign-001 --output results.json
```

Process mode constructs the target independently in fresh Python processes.
`--max-concurrency` is the total trial limit, divided across processes; it is
not multiplied by `--processes`. At most `min(processes, max_concurrency)`
workers start. Each available worker slot claims the next unstarted case from a
launch-wide durable queue. A long case does not strand unstarted cases behind
that worker; other available slots continue taking work. Provider limits and
shared storage contention can still limit throughput.

New process launches use version 3 receipts. `claims.json` records each case as
`queued`, `claimed`, `dispatching`, or `completed`, together with its exact worker
and slot. Completed claims reference immutable, hash-checked per-case result
files. `cayu eval status` and `export` inspect those results even if a worker dies
before publishing its aggregate. A queued case has no worker yet. Claimed or
dispatching work is never automatically reassigned after a crash or observation
timeout; completion is not inferred from silence. Existing version 1 and 2
receipts retain their fixed-assignment interpretation.

Before dispatch, every worker must agree on the complete suite, requests,
assertions, application manifest, execution profiles, and workflow target
identity. Factories must produce consistent definitions across processes.
Custom assertions require an explicit `assertion_revision`; built-in assertions
without a revision must have JSON-representable state. Workflow targets require
`per_trial` instance scope. This initial mode supports direct agent and workflow
suites on POSIX; corpus execution and Windows are unsupported. Ordinary
single-process SDK and CLI behavior is unchanged.

The process directory must be new. It retains private admission records, worker
logs, and native child results; report output belongs outside that directory.
If omitted, a fresh directory is created under `.cayu/evals/process-runs/`.
Successful aggregation preserves case order and trial evidence and includes
worker PIDs, child run IDs, assignments, and a plan fingerprint under
`metadata.cayu_process_execution`. Missing or inconsistent worker results fail
the command instead of producing a partial successful report.

Worker failure or interruption stops siblings and marks the campaign incomplete.
There is no automatic restart or replay: effects may already have occurred, and
an interrupted worker may not have published its native result yet. Retain the
directory and application stores for investigation. Admission waits at most
120 seconds and shutdown allows 30 seconds of cooperative cleanup before forced
termination. This is process supervision, not a sandbox or crash-resumable eval
queue. For general claimed work, see [project workers](project-workers.md).

### Inspect a process run

Use the process directory from the launch command. Inspection does not import
the evaluation target or dispatch work:

```bash
cayu eval status .cayu/evals/campaign-001 --sessions
cayu eval failures .cayu/evals/campaign-001 --case case-17 --json
cayu eval export .cayu/evals/campaign-001 --output campaign-001.zip
```

`status` reports admission, worker assignments, recorded case results, and
provisional per-trial progress. New launches retain the supervisor PID, start
time, Python version, and Runtime build provenance, and print the launch ID
and process directory to stderr before dispatch. `--sessions` also reads
the exact trial root and a bounded descendant set through `SessionStore` APIs;
it shows agent/stage sessions, event activity, pending actions, and recent
diagnostics. It is enabled by default for `failures`, and can be disabled with
`--no-sessions`. `--max-sessions` (default 100) and `--max-diagnostics` (default
20) bound the whole command's session/diagnostic output. `--case` selects one
admitted case for detailed inspection. Counts always describe the whole run.

The process phases are `preparing`, `admitted`, `completed`, and `incomplete`.
`admitted` means the dispatch barrier was recorded; it does **not** claim that
the supervisor is still alive. Inspection never treats a PID on another host,
a persisted `running` session, or an old heartbeat as live ownership. Session
activity is classified separately as recent, stale, terminal, or clock-skewed.
Completion is accepted only when the terminal marker and every worker result
match the launch, exact assignments, suite, metadata, and trial policy. A worker
publishes its result after its whole assigned batch finishes, so result-file
count is not completed-case count. A finished trial observation is provisional
until that worker's final identity check and result publication succeed.
Progress error messages and interruption exception types remain available as
`observed_error` and `observed_exception_type`, labeled provisional in table
output. They do not establish an admitted result. Inspection output cannot
overwrite a linked SQLite database, its sidecars, or a native receipt, including
through a symbolic link or hard link. This protection also applies with
`--no-sessions` and when selecting a different case.

`failures` distinguishes scored case failures and evaluator errors from tool
errors and provider retries that may be recoverable. Event diagnostics include
case/session identity, durable sequence, event/tool identity, an error code,
and a bounded message; they do not copy tool arguments or whole event payloads.
Missing, oversized, unsupported, and truncated evidence is reported as a
limitation. A manual-settlement observation is diagnostic information, not
authorization to retry, release ownership, or repair the session.

New process workers automatically record local SQLite session locators when
they observe the exact built-in store. In-memory and other stores have no
automatic portable locator. Applications with another backend can use the
backend-neutral `inspect_eval_sessions(store, root_session_id)` API directly.
The CLI opens recorded SQLite sources in read-only validation mode, without
creating missing databases or migrating a schema. Live store reads and receipt
reads are independent observations, not one global transactional snapshot.

Older launch directories remain inspectable, with unknown progress explicitly
reported. An operator who already has exact session identities can supply a
binding file with `--session-evidence FILE --sessions`:

```json
{
  "schema_version": 1,
  "launch_id": "the-launch-id-from-launch.json",
  "cases": [
    {
      "case_id": "case-17",
      "session_id": "the-exact-trial-root",
      "sqlite_path": "/absolute/path/to/sessions.sqlite3"
    }
  ]
}
```

The binding must match the launch and admitted case set, and cannot override
a conflicting recorded locator. Its association is marked as operator-supplied;
an old launch without a recorded locator cannot independently prove that mapping.
Cayu does not guess application directory
layouts or search unrelated stores for matching names.

`export` creates a new private ZIP containing the exact validated admission,
progress, terminal, and worker-result bytes, an `inspection.json` observation,
and an `export.json` manifest with byte counts and SHA-256 hashes. Incomplete
runs can be exported without being promoted to completed results. Only known
receipt names are included: logs, pending writes, session databases,
credentials, and application attachments are not swept into the archive.
Preserve application stores separately when full trajectories are needed.
Exports reject symlink receipts and refuse to overwrite an existing destination.
Receipt reads are bounded to 64 MiB per file and 256 MiB total, with at most
256 workers and 10,000 admitted cases.

The corresponding public SDK entry points are `inspect_process_eval_run`,
`inspect_eval_sessions`, and `export_process_eval_run`, returning versioned
`EvalProcessInspectionV1` and `EvalSessionInspectionV1` observations. Existing
`cayu session show`, `events`, `tools`, and `transcript` commands provide deeper
inspection of a returned session ID. VM provisioning, cloud shutdown policies,
benchmark case selection, and application-specific qualification remain outside
the process runner. Stop a foreground evaluation through its owning process;
starting `cayu eval run` again creates a new launch and never resumes the old one.

### Single-process SDK example

```python
from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals import EXTERNAL_CONTAINER_RESET_CONTRACT_REVISION, EXTERNAL_CONTAINER_RUNNER_REVISION, EvalCase, EvalSuite, FinalOutputContains, ScriptedModelProvider, SessionCompleted, run_eval_suite
from cayu.providers import ModelStreamEvent


async def main():
    app = CayuApp(enable_logging=False)
    app.register_provider(
        ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("done"),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="agent", model="fake-model"))

    suite = EvalSuite(
        id="basic",
        cases=[
            EvalCase(
                id="says-done",
                request=RunRequest(
                    agent_name="agent",
                    messages=[Message.text("user", "say done")],
                    max_steps=1,
                ),
                assertions=[
                    SessionCompleted(),
                    FinalOutputContains("done"),
                ],
            )
        ],
    )

    result = await run_eval_suite(app, suite)
    assert result.status == "passed"
```

### What the model actually sees

A scripted test inspects `ModelRequest` objects that still carry each tool
result's `structured` data, but bundled providers send only its `content` (plus
file attachments). `model_facing_text(request)` renders a request as the model
can read it, one line per text part, tool call and tool result `content`;
`model_facing_tool_result(result)` returns just the readable text of one
result. Assert on these so a tool that hides its findings in `structured`
fails the test instead of the live model:

```python
from cayu.evals import model_facing_text

seen = model_facing_text(provider.requests[1])
assert "tool audit_csv: 3 blank rows in data.csv" in seen
assert "blank_rows" not in seen  # a custom tool's structured data never reaches the model
```

## CLI

`cayu eval run [module:attribute]` loads a Python target. The target should
return one of:

- `EvalPlan(app=app, suite=suite)`
- `EvalPlan(corpus_target=CorpusTarget(...))`
- `EvalPlan(workflow_target=WorkflowEvalTarget(...), suite=suite)` for a direct suite
- `EvalPlan(workflow_target=WorkflowEvalTarget(...))` with `--corpus`
- `(app, suite)`
- an object or dict with `app` and `suite`, `corpus_target`, or `workflow_target`

Projects can declare one default alongside their application factory:

```toml
[tool.cayu]
factory = "app:build_app"
eval_target = "evals.assistant:build_eval"
```

Running `cayu eval run` without a target searches upward for the nearest Cayu
project, changes to that project root, and resolves `eval_target` with the root
first on Python's import path. Relative stores, fixtures, and output paths
therefore resolve consistently when the command starts in a nested directory.
The original working directory, import path, and project modules are restored
when the command finishes.

An explicit target overrides project configuration and retains the caller's
current directory as its root. Use this form for additional suites or for evals
outside a configured Cayu project. Targets may be synchronous or awaitable; the
application `factory` is not used as an eval target because it does not identify
an `EvalSuite`.

This CLI target is hermetic test-program authority. `[tool.cayu].eval_target` builds the
app, fixtures, request base, and suites selected by `cayu eval run`; it is not the target
shown in the Developer dashboard. Developer dashboard trials instead use the current target published
by the running server, including that mounted app's current provider, tools, environment,
approval policy, and runtime policy.

Example:

```bash
cayu eval run --output results.json
cayu eval run evals.reviewer:build_eval --output reviewer-results.json
cayu eval report results.json --format html --output eval-report.html
cayu eval compare baseline.json results.json --output comparison.json
```

A suite in the project's own code can run each case several times; see [Several
trials per case](#several-trials-per-case).

Portable corpora use the same target discovery but must select corpus mode:

```bash
cayu eval validate evals.json
cayu eval validate evals.json evals.assistant:build_eval
cayu eval inspect evals.json --json
cayu eval merge combined.json team-a.json team-b.json
cayu eval run --corpus combined.json --suite refund-regressions \
  --output refund-results.json --html-output refund-results.html
```

`validate` checks the corpus alone without loading application code. With a
target in the same `module:attribute` form as `eval run`, it also compiles every
runnable suite against that target's `CorpusTarget` or `WorkflowEvalTarget`, so
an unknown model-judge or application-evaluator key, a mismatched target key or
evidence policy, or a target limit violation fails before any run.

`--suite` is optional only when the corpus contains exactly one suite. Corpus
trial counts and timeouts come from the content-addressed corpus contract and
cannot be replaced by command-line flags. `merge` includes an existing
destination as its first input, deduplicates equal content, rejects a same-ID
revision conflict by default, validates the complete result, and atomically
replaces the destination. `--replace-conflicts` deliberately selects the last
conflicting definition in command-line order.

In a fresh checkout of a project made by `cayu new` with automatic memory, such
as a CI job, there is no memory evidence key: `CAYU_MEMORY_EVIDENCE_KEY` is unset
and `data/memory-evidence.key` is git-ignored. When the run's store holds no
sessions yet either (no `CAYU_DATABASE_URL`, and `data/cayu.db` is missing or,
like the one `cayu check` creates, empty), `cayu eval run` lends a throwaway key
for that run, including its `--processes` workers, and says so. When the store
holds sessions or is external it refuses with
`MEMORY_EVIDENCE_KEY_REQUIRED` and exit 2, because evidence written with a
throwaway key couldn't be verified later. See
`cayu guide diagnostics#memory-evidence-key-required`.

For opt-in dashboard publication, scoped CI credentials, saved exact retries and
GitHub metadata, see [CI eval reporting](recipes/ci-eval-reporting.md). Reporting
failure preserves completed result output and returns exit 2.

`eval run` and `eval compare` have stable CI exits: `0` means the selected suite
passed, or a compatible comparison found no regression; `1` means execution
completed and produced a failed result or a compatible regression; `2` means
the command could not make a conclusive pass/fail decision. Exit `2` covers
invalid corpus or result input, unavailable/error/skipped evidence, incomparable
contracts, target/configuration errors, and execution errors. When `eval compare`
exits `2` it says why on standard error, one reason per case or run that neither passed
nor failed, with that result's own reason. A direct-suite comparison also keeps them as
`inconclusive_reasons` and still reports what it could compare: `comparable_cases`
(cases that passed or failed in both runs), `regressions` and `improvements` (each also
on its case), and each case's `baseline_reason` and `current_reason`. Direct-suite runs
use the same `0`/`1`/`2` status mapping. A direct-suite report shows the run's cost and a
comparison shows both costs and their difference, each marked observed or unavailable; see
[Run cost](#run-cost). `eval report` and `eval compare`
auto-detect direct `EvalRun`, captured `CapturedEvaluationResultV1`, and fresh
`CorpusExecutionResult` documents. Captured and fresh published results can be
compared with each other through the same compatibility projection and stable
exit contract. These commands operate only on the supplied paths and do not
perform project discovery.

### Several trials per case

A model's answers vary, so one trial says little about a case. A plan with its own
suite, for an application or a workflow target, declares its trials:

```python
return EvalPlan(
    app=app,
    suite=suite,
    trial_policy=EvalSuiteTrialPolicyV1.create(
        trial_count=5, minimum_passed_trials=4, max_concurrency=2
    ),
)
```

`minimum_passed_trials` defaults to every trial. A plan without a policy runs one
trial per case. `cayu eval run` can replace each setting for one run:

```bash
cayu eval run --trials 10 --minimum-passed-trials 8 --max-concurrency 4
```

The command line wins over the plan, and the plan over the defaults:

| Options | Trials per case | Trials that must pass |
| --- | --- | --- |
| none | the plan's, or 1 | the plan's, or 1 |
| `--trials N` | N | the plan's minimum if N is the plan's own count, otherwise all N |
| `--minimum-passed-trials M` | the plan's, or 1 | M |
| both | N | M |

A plan's minimum holds only for the count it was chosen for: `--trials 5` on a plan
that asks for 2 of 3 needs 5 of 5, never 2 of 5. A minimum above the trial count is
refused with exit `2` before any trial starts. `--max-concurrency` replaces the
policy's `max_concurrency`; without it the command uses the plan's, or 1 for a plan
without a policy. `run_eval_plan(...)` takes the same three settings as `trials`,
`minimum_passed_trials` and `max_concurrency`.

The trials multiply the model calls: a suite of 20 cases with 5 trials runs 100
trials, and a workflow trial can start several sessions. The options set no total.
`--case-timeout-seconds` and a `MaxEstimatedCost` assertion each apply to one trial.

- An application plan applies the case request's `limits` and `max_steps` to each trial.
  Its causal budget covers one trial, or all of a case's trials together when the request
  sets `causal_budget_id` or `session_id`. The application's own budgets count every
  trial.
- A workflow target receives the case's messages, not its limits. Set limits on the
  workflow's own steps, or in the run defaults of the application each trial builds,
  which is the place for `agent_run_eval_target`. A budget kept in an application's own
  stores counts only the trials that share those stores.
  `agent_run_eval_target` also takes limits per trial, on the request its `build_request`
  returns.

`--max-concurrency` and `--stagger-seconds` count trials, not cases, and the run's cost
adds up every trial. A scripted provider with a fixed list of responses runs out on
the second trial; give it a `response_factory`.

A case passes when enough trials pass. A trial that errors or lacks evidence makes the
case an error or unavailable, however many others passed. The report keeps every trial:

- the HTML report's **Trials** column reads `3 of 5 passed, 3 required`;
- the command prints the same line per case on standard error;
- in JSON, each case has its `trial_policy` and `trials`, with a `status` per trial, and
  each of the case's `assertions` counts its own passes in `metadata.pass_count`.

Results of different trial counts or minimums are different measurements.
`cayu eval compare` names such a case in `incomparable_cases` and exits `2`. A different
`max_concurrency` alone does not prevent a comparison.

The command checks that `--output` and `--html-output` can be written before the first
trial, and creates their directory when it is missing. If a file still can't be written
afterwards, the JSON result goes to standard output, the rest is written, standard error
says what is missing, and the exit is `2`.

A corpus and a benchmark package declare their own trials. A plan without a suite of its
own can't set `trial_policy`, and `--trials` and `--minimum-passed-trials` are refused
with `--corpus`. With `--package` they replace the package's settings, where `--trials`
alone keeps the package's minimum. Process execution (`--processes`) runs each case once
and refuses both options and a plan that asks for more trials; use `--max-concurrency` in
one process. Its concurrency comes from the command line, never from the plan.

To run a corpus suite against a deployed Agent instead, use `cayu cloud eval run
--application NAME --corpus FILE --suite ID`: by default it runs isolated, against one of the
Agent's Releases in allocations of their own, and returns a receipt; with `--on live` it runs on
the Agent's own worker in its current release, and its `--output` report is a file `eval report`
and `eval compare` read. An isolated run gets an eval environment of its own: where the
installation offers one, a PostgreSQL database per allocation, set up by the Release's seed
(`[tool.cayu.eval_environment]`), and the Agent's eval-only values (`cayu cloud env set
--scope eval`); `cayu cloud eval environment show` lists what a run would get. See
[Running an Agent's evals](cayu-cloud.md#running-an-agents-evals).

The Developer dashboard's suite and run pages, **Add to evals** and **Approve as baseline**
have CLI forms that call the same server API, on the project's running server or a Cloud
Agent; see [Curating evals from the CLI](#curating-evals-from-the-cli).

### Improvement objectives and evals

An improvement loop proposes changes to an agent, runs evals on each candidate,
and keeps the changes that make it better. A project tells any such loop what
"better" means, which evals to run, and which files only the evaluator may read
in `[tool.cayu.improvement]`, next to `eval_target`:

```toml
[tool.cayu]
eval_target = "evals.assistant:build_eval"

[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.improvement:build_eval"]
corpora = ["evals/improvement.json"]
benchmark_packages = ["benchmarks/refunds"]
evaluator_only_paths = ["evals/reference", "evals/expected_states"]
```

All paths are normalized project-relative POSIX paths, and no list may repeat a
path, ignoring case and Unicode normalization. `objectives` names the
objectives file. `eval_targets` use the `module:attribute` form of `eval_target`,
`corpora` are portable corpus files (schema version 6, suites referenced by
`suite_id`), and `benchmark_packages` are package directories or manifest files.
At least one of these three is required. `evaluator_only_paths` hold material a
candidate must never see, such as reference answers and expected states, in
addition to the suites and reference assertions a benchmark package already keeps
on the evaluator side. Declared corpora and eval target modules are protected from
edits but not hidden: they are development evals a candidate may read. Cases that
must stay unseen belong in `evaluator_only_paths`, a benchmark package, or the
evaluator's own sealed cohorts.

Two optional tables, keyed by one of the declared `eval_targets`, keep the
grading and the sealed cases of that target out of a candidate's reach:

```toml
[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.questions:build_eval"]
evaluator_only_paths = ["evals/private"]

[tool.cayu.improvement.host_scorers."evals.questions:build_eval"]
entry_point = "evals.answer_scorer:build_scorer"
withheld = ["evals/private/answers.json", "evals/private/held-out.toml"]

[tool.cayu.improvement.held_out."evals.questions:build_eval"]
split = "evals/private/held-out.toml"
```

- `host_scorers` names, per eval target, a scorer that decides every case of that
  target in the evaluator's own process, outside the process of the agent being
  evaluated, from what the agent's run recorded, so a candidate never grades
  itself. `entry_point` uses the `module:attribute` form and names a callable that
  returns, per case ID, the `cayu.evals` assertions for that case. Its module is
  protected like an eval target's. `withheld` lists the files it reads that the
  evaluated agent must not, such as reference answers.
- `held_out` names, per eval target, the file (`split`) listing the target's
  sealed cases; every other case is a development case. An improvement run
  searches on development cases and accepts a change only on the sealed ones. The
  Runtime checks the path, not the file's contents.

Each key must be one of `eval_targets`, and every `withheld` file and `split`
must lie under one of `evaluator_only_paths`, since those are the paths kept from
a candidate. Unknown keys in an entry are rejected. Neither table is required;
an empty one is left out of the serialized table, so it does not change the
declaration fingerprint.

The objectives live in their own file rather than in `pyproject.toml`, so they are
easy to keep outside every candidate's mutable paths. The file is TOML with a
schema defined by `ProjectObjectivesV1`:

```toml
schema_version = 1
sampled_review_rate_bps = 500        # 5% of autonomously granted decisions

[[correctness_floor]]                # must not regress
suite_id = "refund-regressions"
metrics = ["status", "score", "reliability"]

[[mandatory_controls]]               # a person must approve this gate
tool_name = "issue_refund"
approval_gate = "refund-over-limit"

[[mandatory_controls]]
tool_name = "close_account"          # no approval_gate: every gate on the tool

[targets]                            # goals per verified completion
cost_per_verified_completion = { amount = "0.25", currency = "USD" }
seconds_per_verified_completion = 90
human_attention_requests_per_verified_completion = "0.2"

[mutable_surfaces]                   # everything else stays fixed
body_paths = ["prompts"]
execution_profile = true
model_per_step = true

[approval_rules]                     # schema version 1 accepts only "person"
body_paths = "person"
execution_profile = "person"
model_per_step = "person"
autonomy_grant = "person"
```

- `correctness_floor` (required, at least one entry) names each suite once by its
  portable suite ID. `metrics` are the regression dimensions `cayu eval compare`
  reports (`status`, `score`, `reliability`); the default is all three.
- `mandatory_controls` entries are an exact registered tool name and an optional
  approval gate identifier. An entry without `approval_gate` covers every gate on
  that tool, so a gate-specific entry for the same tool is rejected as redundant.
  Declaring a control doesn't make a tool ask for approval; its tool policy does. A
  project made with `--with remembered-approvals` also gives these entries to its grant
  policy, which then refuses to let a remembered approval stand in. `cayu check` warns
  when a tool listed without `approval_gate` can run without a person, and when no call
  asks at a listed gate. It can't verify a policy with code of its own, and
  `cayu objectives validate` checks no tool policy.
- `targets` are optional goals, not limits. Cost is a canonical decimal amount and
  currency, time is whole seconds, and human attention counts human-attention
  requests (approvals and questions) per verified completion.
- `mutable_surfaces` requests a file scope. The `execution_profile` and
  `model_per_step` switches are independent and default to false.
- `approval_rules` says who approves each kind of change. Schema version 1 requires
  a person for all of them, which is also the default.
- `sampled_review_rate_bps` (required) is the share of autonomously granted
  decisions a person still reviews, as an integer from 0 to 10000 basis points,
  so the document never holds a float.

### Requesting an editing scope

Omitting both `scope` and `body_paths` requests the whole implementation,
including new modules. The same applies to an empty path list or an omitted
`mutable_surfaces` table. List one or more paths to restrict editing to those
roots. The owner can also state the scope and reserve files or directories.

```toml
[mutable_surfaces]
scope = "whole_agent"
protected_paths = ["policy/approved.txt"]
```

For a smaller scope use `scope = "restricted"` and list one or more existing
files or directories in `body_paths`. Omit `body_paths` for `whole_agent`.
Restricted with no `body_paths`, or an empty list, permits no file edits.
Without `scope`, an empty list and an omitted one both request the whole
implementation, so state `scope` to say that no file may change.
Both scopes accept `protected_paths`. Exclusions must exist. They take
precedence even inside an editable directory. Replacing a parent of an
excluded file is also forbidden. Module names reserved by the evaluator
include every source, bytecode and native extension suffix supported by
the inspecting interpreter, for modules and package initializers. Python
cache directories (`__pycache__`) are local state at any depth.

A plain list of body paths cannot overlap a protected path. Use
`protected_paths` to reserve a file inside a listed directory. Check the
requested scope before a new mission. Existing missions keep their sealed
permissions. Use a fresh mission for a changed declaration.

Run `cayu objectives validate --json` to inspect `editing_scope` before
launch. After validation, `declaration.allows_body_path(path)` checks a
project-relative filename against the declaration. Neither grants access.
The host must check the actual checkout and proposed changes and seal evaluator
inputs and operator exclusions. If a tool always asks a person for approval,
list it under `[[mandatory_controls]]`. You can keep `scope = "whole_agent"`.
A mission that proposes changing when a tool asks for approval must declare
the change. The host verifies it against the current policy, and a person
decides on it separately. File scope grants no access to credentials, spend
or production.

A host that sealed the lists can ask the same question later, in another process
and without the project. `editing_scope_allows_path` takes plain data and reads
no files:

```python
from cayu.evals import editing_scope_allows_path, load_project_improvement

declaration = load_project_improvement(".")
surface = declaration.objectives.mutable_surfaces
sealed = {
    "scope": surface.scope,
    "body_paths": list(surface.body_paths),
    "protected_paths": list(declaration.protected_paths),
}
# Later, from the stored record alone:
allowed = editing_scope_allows_path("prompts/system.md", **sealed)
```

`allows_body_path` calls this function, so both give one answer. A candidate path
that is malformed (absolute, with `..`, a backslash, a colon or a trailing slash)
is refused. Lists that cannot have come from a declaration raise `ValueError`: an
unknown scope, a malformed path in either list, or `whole_agent` with body paths
or without protected paths.

Both also refuse a file that Python could import in place of a protected module.
They compare names alone, for every platform and Python version. For a protected
`agent/policy.py` they refuse:

- another file for the same module: `agent/policy/__init__.py`, `agent/policy.pyc`,
  `agent/__pycache__/policy.*.pyc`, and extension modules with any tag, such as
  `agent/policy.so`, `agent/policy.abi3.so` or `agent/policy.pyd`;
- a file `agent/policy` without a suffix, which could be a link to a package;
- a file that hides the folder: `agent.py`, or an extension module `agent.so`;
- the same names under the other import root. The project root and `src/` count
  as one, so `src/agent/policy.py` and `src/agent/__init__.py` are refused too.

A protected folder counts as a package, since a list of paths cannot say that it
holds only data. With `policy/` protected, Python files in `src/policy/` and
the module `policy.py` are refused. Protect the data files by name to
keep such modules editable. Protected files that Python does not import, such as
`policy/approved.txt`, reserve only themselves.

The folder `src/` is itself an import root. With `src` protected, every file outside
it that Python could import is refused, in subfolders too, because the list does not
say which modules `src/` holds. Files that Python does not import stay editable. To
keep Python files outside `src/` editable, protect the modules in `src/` by name
(`src/policy.py`, `src/rules`) instead of the whole folder.

The check does not refuse `agent/__init__.py`, which runs before `agent/policy.py`
but does not replace it. The declaration protects the initializers of eval targets,
and an explicit scope those of host scorers. List any other initializer
that must not change. Other modules under `agent/policy/` are allowed, because a
folder without an initializer never wins over `agent/policy.py`. A host that adds
import roots other than the project root and `src/` must protect the module names
under them as well. `cayu objectives validate` reports a body path that overlaps
a protected path, not one refused only for its module name.

`project_objectives_fingerprint(objectives)` returns the `sha256:` content
revision of the validated document in canonical JSON, the same content
addressing corpora and benchmark packages use. Defaults are included, and
comments, formatting, key order and entry order do not change it.
`project_improvement_fingerprint(config, objectives)` identifies the whole
declaration: the `[tool.cayu.improvement]` table plus the objectives fingerprint,
so changing which evals are declared or which paths stay evaluator-only changes
it even when the objectives file does not. Entry order does not change it either.
Missions and receipts cite the declaration fingerprint to record which evals and
objectives they used; the content of each corpus and benchmark package is
identified by its own revision.

Each part is usable on its own and exported from `cayu.evals`:

- `ProjectObjectivesV1` and its entry models, `project_objectives_from_toml(text)`
  and `load_project_objectives(path)` parse and validate one objectives file;
- `project_objectives_fingerprint(objectives)` computes its identity, and
  `project_improvement_fingerprint(config, objectives)` the identity of the whole
  declaration;
- `ProjectImprovementConfigV1` validates a `[tool.cayu.improvement]` table;
- `HostScorerV1` and `HeldOutSplitV1` validate one entry of its `host_scorers` and
  `held_out` tables;
- `load_project_improvement(root)` reads `root/pyproject.toml` only, and
  `discover_project_improvement(start)` searches upward the way `cayu eval run`
  does, stopping at the nearest `pyproject.toml` whose `[tool.cayu]` declares
  `factory`, `eval_target` or `improvement`, and returns `None` when that project
  declares no improvement table. Both return a `ProjectImprovementDeclaration` with
  the config, objectives, `objectives_fingerprint`, `declaration_fingerprint`, and
  `protected_paths`: `pyproject.toml`,
  the objectives and optional metrics files, declared corpora, benchmark package
  directories and evaluator-only paths. Each eval target and scorer also
  protects its module file and the `__init__.py` of every enclosing package.
  Python's path-based finder locates the module without running code. It searches the
  project root first as `cayu eval run` does, then `src/`, then the interpreter's
  import path;
- `validate_project_improvement(declaration)` checks the declaration against the
  checkout and returns every problem it finds.

The validator loads every corpus and benchmark package, requires evaluator-only
and body paths to exist and each eval target's files to be inside the project,
applies the declared editing scope (ignoring letter case, Unicode
normalization and trailing dots and spaces), rejects symbolic links, special
files and files with multiple hard links in either tree, and requires each correctness-floor
suite to appear in a declared corpus or package.
It also requires withheld files to exist, each held-out split to be a file, and
each host scorer's module to be found inside the project, as for eval targets.
It never imports project code, so when `eval_targets` are declared, floor suites
missing from the static evals are assumed to come from those targets. Project
paths may not contain symbolic links or leave the project.

Explicit scopes reserve repository administration and local state
(`.git`, `.github`, `.venv`, `venv`, `.tox`, `.nox`, `.cayu`, `.env`, `node_modules`). Local installations
stay outside the candidate tree even under a nested web project. They must
never be supplied to the evaluator. Explicit scopes also protect project-local
Python sources reached through static imports from host scorers. The
declaration lists these files in `evaluator_dependency_paths`. Use ordinary
imports and declare data files separately. Static inspection cannot prove
what arbitrary code loads. Run scoring with the sealed files and trusted
dependencies in an isolated import environment, outside the candidate tree.
Refuse launch when these boundaries cannot be verified.

```bash
cayu objectives validate              # search upward from the working directory
cayu objectives validate path/to/agent --json
```

The command prints both fingerprints and exits `0` when the declaration is valid,
and lists the problems and exits `2` otherwise. By default the report goes to
the terminal. Both `cayu objectives validate` and `cayu metrics list` write
an `--output` file only when they can identify every input. Even a declaration
with schema errors can replace an old report if all its pointers are clear.
When validation inspects the whole Agent, it preserves existing files in the
project. Choose a new report filename or write outside the project.

If a file cannot be read and parsed in full or a pointer cannot be checked,
writing a report could replace an input. The command leaves the destination
untouched, prints the report and the reason on the terminal and exits `2`.
In JSON the reason appears in `error.message`. Fix the declaration or run
again without `--output`.

When the guard refuses an `--output` write (for unreadable inputs, a protected
path, multiple hard links, or an uninspectable destination), the command exits
`2` without opening the destination, so any older file there is left unchanged
and is not from this run. When the command can inspect that path and sees an
older file there, the refusal notes that it was left unchanged and is not from
this run; if the path cannot be inspected, that extra note is omitted. Exit
status `2` alone does not distinguish a refused write from a written report
with schema errors, so check the refusal line (or `error.message` in JSON) or
write to a fresh path.

Use UTF-8 TOML without a byte order mark. The commands read each
`pyproject.toml` in full. The 1 MiB limit applies only to the objectives
file and the optional metrics file. Each must be a regular file inside
the project without symbolic links. Use normalized project-relative paths
and `module:attribute` references with an ASCII identifier for each dotted
part. A wrong pointer type, a NUL in a pointer
or more than 256 entries in a pointer list or per-target table prevents
file output. The commands never infer paths from fragments of broken TOML.

An existing file with
more than one hard link (`st_nlink > 1`) is always refused, even for an
unrelated report. Another name could point inside a protected directory.
Directory link counts do not trigger this rule. Choose a separate report
file or omit `--output`.

| Input | What the report must leave alone |
| --- | --- |
| Project discovery | Every `pyproject.toml` on the upward search from the starting directory. A project file in an unrelated subdirectory is outside that search. |
| Objectives, metrics and corpora | The named files. A report alongside them is allowed. If a corpus path names a directory by mistake, the whole directory is protected. |
| Evaluator-only paths, held-out splits and withheld files | The whole evaluator-only tree and each named input in its own right, even if the enclosing directory was omitted. A split names a single file. A directory given as a withheld path protects its contents. |
| Benchmark packages | The entire package directory, including `benchmark.json` and the files the manifest names. Naming the manifest directly or leaving it missing keeps the directory protected. A manifest at the project root prevents all file output. Move the package into its own directory or omit `--output`. |
| Mutable bodies | Each named file. The validator checks directories for symbolic links, multiple hard links and special files, but does not read ordinary files in them as declaration inputs. A separate report inside a mutable directory is allowed. |
| Eval and scorer modules, including per-target keys and metric sources | Every module file and package initializer found, plus every import candidate at each step of the search described below. |

For each part of a dotted name, the commands check all locations in that
lookup, starting with the project root, `src/` and the Python search path.
A package supplies the locations for the next part. A namespace may supply
several. For a part named `check`, the guard reserves `check` itself so a file
cannot take a package directory's place. It also reserves `check.py`,
`check/__init__.py` and their equivalents for every suffix returned by
`importlib.machinery.all_suffixes()`, including bytecode and extension modules.
A failed lookup retains the files already found. If the finder cannot inspect
an intermediate package, the guard protects the subtree at that component.

For example, when `ns.check:run` comes from `src/ns/check.py`, writing a
report to `ns/check.py` could select that report on the next lookup. Use
`ns/report.json` or `reports/check.json` in an existing directory instead.
The commands do not discover neighboring `py.typed`, `.pth` or `conftest.py`
files unless another rule above covers them.

A NUL byte in `--output` prevents writing. If the destination itself
would replace or shadow an input, choose a different report path.

The guard compares names using the platform's path rules and checks resolved
paths and existing file identities. Alternate spellings on case-insensitive
or Unicode-normalizing filesystems have not been verified. The check does
not lock the filesystem against changes between the check and the write.

A declaration that cannot be loaded at all is reported on standard error. `--json` emits the whole
declaration, its fingerprints, protected paths and problems for clients outside
Python; when the declaration cannot be loaded at all it emits an `error` object
with code `OBJECTIVES_COMMAND_FAILED` and a message instead. The Runtime defines and validates this declaration but does not enforce
it: loading it runs no eval and grants or withholds no authority. Tools that
propose changes, choose cohorts or grant autonomy read it and apply it themselves.
[`examples/improvement_objectives`](../examples/improvement_objectives/) is a
complete project that declares objectives and validates.

Every run also reports `improvement_readiness` (in `--json`, an object with
`ready_for_missions` and a `missing` list): what an improvement mission on Cayu
Cloud still needs, each item with a stable `code`, the eval target it concerns,
a message and a fix. The codes are `no_improvement_declaration`,
`invalid_improvement_declaration`, `no_eval_target`, `no_host_scorer`,
`no_held_out_split` and `held_out_split_missing`. Readiness never changes the
exit status. `cayu guide improvable-agents` says how to add each item.

### Declare and inspect metrics

Use `cayu metrics list` to see what a project aims to achieve. It lists correctness,
cost, time and attention, followed by custom metrics in ID order. A missing target
appears as “no numeric target” or JSON `null`. The suite floor still applies. The
last three built-ins read the existing objectives targets per verified completion.
Attention includes mandatory requests. Neither command measures an outcome.

| Built-in ID | Unit | Direction |
| --- | --- | --- |
| `correctness` | `fraction` | maximize |
| `cost` | `money_per_verified_completion` | minimize |
| `time` | `seconds_per_verified_completion` | minimize |
| `attention` | `requests_per_verified_completion` | minimize |

```bash
cayu objectives validate path/to/agent
cayu objectives validate path/to/agent --json
cayu metrics list path/to/agent
cayu metrics list path/to/agent --json
```

Both commands search upward from the working directory when the path is omitted.
Both support `--output FILE`, exit 0 on local success and exit 2 on invalid input.
The list JSON includes the declaration fingerprint and an ordered `metrics` array.
Every row carries `id`, `direction`, `unit` and `target`. A time target is an integer.
Other numeric targets are decimal strings. Money includes `currency` when specified.
Correctness has `suite_floor = true`. Custom rows also include `display_name`,
`meaning`, `minimum_gain`, `baseline`, a `source` summary, `measurement_fingerprint`,
`objective_fingerprint` and `authority` set to `pending`. A failed list returns
an `error` object instead of a catalog. Validation shows the full declaration. For custom metrics it also lists the
`pending_host_checks`. Only a host can verify source authority, independence from
the Agent and its delegates, equivalent trial and live observation, baseline
evidence, scorer qualification and operator approval. A local readiness result
cannot certify any of these. Validation reports independent errors together,
with the field, fix and an example of the expected shape in `metric_diagnostics`.

To add a numeric correctness target or custom metrics, add this line **inside**
the existing `[tool.cayu.improvement]` table in `pyproject.toml`.

```toml
metrics = "cayu-metrics.toml"
```

The file must be a separate UTF-8 TOML document within the project. It has the
same 1 MiB limit and path protections as the objectives file. Each array can
contain at most 256 entries, including `metrics`, `decision.strata` and
`source.evidence_fields`. The reader checks raw arrays before validating terms.
It skips the contents of oversized arrays and reports their lengths first.
Dotted keys have at most four components. The decoded document has at most
64 levels of nesting. Before parsing, the reader allows up to 112,347 table
prefixes. Outside strings and comments, each dot, line starting with `[`
after indentation and assignment of an array or inline table counts once.
This fits a file filled with repeated
`[[metrics.decision.strata]]` headers.

Keep the metrics file outside every mutable body path. The check covers parent
directories, case and Unicode aliases and trailing dots and spaces. Symbolic links in the path and hard links
to the metrics file are refused.
Human approval cannot waive this rule. A candidate must never edit the measure
used to judge it. Without the pointer, no file is discovered and the original
declaration identity is unchanged.

Here is a complete file for a project with `checks:run` in `eval_targets`. The
numbers illustrate a proposed decision. Choose them from the actual requirement
and budget. Omit `correctness_target` to keep just the suite floor for correctness.
A file with only the version and a numeric correctness target is also valid.

```toml
schema_version = 1
correctness_target = "0.95"

[[metrics]]
id = "custom.first_ready"
display_name = "First answer ready"
meaning = "Share of first answers that match the reference and requested format."
unit = "fraction"
domain = { min = 0, max = 1 }
direction = "maximize"
baseline = { kind = "sample", sample = "reviewed-panel" }
target = "0.9"
minimum_gain = "0.05"
[metrics.population]
eligible = "Questions with a reference and a requested format at intake."
unit_id = "question"
completion = "closed"
failure = "Wrong, misformatted or verified absent first proposal."
[metrics.reducer]
kind = "ratio_of_sums"
basis = "binary_per_unit"
numerator = "ready"
denominator = "eligible"
[metrics.source]
kind = "named_check"
check = "answer-format"
binding = "first-proposal"
revision = "v1"
reference_revision = "reference-v1"
eval_target = "checks:run"
trial_observer = "trial-observer"
live_observer = "live-observer"
evidence_fields = ["question", "closed", "proposal"]
[metrics.decision]
independent_unit = "question"
strata = [{ id = "all", weight = "1" }]
risk = "0.05"
power = "0.8"
max_correctness_loss = "0"
max_spend = { amount = "50", currency = "USD" }
missing_evidence = "require_complete"
```

Each custom entry must supply its complete terms. The parser does not fill in
targets, decision settings or authority. Use each ID once. Custom IDs begin
with `custom.`. Portable IDs start with a lowercase ASCII letter, use lowercase
ASCII letters, digits and the separators `.`, `_`, `-`, and have at most 128
characters including any prefix. End with a letter or digit. Empty segments are
invalid. IDs in a set must remain distinct when all separators are read as dots.
Use portable IDs for logical references. Write prose in NFC without control or
zero-width characters. Never
put credentials, connection URLs or executable callbacks in a declaration.

- Give the metric a display name, a precise meaning and a unit. Choose
  `maximize` or `minimize`. Use any portable lowercase ID for the unit, such as
  `items_per_order`. Only `fraction` and `money` have special checks. Give at
  least one inclusive domain bound. A fraction uses 0 and 1. For `money`,
  give one explicit `currency` for the bounds, target
  and minimum gain. Use exact integers or quoted canonical decimals such as
  `"0.25"`. Floats, exponents and redundant zeros are refused. Targets must be
  in range. Integers must be within ±(2⁵³ − 1). A quoted decimal allows 64
  characters including the decimal point and excluding the optional minus sign.
  The minimum gain is a positive, attainable absolute amount in the metric’s
  unit and direction. For a fraction, `"0.05"` means five percentage points.
  The lower bound on gain must strictly exceed the minimum. The upper bound
  on correctness loss may equal the margin.
- Name a frozen independent sample or use a closed Release window, for example
  `baseline = { kind = "release_window", release = "example", start = "2025-01-01T00:00:00Z", end = "2025-02-01T00:00:00Z" }`.
  Use an immutable sample ID or a Release ID and quoted UTC timestamps. The start
  is inclusive and the end exclusive. The host resolves the reference to counts,
  a value and an evidence digest matching the measurement fingerprint. A claimed
  value alone cannot prove a baseline.
- Describe eligibility at intake, the identity counted once, the closing event
  and a witnessed failure. A missed answer counts as a miss even after a later
  correction. Losing the recording leaves the evidence incomplete.
- Use `mean` with one `contribution` field, or `ratio_of_sums` with distinct
  `numerator` and `denominator` fields and a required `basis`. Choose
  `binary_per_unit` for a 0 or 1 numerator and a denominator of 1 per eligible
  unit. Choose `general` for other contributions. Divide the sums. A zero total
  denominator means unmeasured.
- Use `count` for one 0 or 1 `contribution` per eligible unit. Supply a
  `population_id`, an `exposure_revision` and a positive integer `exposure`.
  All three must match the independent intake closure. A missing grade leaves
  the count incomplete. A fully recorded population with no hits measures zero.
  Intersect the domain with the whole counts from zero through exposure.
  The target must lie between the lowest and highest remaining counts. The
  minimum gain must be strictly less than their difference. For an exposure
  of ten, a target of ninety and a minimum gain of ten both fail validation.
- Name the source binding, revision, reference revision, declared eval target,
  independent trial and live observers and input fields. The immutable source
  `revision` covers field schema, unit identity, eligibility, closure and stratum
  assignment. Change it whenever a rule changes. The immutable `reference_revision`
  pins the reference facts and grading rules. Include the counted
  identity, closing event and independent unit in those fields. For a
  `named_check`, name the registry check. For `host_scorer`, replace `check`
  with `scorer`, the ID of a reviewed, isolated scorer with locked dependencies.
  For `connection`, keep `check` and add `connection`, `resource`, `observed_field` and a
  distinct immutable `event_id`. Include both field and event ID in the evidence
  fields. The host must verify read scope, ownership, effective writers and
  lineage. A read-only observer alone cannot establish independence.
- Declare one comparison, grouping repeats by independent unit. Use unique
  strata with positive weights summing to one, or `all` alone. With multiple
  strata, set `decision.stratum_field` to the field assigning each unit to its
  stratum. Whenever supplied, it must appear in `source.evidence_fields`. Risk and power
  must lie strictly between zero and one. Allowed correctness loss is a fraction
  from zero through one. Write maximum spend as a nonnegative integer or quoted decimal
  with an explicit currency. Choose `require_complete` or, with both bounds,
  `worst_case` for missing evidence. An operator must approve the comparison
  and spend separately.

From `cayu.evals`, use `project_metrics_from_toml` or `load_project_metrics` to
read a `ProjectMetricsV1` and `project_metric_catalog(declaration)` to combine
it with objectives. Its rows are `BuiltinMetricRowV1` and `CustomMetricRowV1`.
Both metrics readers raise `MetricDeclarationError` with `diagnostics` on failure.
The measurement fingerprint covers meaning, population,
unit, domain, direction, reducer including basis and source rules. Rewording
the meaning, eligibility or failure description starts a new measurement series.
Each new digest includes its purpose and schema version. Absent optional terms
are omitted from canonical declarations. The objective fingerprint
adds the baseline, target, minimum gain, suite floor and decision. Editing a
target preserves measurement history. Changing only a display name changes
the file and declaration fingerprints. With a pointer, pass `metrics=document`
to `project_improvement_fingerprint(config, objectives, metrics=document)`.
The declaration includes the path and canonical metrics fingerprint. Actual
grants, observed evidence and execution artifacts are outside these terms.

#### Replay metric evidence locally

The Python types in `cayu.evals` separate admission, observation and scoring.
Keep samples restricted. They contain work IDs, group assignments, source
events, private fields and recorded grades. Share only `MetricAggregateV1`.
Its `local_unverified` provenance means only the issuing host can authenticate
the source, the assignments and the completeness of capture. A digest checks
consistency. It grants no authority.

1. Freeze a `MetricContextV1` with the definition, subject, scope, observer,
   field types and execution revisions. Record `MetricIntakeV1` rows before
   seeing outcomes. Bind their independent count and
   `metric_intake_fingerprint(context, roster)` in the manifest closure.
   A null closure leaves coverage unknown and cannot support a count.
2. Use `MetricEvidenceV1.capture` for each admitted unit. A live window admits
   work at or after its start and before its end. Delayed events keep the
   original assignment through closure. A trial retry keeps its scheduled ID.
   A fresh event ID, correction or cursor cannot create a new unit.
3. Pass a resolved scorer to `score_metric_unit`. It receives the definition and
   frozen envelope. For a custom source the observed view must match the declared
   fields exactly. Use text for identity and assignment fields, a JSON boolean
   for a flag, a portable integer for an integer and canonical decimal text for
   a decimal. A confirmed absence can be graded. A recorder gap stays missing.
4. Build `MetricSampleV1.create(manifest, contributions)` and call
   `reduce_metric(sample)`. Identical records replay once. Conflicting grades
   stop reduction. For example, one correct first answer, one verified miss
   and one lost recording give an observed rate of 1/2 and coverage of 2/3.
   The result remains incomplete. Both trial and live observers must reproduce
   these contributions on the same fixture. Real adapter parity requires a host.

Use `metric_sample_to_json` for canonical UTF-8 bytes and
`metric_sample_from_json` or `load_metric_sample` for strict replay.
For samples, grades, observations and aggregates, `model_validate_json` and
the legacy `parse_raw` and `parse_file` methods use this same strict decoder.
For strict replay, pass the original UTF-8 bytes through these readers at
every interchange boundary. Parser options cannot relax their checks.

The schema guard flags implicit JSON and string validation in ordinary
Pydantic adapters and enclosing models. A custom constructor on a subclass
or enclosing model can switch validation to Python mode even when it only
forwards arguments. By then duplicate keys and padding may already be gone.
Treat custom constructors, dictionaries, Python-mode adapters and direct
batches as trusted Python input.

Both raw and normalized records must fit in 8 MiB. Each inline view must fit
in 10 MiB. For a larger batch, pass validated contributions directly to
`reduce_metric(contributions, manifest=manifest)`. Replay never runs a scorer.
Use the numerator and denominator strings for exact arithmetic. A null decimal
means the fraction has no terminating decimal expansion. File input requires
a readable regular file. A symbolic link to one is allowed.

Use the first applicable status in this order.

| Status | Condition |
| --- | --- |
| `unknown_coverage` | No independent closure establishes coverage. |
| `no_eligible_work` | The closed roster is empty. |
| `incomplete` | At least one eligible unit lacks a grade. |
| `zero_denominator` | The total denominator is zero. |
| `outside_metric_domain` | The complete result lies outside the declared bounds. |
| `measured` | The complete result lies within the declared bounds. |

A partial value can lie outside the domain. Its status still tells the host
whether coverage is unknown or grades are missing. Keep the exact totals,
missing counts and coverage for investigation. A mean contribution outside
the unit domain fails before reduction. For correctness, the denominator
total counts every eligible unit, including units waiting for verification.

Recompute the aggregate from the recorded sample before any comparison or
decision. Verify the source and closure independently. The aggregate checks its value against the totals and its coverage
against the counts. Its proof digest identifies the sample. The aggregate
itself has no digest and carries no domain to verify a supplied domain status.

The built-ins use `MetricBuiltinV1` and a recorded `MetricOutcomeV1`.
Cost, time and attention include failed attempts and divide by independently
verified completions. Record cost in microunits and elapsed time in milliseconds.
Deduplicate requests by ID, including mandatory requests. A simulated request
has no witnessed waiting time. Human corrections and review coverage stay
separate from correctness. Missing verification withholds the value.

##### Record a first answer

Save the first-answer TOML above as `metrics.toml`. This example records one
question whose reference is “42 kg”, then measures the cost of the same work.
The example reuses a placeholder digest. In a real run, supply each revision
and proof from its own source and verify the roster independently of the
observations. Use UTC whole seconds (`YYYY-MM-DDTHH:MM:SSZ`) for timestamps
and `sha256:` followed by 64 lowercase hexadecimal digits for digests.

```python
from pathlib import Path

import cayu.evals as evals

metric = evals.project_metrics_from_toml(
    Path("metrics.toml").read_text(encoding="utf-8")
).metrics[0]
rev = "sha256:" + "a" * 64
start = "2026-01-01T00:00:00Z"
end = "2026-01-02T00:00:00Z"
row = evals.MetricIntakeV1(
    work_id="work", unit_id="question-one", group_id="question-one",
    stratum="all", intake_at=start, proof=rev,
)


def measure(definition, fields, *, view, outcome, scorer=None):
    context = evals.MetricContextV1(
        definition=definition, fields=fields,
        subject=dict(organization="org", agent="agent", release="release",
                     store_generation="store"),
        scope=dict(kind="live", serving_scope="service", start=start, end=end),
        source_namespace="service", observer="live-observer",
        observer_revision=rev, scorer_revision=rev, judgment_revision=rev,
        reducer_revision=rev, mapping_revision=rev, dependency_revision=rev,
        grant_revision=rev, dataset_revision=rev,
    )
    closure = dict(
        population_id="questions", exposure_revision="v1", count=1,
        roster_digest=evals.metric_intake_fingerprint(context, [row]), proof=rev,
    )
    event = evals.MetricEvidenceV1.capture(
        context, row, state="observed", source_event_id="first",
        occurred_at="2026-01-01T00:00:12Z", provenance=rev,
        view=view, outcome=outcome,
    )
    grade = evals.score_metric_unit(
        context, row, event, scorer=scorer, judgment_revision=context.judgment_revision,
    )
    manifest = evals.MetricManifestV1(
        sample_id=definition.id, purpose="measurement", context=context,
        roster=[row], closure=closure, closed_at=end, cursor="after-first",
        spend=dict(currency="USD", workload="0.3", grading="0", observation="0"),
    )
    return evals.reduce_metric(evals.MetricSampleV1.create(manifest, [grade]))


def check_first(definition, event):
    correct = event.view["proposal"] == "42 kg"
    return dict(
        kind="ratio_of_sums",
        numerator=dict(name=definition.reducer.numerator, value=int(correct)),
        denominator=dict(name=definition.reducer.denominator, value=1),
    )


ready = measure(
    metric, {"question": "text", "closed": "boolean", "proposal": "text"},
    view=dict(question=row.unit_id, closed=True, proposal="42 kg"),
    outcome=None, scorer=check_first,
)
cost = measure(
    evals.MetricBuiltinV1(
        id="cost", currency="USD", boundary_revision=rev,
        price_revision=rev, verifier_revision=rev,
    ),
    {}, view=None,
    outcome=dict(
        verdict="correct", review="unreviewed", requests=[],
        attempts=[dict(id="attempt", cost_micros=300000, currency="USD", elapsed_ms=12000)],
    ),
)
assert ready.value.decimal == "1" and cost.value.decimal == "0.3"
```

##### Sample purposes

Set `manifest.purpose` when collecting the sample. A pinned sample keeps
its original purpose. If it does not match the stage, collect a new sample
instead of relabeling the closed one.

| Sample | `purpose` |
| --- | --- |
| Standalone measurement, as in the example above | `measurement` |
| Qualification baseline | `baseline` |
| Reference and stronger calibration profiles, including a pinned reference | `qualification` |
| Every sealed objective and correctness guard, and both live windows, including a pinned previous window | `comparison` |

##### Intake and replay rules

Each index belongs to one admitted subject, scope, metric measurement and
source namespace. The host sets `source_namespace` to the resolved identity
of the pinned resource. Pinning another resource changes the namespace.
Rotating the grant leaves it unchanged. Grants and work IDs remain in the
audit record. Windows and cursors only select observations.

Each observation carries one `capture_revision` digest. Its `capture_terms`
record holds the measurement fingerprint (`definition`), the fingerprint of
field names and types (`fields`), the observer and its revision, and the
mapping, dependency and dataset revisions. Replay checks the digest and
identifies a changed term without displaying its value. A changed measurement
requires new evidence, as does a change to how the observation was captured.

A target, display name, minimum gain, baseline or decision edit preserves
the capture. So do a grant rotation, a new reducer revision and a change of
window bounds. Intake must still fit the window and the declared assignments.
Pin measurement and scorer semantics independently of decision settings.
The custom observer must match the source for that scope. Recompute the
roster fingerprint for the new context and rebuild the sample with the
updated manifest and the original contributions.
The sample digest covers the full manifest. Source ownership, scorer and
judgment checks still apply.

The sample reader uses the keys below for one sample. Qualification and
comparison also check every citation across all observations and reserved
inputs, including different schedules in one sample. Give each run its
own event and receipt IDs.

| Identity within the index | Trial | Live |
| --- | --- | --- |
| Named check, host scorer or built-in unit | Scheduled ID and unit ID | Work ID and unit ID |
| Connection unit | Scheduled ID and immutable source unit | Immutable source unit |
| Observed event | Scheduled ID and source event ID | Source event ID across all work |
| Attempt or request ownership | Scheduled ID and receipt ID | Receipt ID |
| Independent group | Declared independent field and group ID | Same |
| Stratum | Assignment field and stratum ID, or the sole stratum | Same |

Replaying an identical admission counts once. Changing the row under the
same unit key fails with `duplicate_admission`. Count distinct admissions in
the independent closure.
One schedule can contain multiple units. Within an arm, each scheduled ID
corresponds to one case and repeat index and vice versa. Two schedules of
the same question are two repeats of one group. The report counts both in
`repeated_trials`. A case with a single schedule contributes zero repeats.
Across arms, pair by case key, repeat index and unit ID. Require equal
conditions digests. Scheduled IDs can differ between arms.

Each case and unit keeps its group and stratum across repeats. Each group
belongs to one stratum. When two roles name the same input field, they must
agree even if no answer was recorded. Contradictions fail at intake with
`assignment_mismatch`. For a connection, the observed event must also match
the declared event field. A second unit citing that event fails with
`event_reused`. Gaps and confirmed absences have no event. Their placeholder
event IDs normalize to null.

Within a sample, a receipt ID always names the same attempt or request,
even across schedules. Changing the kind, amount, duration or any other
receipt field fails with `evidence_conflict`. Record all attempts and requests
for one unit together, including failed attempts. An `unverified` verdict
is part of the recorded outcome. A later verified outcome cannot replace it.

Pin one `judgment_revision` in the context. A different revision requires a
separate sample. Qualification evidence with several judgments of a frozen
output needs a separate format. Within a sample keep one grade per unit.
A recorded observation or confirmed absence fills a recorder gap in either
delivery order. Before comparing grades, check that all records other than
gaps share one evidence digest per unit. Any dispute stops the whole sample.
Arrival order never selects an answer.
A grade can replace an unavailable result for that exact evidence. Changing
the first answer, replacing a confirmed absence or giving two different grades
fails with `evidence_conflict`. For two unavailable results that meet these
rules, prefer the first applicable reason in this order.

1. `unverified`
2. `missing_reference`
3. `scorer_unavailable`
4. `infrastructure_failure`
5. `recorder_gap`

Break a tie by the lexicographically smaller score digest. Validate every
record before selecting the result.

Declaration prose includes the display name, meaning, eligibility and failure
description. IDs, revisions, field names and cursors follow their own syntax.
Recorded text in the evidence view is content. Preserve tabs, line breaks and
Unicode spelling verbatim under the durable JSON rules. Only the scorer decides
whether the answer has the required format. JSON integers range from
−9007199254740991 through 9007199254740991. Counts are nonnegative and exposure
is positive. Exact decimal text and rational output strings retain their digits.

##### Evidence refusals

Catch `MetricEvidenceError` at capture, scoring, loading and reduction.
Its `code`, `field`, `message` and `fix` are safe to display. Paths use schema
names and zero-based array positions. A map is identified by its field,
never by a private key. `$` denotes the whole input. A digest mismatch
identifies the failed check. A digest cannot reveal which original value
changed. For example, `unmatched_evidence` cannot distinguish a changed
subject from a changed namespace using only the unit key.

Keep `unit_ids` and `admission_keys` restricted with the sample. Reconciliation
reports all disputes in the failing phase, first observations and receipts,
then grades. Both lists are sorted and deduplicated independently. Match each
admission key to the observation’s `deduplication_key` to distinguish repeats
that share a unit ID. Neither list appears in the printable diagnosis.

| Code | What the host should do |
| --- | --- |
| `text_required` | Supply a JSON string. |
| `integer_required` | Supply an unquoted portable integer. |
| `boolean_required` | Supply true or false without quotes. |
| `object_required` | Supply a record with named fields. |
| `invalid_choice` | Select a declared kind or allowed literal. |
| `invalid_text` | Remove NUL and lone surrogate characters. |
| `invalid_range` | Check the permitted range or length. |
| `field_required` | Supply the field in the indicated record. |
| `unknown_field` | Remove undeclared keys from this record. |
| `invalid_field` | Check its type, format and permitted values. |
| `invalid_number` | Use a portable integer or canonical decimal text for amounts. |
| `implicit_decoding` | Pass the original JSON to the record's `model_validate_json` method. |
| `invalid_json` | Provide one bounded UTF-8 object with unique keys. |
| `sample_too_large` | Use reduce_metric with validated contributions and their manifest. |
| `sample_file_invalid` | Choose a readable regular file. |
| `digest_mismatch` | Recover the original record from the trusted capture. |
| `comparison_mismatch` | Recover the saved report and its original plan and evidence from the same comparison. |
| `closure_mismatch` | Check the independent count, exposure and roster digest. |
| `arm_mismatch` | Use one subject and scope for both endpoints of an arm. |
| `baseline_mismatch` | Supply the named sample or the declared release and window. |
| `binary_scale` | Set unit = "fraction" and domain = { min = 0, max = 1 } and express targets and gains as fractions. |
| `cell_mismatch` | Use the objective intake assignment for every matched position. |
| `check_set_mismatch` | Supply every planned check exactly once, using null for missing evidence. |
| `cohort_mismatch` | Use calibration trials for the panel and sealed trials for comparison. |
| `conditions_mismatch` | Pair only records captured under the same conditions. |
| `context_mismatch` | Supply the sample captured for this roster. |
| `correctness_scale` | Use a correctness target from 0 to 1 or null and a minimum gain strictly between 0 and 1. |
| `count_scale` | Set domain = { min = 0, max = N } and give the target and gains in hits of N. |
| `currency_mismatch` | Record prices and charges in the currency of the relevant cap. |
| `duplicate_alias` | Use one assignment per case and two unique aliases in each. |
| `exposure_mismatch` | Freeze the declared number of admissions. |
| `grade_id_reused` | Give each repeat a new ID distinct from attempt and request IDs. |
| `group_mismatch` | Use the same intake group on both sides of each pair. |
| `guard_metric` | Use built-in correctness for a trial guard. Custom guards require separate qualification and are unsupported. |
| `identical_profile` | Use a distinct stronger profile chosen before calibration. |
| `incomplete_exclusions` | Include all committed cases, groups, units and events, including receipts. |
| `admission_order` | Admit every fresh trial and freeze the full roster before running the first trial. |
| `future_input` | Check occurrence and close times, then freeze with only inputs already in hand. |
| `invalid_gain` | Use positive gains in metric units with required below expected and expected within the attainable span. |
| `label_set_mismatch` | Use each recorded output digest at most once. |
| `late_plan` | Freeze the design before starting fresh collection. |
| `position_mismatch` | Assign unit IDs in the case list before admission and match every planned position. |
| `live_assignment_mismatch` | For equal windows list distinct previous and new releases in order, otherwise use null. |
| `live_assignment_required` | Freeze both release roles explicitly before comparing equal windows. |
| `ordinary_grade_mismatch` | Restore the original sample grade at index zero. |
| `owner_mismatch` | Use one organization and agent throughout. |
| `pair_set_mismatch` | Match every case, repeat and unit across all paired endpoints. |
| `panel_case_mismatch` | Reveal exactly the cases on the calibration roster. |
| `parity_binding_mismatch` | Bind the fixture to the declared trial and live observers. |
| `partition_overlap` | Collect disjoint baseline, calibration and sealed trial partitions. |
| `pilot_commitment` | Provide the pilot digest and close time for trials and null for both in live comparisons. |
| `protocol_mismatch` | Match the named term to the intended declaration or guard. |
| `purpose_mismatch` | Use 'baseline' for the baseline, 'qualification' for the calibration panel or 'comparison' for sealed arms and live windows. [Sample purposes](#sample-purposes) |
| `repeat_count_mismatch` | Supply every planned grade for every recorded panel output. |
| `repeat_index_mismatch` | Number each output's grades from zero through repeats minus one. |
| `repeat_policy` | Set a disagreement limit for stochastic grading and null for deterministic grading. |
| `risk_allocation` | Give every planned stratum a positive risk and match the total exactly. |
| `role_mismatch` | Use the planned incumbent, candidate and optional seed roles in order. |
| `roster_mismatch` | Supply the sample from the exact committed intake. |
| `sample_set_mismatch` | Supply one sample per planned context and remove extras. |
| `schedule_mismatch` | Use the same scheduled trial for both endpoints within that arm. |
| `scope_mismatch` | Match trial scopes or use one live serving scope. |
| `seed_mismatch` | Supply a third arm only for a distinct seed and use null for live comparisons. |
| `shared_group` | Preassign disjoint groups before capture or wait for a matched method. |
| `shared_unit` | Set eligibility so each unit enters one sample and capture again, or wait for a matched method. |
| `unknown_output` | Grade only the original panel evidence digests. |
| `unqualified_measurement` | Resolve the qualification findings and commit a qualified result. |
| `unsupported_qualification` | Use descriptive reduction for cost, time and attention. |
| `window_order` | Put the previous window first with its end no later than the new start, or explicitly assign identical windows. |
| `assignment_mismatch` | Check scope, dates, schedule, group and stratum against the roster. |
| `duplicate_admission` | Restore the original admission for this unit. |
| `unknown_stratum` | Use a stratum from the metric decision. |
| `capture_mismatch` | Restore the recorded term or capture again. |
| `measurement_mismatch` | Use the original measurement, source and admission. |
| `judgment_mismatch` | Put grades from each revision in a separate sample. |
| `unmatched_evidence` | Check the admission and closing time. |
| `event_before_intake` | Check the event time against the intake time. |
| `event_reused` | Check event ownership within the schedule or live scope. |
| `evidence_conflict` | Reconcile observations, receipts and grades for the disputed units. |
| `invalid_metric_view` | Supply exactly the declared fields and types. |
| `invalid_metric_result` | Check the result kind, terms, values and missing reason. |
| `outside_metric_domain` | Check the contribution against the declared bounds. |
| `scorer_failed` | Repair the scorer and grade the same observation again. |
| `inconsistent_aggregate` | Reduce the original sample again. |

#### Replay a binary metric analysis

Use the Python functions in `cayu.evals` with closed samples. They replay
recorded evidence locally and return `local_unverified` reports. They never
run a judge, spend money, change an objective or authorize a release. Keep
inputs private. Read original bytes with the appropriate record's
`model_validate_json` at each boundary and use `to_json()` for canonical
documents. A digest binds the document's contents. Only the host can attest
to the source, independence, completeness, timing and custody of those bytes.

| Call | Inputs | Result |
| --- | --- | --- |
| `qualify_metric(plan, evidence)` | `MetricQualificationPlanV1` and `MetricQualificationEvidenceV1` | `MetricQualificationV1` with baseline, diagnostics, price and spend |
| `compare_metrics(plan, evidence)` | `MetricComparisonPlanV1` and `MetricComparisonEvidenceV1` | `MetricComparisonV1` with a separate finding for each claim |

Use schema version 1 and method `exact_binary_v1`. Replay reduces the
original samples. An aggregate alone cannot establish pairing or coverage.
A mismatched roster, context or revision raises `MetricEvidenceError`.

**Verify a saved comparison.** Pass the original JSON for all three
documents to `verify_metric_comparison_v1(saved, plan, evidence)`. It reads
each document with its strict V1 reader and reruns `compare_metrics`. It
returns the regenerated `local_unverified` report only if the complete
canonical reports match. An edited finding or reordered `host_checks`
raises `MetricEvidenceError` with code `comparison_mismatch` and field
`saved`, even when the input proof still matches.

Whitespace, object key order and omission of a field whose default is null
can leave canonical bytes unchanged. Keep the original bytes separately.
A match shows that these inputs reproduce the report. It neither authenticates
the inputs nor decides whether to keep a change.

**Freeze the design, then the admissions.** Record times as whole UTC
seconds. Equal timestamps are allowed. The host must establish the order
within a second. Keep each frozen document and its digest independently.

| Stage | What the host records |
| --- | --- |
| Design | At `prepared_at`, freeze the protocol, profiles, scope and assignments. For trials supply `MetricTrialPositionV1` rows with case, repeat, unit ID, conditions, group and stratum. Assign unit IDs in the case list. Live plans have no positions. |
| Admission | Supply the store generation, grant, work IDs, intake times, schedules and proofs. Use `MetricRosterV1.freeze(context, rows)` and put the design digest in `plan_digest`. Store a `MetricQualificationAdmissionV1` or `MetricComparisonAdmissionV1`. For trials, finish **every** fresh admission and seal the rosters at `frozen_at` before running the first trial. |
| Evidence | Include the original `admission`, the design's `plan_digest` and closed samples. Set `completed_at` once the admission and all evidence, including any labels, are in hand. The result's `as_of` is that completion time. |

Use `MetricDesignContextV1` with a `MetricProfileV1` for planned subjects.
To project an existing context, call `MetricDesignContextV1.from_context`.
A store provisioned on first use is fine. Only admission needs its generation,
which then stays fixed through replay. Use `MetricArmDesignV1` for a
comparison arm and `MetricArmV1` for its admitted rosters.

**Bind the measurement.** Put the intended context, a single
`MetricProtocolV1` and the two adapter bindings in the qualification plan.
The protocol uses the intended custom declaration's direction, minimum,
target and whole decision, including power, risk and missing-data policy.
Supply these terms explicitly for built-in correctness. Declare the guard
direction, cell risks summing exactly to the risk, precision in decimal
places and calculation budget. The same protocol carries grading mode,
repeat count, agreement minimum, disagreement maximum, expected and required
calibration gains, qualification cap and private check names. Both reports
show the thresholds. Only the private documents carry the check names.

Use one organization and agent. Each endpoint has one measurement
fingerprint, input schema, scorer, judgment and reducer revision. A trial
adapter can read a sandbox while the live adapter reads production.
`MetricParityV1` pins one shared fixture and both `MetricAdapterV1` records.
Each fixes its observer and revision, source namespace, mapping, dependencies
and dataset revision for that scope kind. Record the result digest from
each adapter in the evidence. Equal hashes alone cannot establish that
either adapter actually ran. A changed binding within one scope kind needs
fresh evidence. The independent unit and stratum field stay fixed for each
custom endpoint, including its history. The candidate or new release must
also name the qualified baseline.

Across roles, work IDs, admission times and proofs are local. Against a
sample's own frozen roster, match every intake field and every context
field except the grant revision. A grant can rotate without changing the
measurement. An explicit sample digest still pins the entire document,
including its original grant.

**Size the sample before collecting data.** Check the calculation budget
for each arm or live window separately. Let nᵢ be the number of independent
groups in stratum i. Square each count, add the squares and multiply by the number
of decimal places. The protocol must satisfy
`places × Σ(nᵢ²) ≤ work_limit ≤ 8,388,608`.

These limits apply to one stratum at the maximum `work_limit`.

| Decimal places | Most groups that fit | First group count over budget |
| ---: | ---: | ---: |
| 12 | 836 | 837 |
| 1 | 2,896 | 2,897 |

A smaller `work_limit` can reduce these maxima. Plan validation does not
check the roster against this budget. At replay, affected claims abstain
with `calculation_budget`. Choose a smaller sample or fewer decimal places
before freezing the design.

**Qualify the measurement.** Before freezing the design, close the declared
baseline and pin its sample digest. Choose the reference and stronger
profiles, reviewer, label policy (`label_policy_digest`), split and blind
order. Use a separate panel with challenge cases. Commit the digest of a
`MetricPanelV1` with randomized order, unique blind aliases, case keys
and search and protected exclusions. To reuse an already closed reference,
pin its exact sample digest in `reference_reuse` and include its original
roster at admission. Otherwise use null and collect both arms afresh.

Reveal the panel with the matched samples and split proof. Put labels in
the evidence. Each `MetricLabelV1` cites one output's `evidence_digest`,
its boolean label and `labeled_at` no earlier than both design and output.
A missing label makes the case missing (`missing_label`). Cost, time and
attention support descriptive reduction only. Qualification refuses those
plans before grading.

Qualification and comparison plans require a single scale for each claim.
For a binary ratio use `unit = "fraction"` and `domain = { min = 0, max = 1 }`.
For built-in correctness set the protocol target to null or a fraction from
zero to one and the minimum gain strictly between zero and one.
For a count with exposure N, set the domain from zero to N inclusive.
The unit name can describe what you count, such as `orders` or `errors`.
The comparison's `unit` and both reports' thresholds and intervals use
the computed scale. Replay never converts a percentage. When the domain
is in hits, replay cannot detect a target the author meant as a percentage.

Give `expected_gain` and `required_gain` as positive amounts in the
objective's units. Expected must exceed required and fit the attainable
span. For 10 independent pairs at exposure 10, set `expected_gain = 8`
and `required_gain = 2` hits. At 5% risk in one stratum with 12 decimal
places, 10 wins give [2.90390024296, 10] hits. The lower bound clears
two hits, so quality passes. Requiring 5 hits leaves quality inconclusive
even with all 10 wins.

Fractional hit thresholds are valid. Convert a rate to hits by multiplying by exposure.
At exposure ten a gain of 0.5 hits means a rate gain of 0.05. A rate gain of
0.5 requires five hits. Every count roster, including the calibration panel,
must have the declared exposure. Both reports give the unit for the
objective's gains and targets in `protocol.gain_unit` and on each interval,
for example `hits, of exposure 10`. Agreement, disagreement and correctness
loss thresholds use fractions (`protocol.rate_unit`).

Each replay checks independence within each roster and across samples.
Within a source namespace, a connection's immutable unit ID identifies
the origin. Other live sources use the work ID and unit ID together.
Other trials use the raw unit ID. Trial work IDs serve only for audit.
An origin keeps one group and stratum. A proven contradiction raises
`assignment_mismatch`. Gaps and confirmed absences claim no event.

Pair the question across arms. Give each run its own evidence. Each source
event, attempt receipt and request receipt belongs to one observation in
its source namespace. Only the objective and guard of that observation can
share a citation. The owner includes the arm or panel profile and scheduled
run, even when two arms use the same schedule name. Repeating a judgment
about one captured output does not create another observation.

For a connection, the unit identifies the source record and the event
identifies the run's write. Connections and live sources use fixed event
IDs. If two observations cite the same fixed event, replay refuses with
`event_reused`. Other trial adapters may use local names. When either
citation could be local, replay abstains with `ambiguous_origin`. This
happens when both arms call their event `first-answer`.
Pass the distinct event IDs recorded by each run and capture again.
A second owner of an attempt or request receipt always raises
`evidence_conflict`, even if the event name is ambiguous. Attempts and
requests share an ID space separate from events.

Independent positions and samples must share no origin, group or event.
Reserve baseline, panel and pilot cases and groups, including live groups.
Include the commitment's `units` and `events` in `excluded_units` and
`excluded_events`. Add the pilot roster's `source_units` and
`MetricRosterV1.source_events(pilot)`. Event exclusions include attempt
and request receipts in both scopes. These restricted pairs contain a
namespaced digest and whether the ID may be local to a trial case.
A confirmed overlap between independent samples raises `shared_unit`
even without a grade. A trial name like `first-answer` used across
independent cases can be local. Replay then abstains with
`ambiguous_origin`. A new release, grant or store cannot make a copy
independent. A separate comparison starts fresh with its own exclusions.

Paired arms share positions by design. The same question on two
schedules in one group contributes two repeats, each with its own evidence.
Multiple positions in one blinded case or group cannot count as several
independent observations. Quality, agreement and disagreement then abstain
with `grouped_method_required`.

For every recorded panel output supply one `MetricRepeatGradeV1` per index
from zero through `repeats - 1`, with at least two grades. The key is the
evidence digest, scorer revision, judgment revision and index. Match both
revisions to the panel context and index zero to the ordinary score digest.
Each grade needs a distinct ID separate from attempt and request IDs.
The reducer reads only the ordinary sample.

A case agrees if both index-zero results match their labels. It disagrees
on replay if either output's repeats differ. An unavailable repeat makes
the case missing. Deterministic grades must match exactly. For stochastic
grades the upper disagreement bound must meet its maximum. Both modes
require the lower agreement bound to meet its minimum and the stronger
profile's gain to clear the required gain. Descriptive variances separate
average sample variance within an output from sample variance across case
means. For m pairs the qualification quote covers workload and observation
for 2m runs, or m with the exact reference sample committed for reuse, plus
grading both outputs at every index. Include additional charges once in
`extra_spend`. Quote and actual spend must each fit the qualification cap.

**Replay the comparison.** Call `result.commitment(plan, evidence)` on
the qualification result with its original documents. This reruns qualification
and checks the claimed result and proof. Put the returned record in
`qualification` and its `proof_digest` in `qualification_digest`. The record
commits the intended measurement, protocol, adapters, input digest, result
and reserved cases, groups, origins and events. Only `qualified` can enter comparison.
The report says “qualification committed, not replayed”. A host must verify
the original qualification and the plan's timing. Freeze after qualification
and, for trials, pilot closure. Pin `pilot_digest`, `pilot_closed_at` and
the exclusions. The host verifies the pilot's actual close against its
records (`pilot_precedence`). Replay enforces the supplied exclusions
and their coverage of the qualification partitions. Checking the pilot's
contents and the completeness of its exclusions requires the original pilot.
The qualification baseline stays reserved. Use a separate sample for the
previous live window, even when pinning a closed window by digest.

Run every sealed arm afresh so the same design precedes every trial.
This includes the incumbent and any distinct seed. Supply arms in
incumbent, candidate and distinct seed order.
When the seed is the incumbent, supply two arms and identify the same
subject in the seed role. Match case, repeat, unit, conditions, group and
objective stratum. All paired trials share a materialization, cohort and
cohort revision. An arm's separate correctness endpoint must share its
entire subject, scope and scheduled run. Schedules may differ between arms.
Built-in correctness inherits the matched objective cells, even when its
own intake says `all`. Use the frozen weights for every claim. Custom
guards need their own qualification and are refused with `guard_metric`.
The report gives `guard_metric_id`, `guard_measurement_fingerprint` and
`guard_direction` even when correctness is the objective. Its
`guard_status` is `built_in` for trials. Read `incumbent_loss` and
`seed_loss` for the individual decisions. For live windows the status
is `not_applicable` and the three identity fields are null.

Read `baseline_status` and `baseline_coverage` (the scored fraction,
or null without a known, nonempty denominator) first. Only a measured
baseline has a pooled value. Incomplete inputs have no point estimate.
Read `pooled_baseline` for observed traffic and `baseline` for the fixed
mix where supported. The separate `baseline_level` finding carries the
interval. A repeated group in an otherwise measured baseline withholds
only that interval. The finding is `abstained` with
`grouped_method_required`. For inference use independent groups or a
validated grouped method. Missing cell support or a calculation limit
also withholds that interval without changing the panel gates. An
unmeasured baseline still prevents qualification.

For live replay supply previous and new windows with disjoint groups in
one serving scope. The previous end must be at or before the new start.
For identical windows only, freeze `live_assignment` as the two distinct
release names in previous and new order. Partial overlaps are refused.
Freeze by the start of the earliest prospective window. For a previous
window already ended and closed by design time, pin `previous_sample_digest`.
Otherwise use null. Record admissions independently at intake. After both
windows end, seal the intake exports at `frozen_at`. This live admission is
a retrospective record, which may follow outcomes. The host verifies that
selection followed the frozen design (`live_admission_record`).
Live comparisons have no correctness guards. Account for shared charges
once across samples. Report checks follow sorted check names, then budget.

One independent binary observation per group permits exact binomial
intervals. Fixed exposures use the full range of raw counts.
Round bounds on the rate grid before scaling. With multiple strata the
reported count is exposure times the fixed-weight rate, which can differ
from the observed total. Repeated groups, means and general ratios abstain
with `grouped_method_required`. For means and general ratios the reports
say `no exact scale`. Read descriptive units from the declaration. Each
Clopper–Pearson bound rounds outward on the declared grid before exact
subtraction and weighting. For a lower bound with k positive outcomes,
take the largest grid point whose probability of at least k is at most
the tail risk, or zero for k = 0. Reflect the complementary count for the
upper bound. Use half the cell risk per tail for a level and a quarter for
each tail of two rates. At 5% risk in one stratum and twelve places, an
independent increase from 80/100 to 84/100 gives a gain interval of
[−0.141452368210, 0.218207501093] in fractions.

A win improves in the metric's direction. Trial gain as a fraction is
wins minus losses divided by all pairs, including ties. Ten improvements
out of ten give [0.290390024296, 1] in fractions for either direction,
or [2.90390024296, 10] hits at exposure ten. Correctness uses its own
direction. Its net loss and margin are fractions.
The upper bound on net loss is the upper loss bound minus the lower win
bound. Ten wins give −0.290390024296 and pass a zero margin. Ten ties give
0.354804987852. With all ties in one stratum the unrounded upper bound is
`1 − q^(1/N)` for tail risk q. At the same settings, margins of 0.02, 0.05
and 0.1 need 217, 86 and 42 pairs respectively. No finite all-tie size
passes a zero margin. Wins can still
make a tighter margin feasible.

| Status | Meaning |
| --- | --- |
| `pass` | Gain's lower bound exceeds the minimum, a loss upper bound is at most the margin, or the stated check holds. |
| `fail` | The opposite bound rules out success or the check failed. |
| `inconclusive` | The interval still allows both outcomes. A further look needs a new plan. |
| `abstained` | The method, support or calculation budget cannot establish this claim, or no target was set. |
| `blocked` | Evidence is missing. A planned worst case can settle a claim only if every completion agrees. |

A joint trial pass requires gain, incumbent loss, distinct seed loss when
applicable, every floor and control, and budget all to pass. With
`incumbent_only`, a null seed loss means the incumbent already represents
the seed. Targets are separate inclusive claims against each release's
own target. For built-in correctness put the historical threshold in the
plan's required `previous_target` field, or use null for no historical
claim. The protocol target applies only to the candidate or new release.
For a custom objective set `previous_target` to null. Each declaration
supplies its own target. Each necessary gate uses the full comparison risk. This bounds
a false joint pass under the planned independent sampling assumptions.
It gives no simultaneous coverage guarantee or correction for selection
on the same data.

Under `require_complete`, any missing grade blocks its claim. Under
`worst_case`, replay takes the outer bounds over all binary completions.
Every completion fits the required domain. A settled claim has a null
point estimate. A claim that still depends on the missing grades is
blocked with `missing_grades`.

| Finding | How to read it or proceed |
| --- | --- |
| `level_estimated` | Read the fixed-mix interval separately from panel qualification. |
| `threshold_met` | The conservative bound clears the threshold. |
| `threshold_missed` | Even the favorable bound misses the threshold. |
| `threshold_overlap` | Both outcomes remain possible. Freeze a new plan for another look. |
| `no_target` | No level claim was requested. Read gain separately. |
| `unknown_coverage` | Supply independent closure evidence for the eligible roster. |
| `incomplete` | Restore missing baseline grades or supply a complete baseline. |
| `missing_grades` | Restore missing grades or collect a fresh sample. |
| `missing_check` | Supply the result of the planned floor or control. |
| `floor`, `control` | Inspect the corresponding check in the private plan. |
| `budget` | Compare recorded spend with the inclusive comparison cap. |
| `missing_stratum` | Collect every planned cell. Weights are never redistributed. |
| `ambiguous_origin` | Independent units or separate runs share an id. Give each unit a stable id and pass each run's own event ids within the source namespace. Capture again. |
| `grouped_method_required` | Repeated groups, means and general ratios need another method. |
| `calculation_budget` | Choose a feasible roster and precision before collecting data. |
| `baseline_unavailable` | Supply an independently closed, measured baseline. |
| `no_challenge` | Include challenge cases in a fresh blinded panel. |
| `parity_mismatch` | Reconcile both adapters on the same fixture and capture again. |
| `missing_repeat` | Check both outputs for an unavailable or missing grade. |
| `missing_label` | Restore the blind label for each recorded output. |
| `deterministic_replay` | Check exact agreement across every repeat of each output. |
| `quality` | Inspect the stronger profile's gain and required contrast. |
| `agreement` | Check the lower agreement bound against the label requirement. |
| `disagreement` | Check deterministic replay or the stochastic upper disagreement bound. |
| `qualification_budget` | Inspect both quoted and recorded calibration charges. |

**What the host must verify.** A report alone never justifies automatically
keeping a change. Compare the reported `protocol` and, for trials,
`guard_measurement_fingerprint` with the host's policy.

| Host check | Evidence to verify |
| --- | --- |
| Qualification authenticity | Comparison accepts a self-consistent commitment. Replay qualification from the original documents and compare the commitment before relying on it. |
| Seed identity | Check the declared seed against the actual incumbent because an equal profile skips the separate seed guard. |
| `source_identity` | Verify that within a source namespace each unit keeps its ID and each event keeps its ID, including across case aliases. Replay cannot detect renamed copies. |
| Pilot exclusions | Reconstruct all excluded cases, groups, source units, events and receipts from the independent pilot. |
| Issue order | Use the original records to order captures sharing a timestamp and verify that the cited grades already existed at closure. |
| `independent_capture` | For qualification and comparison, check that each observation came from its own run and that each sample closed independently. For custom metrics, verify each `confirmed_absence` against its run record because it can receive a passing grade without citing a source event. |
| `panel_isolation` | Verify separation from search, baseline and protected cases and groups. |
| `blind_order` | Verify assignment randomization and that labels stayed blind. |
| `external_grade_reuse` | Check grade IDs against other samples outside the supplied records. |
| `precommitment` | Verify the design preceded fresh intake and all fresh trials were admitted before the first ran. Check prior pins against the original closed samples. |
| `pilot_precedence` | Verify the independent pilot closed before the comparison design. |
| `live_admission_record` | Check the retrospective export against independent intake and the prospective assignment. |

#### Metric diagnostics

Each diagnostic gives `code`, `metric_id` (null without a valid entry ID),
`field`, `message`, `fix` and `example`. Examples show the required shape.
No example supplies a missing value. Diagnostic field paths longer than 512
characters show both ends with an ellipsis in between. An empty key appears as
`""`. Line breaks in keys appear as `\n` or `\r`.

After the file and array checks pass, text and JSON list invalid eval references
and targets first, followed by missing required terms, other value errors and
finally unknown keys. This order also determines which details fit in a capped
report.

| Codes | What to check |
| --- | --- |
| `metric_array_too_long` | Reduce the named array to at most 256 entries, then validate again. |
| `metric_diagnostics_omitted` | Text and JSON return at most 256 metric diagnostics per file. On overflow the last row gives the exact number omitted after the first 255. Correct those terms and validate again. |
| `metric_field_required`, `metric_field_invalid`, `metric_field_unknown` | Add, correct or remove the named term. |
| `metric_id_reserved`, `metric_duplicate` | Pick a distinct custom ID outside the built-ins. |
| `metric_terms`, `metric_target_out_of_domain`, `metric_gain_invalid` | Reconcile related terms, bounds and the proposed gain. |
| `metric_eval_target_unknown` | Name a declared eval target. |
| `trial_source_missing`, `live_source_missing` | Supply the missing observer ID. |
| `metrics_file_missing`, `metrics_file_invalid` | Check file presence, readability, encoding, size and TOML syntax. |
| `metric_path_invalid`, `metric_path_overlap` | Choose a separate project file outside mutable paths. |

Host checks use `binding_authority` for binding and revision approval,
`writer_independence` for who can change the evidence, `trial_live_parity` for
equivalent observation and scoring, `baseline_verification` for the closed
reference and `qualification_and_approval` for calibration and authorization.
A host scorer also needs `scorer_isolation`. A connection needs
`connection_authority` for its read scope, writers and event lineage.

## Author-first suite contracts

`EvalSuiteDraftV1` remains the closed deterministic authoring contract.
`EvalSuiteDraftV2` is the bounded, authority-free SDK and Developer dashboard
contract for a reusable evaluation that may also contain revision-free
`StructuredModelJudgeAssertionDraftV1` material. The server—not the browser—
compiles rubric and public-reference drafts into content-addressed immutable
identities during preview. `EvalSuiteDraftV3` adds revision-free `trials`,
`minimum_passed_trials`, and `max_concurrency` editor settings. The server—not
the browser—compiles those settings into an immutable
`EvalSuiteTrialPolicyV1` revision during preview. A draft contains one stable
suite ID, a published target key, bounded trial settings, and one or more case
drafts.
Each case selects exactly one stimulus:

- `EvalSimpleInputStimulusV1` carries the existing portable `RunInputSpec`;
- `EvalScenarioStimulusV1` links an exact, separately persisted scenario ID and
  content revision.

`compile_eval_suite_authoring_draft(...)` preserves the V1 wire contract or
compiles an explicit V2 or V3 draft, sorts cases by stable ID, and computes immutable
case, suite-spec, rubric, public-reference, and complete suite-document
revisions. Captured source
identity is optional for authored cases; Cayu does not fabricate production
provenance for a fresh input. When a source-less authored case is adapted to the
existing corpus runner, Cayu uses an explicitly domain-tagged authored-definition
identity derived only from the immutable case revision. It never claims that
identity is an application release or production capture, and it remains stable
across real application releases so the same saved suite can serve as a
regression contract. The fresh result separately records the actual execution
release and AppManifest. `add_eval_case(...)`, `duplicate_eval_case(...)`,
and `revise_eval_case(...)` return new immutable suite revisions. Case revision
checks reject stale edits without changing prior results.

`eval_suite_selection(document)` freezes the full suite. Passing explicit case
IDs freezes a non-empty subset instead. Both forms bind the suite document,
suite settings, and every selected case revision, so later edits cannot silently
change admitted work.

Protected servers with durable Evals expose preview/save/catalog/download at
`/api/evals/suites`. Preview canonicalizes a draft without persistence or
execution and reports target or scenario-reference readiness. Save accepts only
the exact reviewed revision, scans it through the target's credential-redaction
boundary, and atomically verifies every scenario reference. When editing a saved
suite, send its exact revision as `parent_suite_revision`. The store verifies
that parent belongs to the same target and suite ID, then atomically saves the
child and inherits private source-session associations only for unchanged case
IDs and revisions. Copied portable source metadata alone never creates a link.
Changed or removed cases do not inherit links; baselines and executions are not
copied.

The child revision is durably bound to its original publication parent, including
an omitted/null parent. Retrying the same child with another or omitted parent
returns a conflict; an existing unparented import cannot be upgraded into trusted
provenance. Saving an unchanged document with its own revision as parent is a
read-only no-op: the document must already exist and no associations are added.
New saves without a parent retain ordinary immutable authored-suite behavior.
Atomic parent binding and source preservation were introduced in storage revision
131; current SQLite and PostgreSQL EvalStore implementations require revision 138,
which also supports reported evaluation evidence (132) and trials that several
workers claim (138). Custom EvalStore
adapters remain readable but cannot admit fresh eval work unless they implement
the fenced terminal-checkpoint contract and declare `trial_checkpointing = True`.
These authoring contracts
do not create provider, tool, environment, fixture, secret, or runtime
authority. New V3 drafts still default to one trial, one required pass, and
concurrency one; V1/V2 documents remain readable with that fail-closed policy.

### Developer dashboard: create and run an evaluation

For an ordinary project started with `cayu serve`, users do not need to write an
Evals-specific Python suite. Select a server-published target on the **Evals**
page and choose **New suite**. The full-page editor supports all 20 portable
check types, including configured model judges and structured judges:

1. name a reusable suite and set trials per case, required passes, maximum
   concurrency, and the per-trial timeout;
2. add, duplicate, remove, and select cases;
3. use the case’s **Input** tab for ordered user messages or a saved controlled
   multi-stage scenario; use **Checks** for sentence summaries that expand into
   typed fields, including distinct text and JSON equality;
4. define expected behavior with status, output, tool, memory, model-step, usage,
   token, and cost assertions, and optionally add a one-to-eight-criterion AI
   judge rubric using a current trusted server-published profile;
5. check current target and scenario readiness, save the reviewed immutable
   suite revision, and review the exact maximum candidate work, judge work,
   priced cost (when fully priceable), and execution profiles for either the
   full suite or an explicit subset;
6. launch the selected cases and follow the resulting durable run in the normal
   suite run pages.

Open **Edit suite** or a case’s **Edit case** link to revise an authored suite.
The original saved revision remains the parent of the next exact save; unchanged
captured cases retain their server-owned source links. An unconfirmed save locks
edits until **Retry exact save** confirms that same child and parent request.
Saving does not launch work. **Run saved revision** opens a separate launch review.
Drafts stay in memory; leaving a dirty editor asks for confirmation, and switching
specialists within the new-suite page retains each specialist’s draft.
Corpus suites remain read-only here; use the existing import tools in Settings.
A launch freezes an
`EvalSuiteSelectionV1`, so a subset always records the exact suite and case
revisions that were reviewed. A completed result can use the existing baseline,
comparison, JSON-report, and HTML-report workflow.

Editing a saved scenario immediately makes prior suite and launch readiness
stale. Save the new scenario revision, check and save the resulting suite
revision, and check launch readiness again before execution. Dirty scenario
work also locks case and suite transitions until the operator explicitly saves
or discards it, so changing views cannot silently lose a child-editor draft.
While a scenario operation is pending, the complete parent form remains locked
so a late response cannot be attached to a different case identity, draft, or
selection. Editable portable case IDs are not browser row identity: temporary
invalid or duplicate IDs do not move the active editor, change case selection,
or cross-wire in-progress scenario state while the operator corrects them.
Within suite authoring, an artifact override remains transient until **Prepare
fixture** embeds its reusable retained reference in the scenario. The scenario
cannot be saved into the suite, and parent transitions remain locked, until
every nonblank override has been materialized this way.

Simple-input cases in one selection execute together as one ordinary corpus
run. Each selected multi-stage scenario executes as its own restart-safe
scenario run because it has independent progress, approval, resume, and fixture
state. One launch response maps every selected case to its resulting run; mixed
selections therefore remain one user action without pretending that separately
recoverable scenarios share one runtime state machine.

Developer dashboard-authored suite launches execute the complete immutable trial
policy. Every admitted trial runs; Cayu does not stop early after enough passes
or failures. A case passes only when it reaches the required pass count and has
zero runtime errors, evaluator errors, unavailable required evidence, or
cancellations. The launch request must echo the reviewed exposure revision, so
changed execution profiles, pricing, selection, or work bounds force another
readiness check. Repeated assertion aggregates use trial pass rate against the
same required-pass rate; their metadata retains the mean per-trial graded score.
Simple cases share one run; each independently recoverable
scenario has its own run. All runs admitted by one suite launch share a durable
launch identity. Cayu partitions the reviewed concurrency ceiling across
durable lanes and leases at most one run in each lane, so the suite-wide cap
remains true across multiple coordinators without serializing independent work.
The browser
can author structured rubric, threshold, permitted evidence, and public or
server-held private reference identity, but it cannot create a provider,
credential, judge application, privacy policy, or private-reference content.
Only profiles and private-reference identities published for the selected
target are selectable.

Preflight keeps candidate and judge work separate. Candidate trials and maximum
model steps are always explicit. Runtime token and cost limits are post-observation
stop thresholds: one provider completion may cross them, so Cayu never presents
those thresholds as exact candidate maxima. Candidate token exposure remains
unavailable until the selected execution profile publishes a reservation-backed
bound, and candidate cost reports `candidate_cost_not_hard_bounded` when a priced
but non-reserved threshold is configured. Judge token and cost settings are also
post-observation stop thresholds, so judge maxima remain unavailable even when
every selected judge profile is priced. Preflight reports
`judge_cost_not_hard_bounded` for complete pricing and
`judge_pricing_incomplete` when pricing identity is incomplete rather than
displaying an unenforceable maximum or zero.
Completed results retain each trial's observed candidate usage/cost evidence and
each rubric-string or structured judgment's observed judge usage/cost; unpriced
observations remain explicitly unavailable.

### Developer dashboard: calibrate an AI judge

After adding a structured judge, choose **Check suite**. A successful preview
returns the exact compiled rubric, reference, profile, implementation, and
evidence-policy identity. The rubric editor then exposes **Calibrate on fixed
evidence**:

1. provide an operator-declared source ID, known task, and candidate output,
   plus the fixed transcript only when the reviewed evidence selection requires
   one;
2. enter a human score from `0` to `1` for every criterion;
3. choose one to ten repeated judge calls and check the token/cost ceiling;
4. run calibration and inspect every typed criterion judgment, aggregate
   disagreement, pass/fail agreement, evaluator error, usage, and cost record.

`cayu eval calibrate` does the same from a terminal, through the same routes, with the fixed
evidence and labels in files; see [Curating evals from the CLI](#curating-evals-from-the-cli).

Calibration invokes only the isolated judge path. It never starts the candidate
agent, calls candidate tools, prepares fixtures, or creates environment effects.
Repeated trials therefore measure judge agreement and stability over one exact,
content-addressed operator-supplied evidence snapshot. The declared source ID is
part of that hash and preserves the operator's link to the source material; it
does **not** prove that the pasted evidence came from that source, measure
candidate reliability, or measure end-to-end task success. Same-model judging is never
silently chosen: the server publishes the candidate-route relationship, the
user must explicitly select the labelled profile, the profile must permit it,
and the preview and report retain the relationship.

Completed calibration reports are immutable and durable in the supported
SQLite/PostgreSQL eval stores. A retry with the same run ID and reviewed
definition returns an already-stored report without another judge call, including after a server
restart. This replay guarantee starts when the complete report has been stored.
There is no durable dispatch claim or checkpoint for partially completed judge
work before that publication. If a process stops, publication fails, or another
server process handles the same request before a report is stored, paid calls
may repeat even with the same run ID. Stronger recovery for that uncertain work
is separate future runtime work.

Public reference truth crosses the application
redaction boundary before persistence. Private reference content stays inside
the server-owned judge binding and is absent from the browser, portable suite,
calibration evidence, and report.

The protected HTTP contract mirrors the same review boundary:

- `POST /api/evals/suites/preview` canonicalizes an unsaved draft;
- `POST /api/evals/suites` saves the exact reviewed revision;
- `GET /api/evals/suites` and `GET /api/evals/suites/{revision}` list and load
  reusable immutable suites;
- `POST /api/evals/suites/{revision}/runs/preview` freezes and preflights a full
  or subset selection;
- `POST /api/evals/suites/{revision}/runs` admits that selection with an
  `Idempotency-Key`;
- `POST /api/evals/judge-calibrations/preview` compiles fixed evidence and human
  labels and reports exact judge work without execution;
- `POST /api/evals/judge-calibrations` runs the reviewed calibration or replays
  its already-stored report for the same run ID and definition;
- `GET /api/evals/judge-calibrations/{revision}` loads an immutable completed
  report.

These routes select existing server-owned application authority. They never
accept providers, secrets, tool implementations, environment objects, database
connections, or callbacks from the browser.

## Portable corpus documents

For versioned distribution of authored suites, scenarios, and input files, see
[benchmark packages](benchmark-packages.md). Packages resolve to the same Evals
contracts described here.

`EvalCorpusDocument` is Cayu's bounded, JSON-portable definition format for
reusable eval suites and cases. A document describes exactly one trusted
`target_key`. A runnable case contains only user-role text input; a captured-only
case uses `input: null`. Documents also contain bounded trial settings,
diagnostic source/pricing identities, an explicit evidence policy, and a closed
set of structural assertion specifications. It cannot contain a `CayuApp`,
provider/model/environment selection, import path, callback, raw session ID, or
runtime event payload.

Portable corpus schema version 6 adds structured-output field assertions to the
version 5 surface, which added application evaluators to the bounded
memory-attribution assertions of version 4 and the explicit immutable suite
trial policy of version 3. The assertion surface covers root and child terminal
status, final-output equality/containment,
[structured-output fields](#structured-output-field-assertions), tool
presence/order/count, bounded tool-argument/result JSON subsets, workspace-file
structure, artifact structure and explicitly retained public artifact text,
memory admission/provider-exposure ranges, model-step and token limits, recorded
usage, estimated-cost limits, trusted model judgments, and
[application evaluators](#application-evaluators). Cost assertions require a
`PricingProfileIdentityV1`; the identity fingerprints trusted pricing used
elsewhere and never embeds or authorizes a `PriceBook`. A `ModelJudgeAssertionSpec` remains data-only: it
carries a bounded rubric and rubric version, threshold, transcript-selection
flag, and trusted evaluator key. The target resolves that key to its local
trusted judge implementation at execution time. Each published result records
the resolved implementation revision, so the same portable corpus remains
reusable across trusted evaluator rollouts while comparisons still reject
different judges.

Corpus documents are definitions, not executable application configuration.
Parsing one never imports project code or invokes a provider, tool, environment,
hook, or runtime. A trusted caller resolves `target_key` to local application
bootstrap code. Captured source identity remains diagnostic provenance; fresh
execution records its own target release and AppManifest and does not pretend
that the source application is reproducible or unchanged.

Use the `.create(...)` factories for `EvalSuiteSpec`, `EvalCaseSpec`, and
`EvalCorpusDocument`. They validate and canonicalize their inputs and compute
`sha256:` content revisions. Suite revisions cover reusable suite settings;
cases reference suites by `suite_id`, so cases from independent corpus fragments
can be merged without rewriting suite membership. Case, suite, evidence-policy,
and corpus revisions change whenever their covered content changes;
`assertion_spec_revision(...)` provides the same identity for one assertion.
Every suite must contain at least one case. A fresh-execution suite cannot mix
runnable and captured-only cases; captured-only suites remain valid definition
and publication shapes but are rejected by fresh-run admission until runnable
input is authored.

`eval_corpus_to_json(...)`, `eval_corpus_from_json(...)`, and
`load_eval_corpus(...)` enforce schema version 6 and Cayu's durable-JSON rules,
including duplicate-key, non-finite-number, integer-range, Unicode, and nesting
validation. Input is rejected before an unbounded read or decode. The hard
document limit is 8 MiB, with at most 64 suites, 1,000 cases, 64 assertions per
case, 0 to 16 messages per case, 262,144 input characters per case, 100 sequential
trials, and a 3,600-second per-trial timeout. A single user message can fill the
case input budget without changing the original turn boundary.
Each suite may expand to at most 10,000 published assertion results across its
cases and trials, matching the boundary of the one-suite execution result. A
multi-suite corpus may exceed that aggregate because suites execute and publish
independently; inspection reports the complete corpus-wide count without
materializing result graphs.
Unknown fields and assertion kinds fail closed; schema version 6 has no
prior-version compatibility loader.

A case may declare a [workspace fixture](#workspace-fixtures) as `workspace`:
`{"repository": "<registered source>", "revision": "<full commit id>",
"files": {"<path>": "<text>"}}`. The field is optional and omitted when absent,
so cases without one keep their revisions, and it is part of the case revision
when present. The fixture names a source but carries no path or credential; the
trusted target's application resolves the name.

### Numeric tool arguments

Use a separate portable check when a tool argument represents a quantity.

```python
from cayu.evals import ToolArgumentNumericAssertionSpec

check = ToolArgumentNumericAssertionSpec(
    id="rate", tool_name="submit", occurrence=1, argument="answer",
    value="74.8", unit="%", tolerance="0.1",
)
```

The first finalized argument named `answer` on the selected call can be a JSON
number or a whole decimal string. A declared unit (letters or `%`) may be omitted
or appended once, case sensitively, with optional whitespace. No conversion is
performed. Here `74.80%`, `74.8` and `74.9 %` pass. Without `tolerance`, the
decimal value must match exactly. Tolerance is an inclusive absolute difference
in the same units. Without `unit`, suffixes fail.

Use digits with an optional leading sign and an optional fractional part after
a decimal point. Text with grouping separators, currency prefixes, exponents
or surrounding prose fails. An ordinary JSON subset still compares strings
exactly. Missing or redacted evidence follows the same rules as a subset check.

### Safe tool argument and result assertions

`ToolArgumentsContainAssertionSpec` selects one call by exact registered tool
name and one-based `occurrence`, then checks that its finalized public arguments
contain a bounded expected JSON object. `ToolResultContainsAssertionSpec` uses
the same stable selection but is admitted only when the trusted target enables
public-safe result retention. In the Developer dashboard these are **Tool arguments
contain JSON** and **Tool result contains JSON**; they are available in new
evaluations, suite edits and duplication, and captured-session promotion.

```python
from cayu.evals import ToolArgumentsContainAssertionSpec, ToolResultContainsAssertionSpec

arguments = ToolArgumentsContainAssertionSpec(
    id="search-query",
    tool_name="search",
    occurrence=1,
    expected_subset={"query": "cayu", "filters": {"team": "runtime"}},
)
result = ToolResultContainsAssertionSpec(
    id="search-succeeded",
    tool_name="search",
    occurrence=1,
    expected_subset={"structured": {"status": "ok"}, "is_error": False},
)
```

Object matching is recursive subset matching: extra actual object keys are
ignored. Arrays are positional and require equal length. Strings, booleans,
and null compare by exact JSON kind and value; finite JSON numbers compare by
their exact decimal value, so `1` and `1.0` match but `true` and `1` do not.
There is no regex, JSONPath, executable predicate, schema evaluator, or
unbounded deep equality. Expected and retained values are limited independently
to 16 KiB, 24 levels, and 1,024 nodes (larger values are retained with an
explicit `truncated` state); each trial retains at most 256 ordered call
identities. Tool-result subsets may select only `content`, `structured`, and
`is_error` and must select at least one of them.

The standard policy retains finalized tool arguments because they already cross
Cayu's public runtime event boundary. It does not retain tool results. A trusted
application owner may opt into public-safe result evidence with
`EvaluationEvidencePolicySpec.create(include_tool_results=True)` on the target;
HTTP and browser callers cannot grant that authority. Cayu applies the
application secret-redaction boundary before either value becomes portable and
never falls back to raw transcript arguments or unrestricted runtime results.

Outcomes keep the reason exact. A missing selected occurrence is a conclusive
`failed`; a present value that does not contain the subset is also `failed`.
Unsupported capture, unavailable terminal evidence, malformed retained data,
incompatible call identity, cardinality overflow, truncation, and redaction on
an expected path are distinct `unavailable` observation states. Redaction on an
unselected extra field does not prevent a safe comparison. These states and the
bounded safe actual value are the same in SDK/HTTP results, Developer dashboard
drill-down, CLI, and JSON/HTML reports.

### Structured-output field assertions

`StructuredOutputFieldAssertionSpec` checks one field of a run's structured
output, selected by an [RFC 6901](https://www.rfc-editor.org/rfc/rfc6901) JSON
pointer. For an agent session it reads the last structured output the root
session validated in its current run, the events after its last start or
resume, so an earlier run of a resumed session never counts; for a
`WorkflowEvalTarget` it reads the structured output the result projector
returned. This case checks that a verifier settled on `"confirmed"`:

```json
{
  "id": "verdict-confirmed",
  "kind": "structured_output_field",
  "pointer": "/verdict",
  "operator": "equals",
  "value": "confirmed"
}
```

The same spec in Python is
`StructuredOutputFieldAssertionSpec(id="verdict-confirmed", pointer="/verdict",
operator="equals", value="confirmed")`.

| `operator` | `value` | Passes when the field |
| --- | --- | --- |
| `equals` | any JSON value | equals the value exactly |
| `in` | non-empty array | equals one of the array's values |
| `exists` | none | exists |
| `matches` | pattern string | contains a match for the pattern |
| `gt`, `gte`, `lt`, `lte` | number | is a number greater than, at least, less than, or at most the value |

Equality compares JSON kind and value: object keys must match exactly, arrays
are positional, and numbers compare by exact decimal value, so `1` equals `1.0`
but `true` does not equal `1`. A field of a type the operator cannot compare,
such as a string for `gt`, fails. The pointer `""` selects the whole output; a
segment selects an object member or a zero-based array index, with `~0` and
`~1` escaping `~` and `/`.

`matches` searches the field with Python regular-expression semantics but
accepts only a subset that runs in linear time, because corpus patterns are
untrusted: literals, `.`, bracket classes, `\d \w \s` and their negations,
`\n \r \t \f \v`, escaped punctuation, `^`, `$`, `(...)`, `(?:...)`, `|`, and the
quantifiers `* + ? {m} {m,} {m,n}` (lazy forms included). Backreferences,
lookaround, inline flags, `\b`, and possessive quantifiers are rejected. A
pattern is at most 256 characters and may expand to at most 512 matching
instructions, and a field longer than 4,096 characters is not searched.

The pointer, operator, and value shape are validated when the spec is built, so
`cayu eval validate`, server corpus import, and run admission reject a malformed
pointer, a missing or misshapen value, or an unsupported pattern before any
candidate runs. The pointer is at most 1,024 characters, and the value at most
4 KiB, 24 levels, and 256 nodes.

Outcomes keep the reason exact:

- **Passed or failed.** The pointer resolved and the comparison was conclusive.
  The published `PublishedStructuredOutputFieldDetail` records
  `observation_state: "available"`, the comparison result, and the observed
  value when its compact JSON is at most 1 KiB; a larger value is still compared
  but not published.
- **Failed, `unresolved`.** The output validated but the pointer selects
  nothing.
- **Unavailable.** `not_validated` means the root session's current run
  validated no structured output, or the workflow projector returned none. `redacted` means
  the application's secret redaction hid a key on the path or the value being
  compared. `limit_exceeded` means the output exceeded the 256 KiB evidence limit
  or a `matches` field exceeded 4,096 characters. `unavailable` means root
  evidence was missing.

Cayu applies the redaction of the application that ran the trial before
comparing or publishing anything. Every trial publishes each field's pointer,
value, and observation again; a field counts its pointer, its value, and 1 KiB
for the observation against the suite's published assertion-detail budget, which
it shares with [application evaluators](#application-evaluators). The spec's content revision covers the
pointer, operator, and value, so changing any of them is an assertion-contract
change for comparisons. The Developer dashboard does not author this kind yet;
write it in corpus JSON or Python.

The schema belongs to the application, not the corpus. An agent target asks for
structured output in its trusted request base, and every case runs with it:

```python
from cayu import RunRequest
from cayu.context import StructuredOutputSpec
from cayu.evals import CorpusTarget

verifier_target = CorpusTarget(
    key="verifier",
    app=app,
    request_base=RunRequest(
        agent_name="verifier",
        messages=[],
        structured_output=StructuredOutputSpec(name="verdict", json_schema=VERDICT_SCHEMA),
    ),
    application_release_id="verifier-2026-10-30",
)
```

Published details record `structured_output_revision`, the revision of the
requested `StructuredOutputSpec` (schema, name, strategy, retries, and repair
prompt) as the run's execution profile identifies it, or `null` when the target
requests none. It is part of the assertion comparison contract but not the
corpus revision, so changing the schema makes results incomparable even when the
corpus is unchanged. A `WorkflowEvalTarget` projects structured output through
its result projector and rejects a request base that asks for it, and an
external-process target rejects it because its provider accepts neither tool
definitions nor a native schema. Python suites can use the assertion through
`compile_assertion_spec` on cases whose requests ask for structured output, and
saved trajectories can be scored with `project_assertion_evidence_view` and
`evaluate_assertion_spec`.

### Application evaluators

Some checks belong to the application, such as comparing a numeric answer with a
reference value inside a tolerance, or applying the application's own rules to
a verdict. Register the check once on the trusted target as an
`ApplicationEvaluator`, then reference it from corpus data by key:

```python
from collections.abc import Mapping
from decimal import Decimal

from cayu.evals import (
    ApplicationEvaluator,
    ApplicationEvaluatorAssertionSpec,
    EvalAssertion,
    EvalAssertionResult,
    EvalContext,
)


class AnswerCheck(EvalAssertion):
    def __init__(self, params: Mapping[str, object]) -> None:
        self.expected = Decimal(str(params["expected"]))
        self.tolerance = Decimal(str(params.get("tolerance", 0)))

    @property
    def reads_final_output_only(self) -> bool:
        return True

    async def evaluate(self, context: EvalContext) -> EvalAssertionResult:
        output = context.structured_output
        if not isinstance(output, dict):
            return self.unavailable("No structured answer was retained.")
        observed = Decimal(str(output["answer"]))
        metadata = {"expected": str(self.expected), "observed": str(observed)}
        if abs(observed - self.expected) <= self.tolerance:
            return self.passed("The answer is within tolerance.", metadata=metadata)
        return self.failed("The answer is outside tolerance.", metadata=metadata)


answer_check = ApplicationEvaluator(
    key="answer-check",
    implementation_revision="sha256:...",  # declared by the application
    factory=AnswerCheck,
)
assertion = ApplicationEvaluatorAssertionSpec(
    id="answer-correct",
    evaluator_key="answer-check",
    params={"expected": 42.75, "tolerance": 0.005},
)
# Pass application_evaluators=(answer_check,) to CorpusTarget or WorkflowEvalTarget.
```

The corpus carries only the key and a JSON object of parameters, limited to
16 KiB, 24 levels, and 1,024 nodes. It cannot name an import path, callable, or
evaluator revision. Compilation resolves the key on the trusted target and calls
the factory once per assertion with a copy of the parameters. An unknown key
fails compilation before any candidate runs, in `cayu eval run --corpus`,
`cayu eval validate CORPUS TARGET`, server corpus import, and run admission. A
factory that raises or returns something other than an `EvalAssertion` also fails
compilation; the error names the key, the assertion ID, and the exception type
only. Every validation, import, admission, and run compiles the corpus again, so
keep factories deterministic and free of side effects.

The built assertion receives the same `EvalContext` as any Python assertion.
`context.structured_output` gives the workflow's projected answer or the agent's
last validated answer in the root session's current run. Direct Python evals
retain it as `trial.structured_output` unless you set `retain_final_output=False`.
Both `context.has_structured_output` and `trial.has_structured_output` distinguish
an explicit JSON null from a missing answer. Published corpus trials omit the
raw structured answer.
`context.final_output` remains the text response, which can be empty for
structured answers. Cayu honors the assertion's
`reads_final_output_only`, `evaluates_failed_session`, and `required_probes()`,
and publishes its result under the spec ID and the spec's content revision.

`implementation_revision` is the application's declared `sha256:` identity for
the evaluator, because Cayu cannot fingerprint Python behavior: change it
whenever the evaluation logic changes. Published results record it in
`PublishedApplicationEvaluatorDetail`, along with the parameters and, for passed
or failed outcomes, the evaluator's message (at most 2,048 characters and 4 KiB
of JSON) and metadata (a JSON object of at most 4 KiB) after the redaction of the
application the trial ran in. Metadata keys starting with `cayu.` are reserved and
removed. Every trial publishes the parameters and the observation again, so a
suite's application evaluators and
[structured-output field assertions](#structured-output-field-assertions) share
one published assertion-detail budget: evaluator parameters plus the largest
observations, and field pointers and values plus 1 KiB per observation, times
the suite's trials, may not exceed 12 MiB of compact UTF-8 JSON, or the corpus is
rejected when it is built, before anything runs. Tool-argument and tool-result
subsets are not counted toward it.
`source_files_revision(root, include)` computes `implementation_revision` from the
evaluator's source files; see
[Application-owned workflow targets](#application-owned-workflow-targets).
A graded result keeps its score and threshold; without a threshold, only a score
of 1.0 passes. An exception, an oversized observation, or an invalid result is
an `error` that still records the evaluator identity. Comparisons treat a
different implementation revision as an assertion-contract change, while the
corpus revision stays the same, so one corpus can be reused across evaluator
rollouts without mixing their results.

Paths that rescore saved evidence without a trusted target, such as
`evaluate_assertion_spec`, captured-session scoring, saved workflow captures,
and benchmark rescoring, reject application evaluators. The Developer dashboard
does not author them yet; write them in corpus JSON or Python.

### Portable workspace and artifact assertions

`WorkspaceFileAssertionSpec` checks one canonical relative POSIX path for
presence or absence. A present-file expectation may also require minimum and
maximum byte size and an exact lowercase SHA-256 digest. The portable path has
no glob, directory walk, absolute root, parent traversal, platform alias, file
permission, owner, timestamp, or executable predicate.

`ArtifactAssertionSpec` selects artifacts owned by the current session or
current environment. It can filter by exact filename, content type, and byte
range; optionally require a whole-artifact SHA-256 digest or bounded text; and
enforce a minimum and optional maximum matching count.

```python
from cayu.evals import ArtifactAssertionSpec, WorkspaceFileAssertionSpec

workspace_output = WorkspaceFileAssertionSpec(
    id="workspace-report",
    path="output/report.json",
    minimum_bytes=1,
)
artifact_output = ArtifactAssertionSpec(
    id="published-report",
    scope="session",
    filename="report.json",
    content_type="application/json",
    min_count=1,
    max_count=1,
)
```

Both kinds are available in **Evals → New suite**, saved-suite editing and
duplication, imported/exported corpus JSON, and captured-session promotion. No
Python assertion class is required. The Developer dashboard supplies expectation values;
the trusted target continues to own the app, environment, stores, redactor, and
evidence policy.

Workspace evidence is always structural. Cayu reads only the declared paths
under a fixed 1 MiB ceiling and retains presence, exact total size, and a digest
only when the complete object was read. Raw workspace bytes never enter the
portable evidence, result, store, API, report, or browser. A partial read cannot
stand in for a whole-file digest. Application-owned Python code may still use
`WorkspaceFileContains` when a private content predicate is appropriate; that
assertion is deliberately not portable or browser-authored.

Artifact listing is restricted at the store to the current session or
environment and only structurally matching candidates are retained. Cayu reads
artifact bytes only when a declared digest or text check needs them. Reads are
bounded to 1 MiB. Unsupported media, invalid UTF-8, truncation, redaction,
malformed store output, or an unavailable read produces an unavailable
observation rather than a candidate mismatch. Portable details omit artifact
IDs, store/session/environment identities, timestamps, arbitrary metadata, and
binary content.

Artifact text is off by default. A trusted application owner may enable it on
the execution profile with
`EvaluationEvidencePolicySpec.create(include_artifact_text=True)`; HTTP and
browser input cannot grant that authority. Only supported textual media are
decoded, only a complete bounded object is eligible, and the application
redactor runs before at most 64 KiB of text becomes portable. A suite containing
`text_contains` is rejected during compilation and reported not ready in
the Developer dashboard when the selected profile does not publish that exact policy.

Captured-session quick-adds use only complete retained observations and label
them as observed drafts, not truth. When a production trajectory did not retain
a path/scope, or retained it incompletely, the Developer dashboard creates an explicit
editable expectation instead of inventing an observation. Fresh execution then
captures exactly the probes required by that reviewed assertion.

### Memory assertions and correct-use judging

`MemoryAttributionAssertionSpec` is the portable deterministic check for
runtime-proven memory structure. It requires complete bounded attribution and
can constrain admitted-item and proven provider-exposure counts independently
within the fixed capture envelope (0–1,000 admitted items and 0–100 exposure
records per trial).
Truncated, unavailable, contradictory, or indeterminate exposure evidence is
`unavailable`; it is never converted into a failed count comparison. Session
aliases are public-safe correlation aids, not stable case or expectation
identity, and the assertion never matches on them.

```python
from cayu.evals import MemoryAttributionAssertionSpec

memory_reached_provider = MemoryAttributionAssertionSpec(
    id="memory-reached-provider",
    min_admitted_items=1,
    min_provider_exposures=1,
)
```

Ordinary users do not need this Python form. In **Evals → New suite →
Evaluate memory**, choose **Require memory exposure** to add the same structural
contract. When promoting a completed production session, quick-add freezes only
complete observed counts; otherwise it creates no false observed claim.

Structural exposure does not prove correct use. Choose **Add reference-backed
judge**, replace the deliberately blank fact with trusted reference truth, and
review the `memory-use` rubric. Its three default criteria score agreement with
the reference, relevant grounded use, and avoidance of unsupported
memory-derived claims through the existing structured-judge system. The target
must publish a trusted judge profile that permits final-output and
public-reference evidence; the browser cannot create provider, credential,
privacy-policy, or private-reference authority. A judge score still does not
prove that memory caused the result—the same answer may have been possible
without memory.

Results therefore present three explicit claims:

- **Structural** shows admission, provider exposure, completeness, limitations,
  and bounded source-tree evidence.
- **Semantic use** shows only an admitted `memory-use` structured judgment bound
  to trusted reference truth.
- **Causal contribution** remains not established for an ordinary run and
  requires a paired memory intervention experiment.

This separation applies equally to a newly authored fresh session and a
promoted production session. Tool-call, tool-argument/result, process, output,
and memory assertions can be combined in one case when the expected behavior
includes searching the right source, calling the right tools, and reaching the
right end state.

### Portable lifecycle, approval, and child assertions

`ProcessEventAssertionSpec` requires or forbids one decision-useful runtime
fact with bounded minimum and maximum counts. `ProcessEventsInOrderAssertionSpec`
is the advanced protocol form: Cayu filters the root session's ordered event
record to the fact kinds named by the assertion and then requires the complete
filtered sequence, including duplicates, to match exactly. Other runtime events
do not affect that selected protocol check.

```python
from cayu.evals import ProcessEventAssertionSpec, ProcessEventsInOrderAssertionSpec

approval_required = ProcessEventAssertionSpec(
    id="approval-required",
    event="tool_approval_requested",
    min_count=1,
)
approval_not_denied = ProcessEventAssertionSpec(
    id="approval-not-denied",
    event="tool_approval_denied",
    min_count=0,
    max_count=0,
)
approval_protocol = ProcessEventsInOrderAssertionSpec(
    id="approval-protocol",
    events=(
        "tool_approval_requested",
        "tool_approved",
        "tool_call_started",
        "tool_call_completed",
    ),
)
```

The closed vocabulary covers session started, resumed, awaiting-input,
completed, failed, interrupted, and limit-reached facts; tool started,
completed, failed, and blocked facts; approval requested, approved, denied, and
expired facts; structured-output validated and failed facts; and the budget
limit-reached fact. Portable input cannot name custom events or internal event
strings and cannot inspect raw payloads, approval IDs, actors, reasons, policy
metadata, or secrets. Direct Python `EventOccurred` remains available for
application-owned specialized assertions, but it is intentionally not a
portable Developer dashboard or corpus contract.

Process evidence retains at most 4,096 allowlisted facts. Missing root evidence
and bounded prefixes are `unavailable`, never a pass or candidate mismatch.
Exact ordering applies only within an ordinary root session. A typed workflow
target projects the workflow's causally ordered child closure in durable lineage
order. `ChildStatusAssertionSpec` separately
supports completed, failed, and interrupted direct children; incomplete child
tree capture remains unavailable. The Developer dashboard can author all three contracts
for a new suite or captured-session promotion, and SDK, stores, result
presentation, CLI, comparison, and JSON/HTML reports consume the same evaluator
and safe published details.

Captured-session quick authoring uses only complete process evidence. For a
trace longer than the 256-event order contract, it selects whole observed event
kinds whose complete filtered occurrence sequence fits the bound; it never
truncates one kind or substitutes generic events. When evidence is incomplete
or no exact observed sequence is representable, the Developer dashboard labels the action
`Add expectation` and creates an editable explicit draft instead of claiming
the default was observed.

### Trusted corpus execution

A corpus deliberately contains no executable application authority. Local SDK
and CLI execution resolves that authority from the project-owned eval target:

```python
from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.evals import CorpusTarget, EvalPlan, EvaluationEvidencePolicySpec, ModelJudgeAssertionSpec, ModelJudgeTarget


def build_eval() -> EvalPlan:
    app = build_app()
    judge_app = CayuApp()
    judge_app.register_provider(build_judge_provider(), default=True)
    judge_app.register_agent(AgentSpec(name="quality-judge", model="judge-model"))
    judge = ModelJudgeTarget(
        key="quality-judge",
        app=judge_app,
        agent_name="quality-judge",
    )
    quality_assertion = ModelJudgeAssertionSpec(
        id="answer-quality",
        evaluator_key=judge.key,
        rubric="Score correctness and usefulness.",
        rubric_version="quality-v1",
        threshold=0.8,
        include_transcript=False,
    )
    # Include quality_assertion in the authority-free EvalCaseSpec.
    return EvalPlan(
        corpus_target=CorpusTarget(
            key="refund-agent",
            app=app,
            request_base=RunRequest(
                agent_name="refund-agent",
                messages=[],
                max_steps=12,
            ),
            bootstrap_messages=(
                Message.text("system", "Follow the production refund policy."),
            ),
            application_release_id="refund-service-2026-08-06",
            evidence_policy=EvaluationEvidencePolicySpec.standard(),
            # price_book=trusted_price_book,  # required when the corpus uses cost assertions
            model_judges=(judge,),
        )
    )
```

`CorpusTarget` is immutable and defensively copies its request, bootstrap,
evidence-policy, limit, optional pricing, model-judge target, and
application-evaluator inputs. Its request base must have
no messages, session/parent/causal/task identity, prior redaction state, or
runtime authority. It may request structured output for every case, as
[structured-output field assertions](#structured-output-field-assertions)
describe; workflow and external-process targets reject that. Bootstrap messages are bounded
single-text-part system, user, or assistant messages. Trusted assistant text can
represent authored conversation history; tool calls, tool results, and provider
state remain disallowed. Portable corpus input remains user-only. Compilation produces exactly that
trusted bootstrap followed by the corpus's user messages; every trial then gets
a fresh runtime session and causal identity from the existing evaluator. The
trusted request base is capped at 64 KiB and the published AppManifest at 1 MiB.
Input is bounded both per case and across the fully compiled suite, including the
trusted bootstrap repeated for each case, so compilation cannot multiply one
large bootstrap into an unbounded working set. The compiled-suite ceiling is
8,388,608 input characters. A target may lower case, trial, timeout,
bootstrap, and input ceilings but cannot raise Cayu's hard limits. Concurrency
is different: the target publishes a finite per-run ceiling, but Runtime does
not impose a universal upper bound on the operator-selected value.
The target key and application release ID are public result identity: both must
cross the target app's workload-secret redaction boundary unchanged, or target
validation fails before provider dispatch.

### Agents whose answer waits for a person's approval

Some agents end every turn with a tool that waits for a person's approval, so a
person reviews each answer before it counts. A corpus trial of such an agent
stops at the approval and never reaches the answer the corpus checks. The
trusted target can declare an eval reviewer that plays that person in each
trial:

```python
from cayu.evals import ApproveAsProposedReviewer, CorpusTarget

target = CorpusTarget(
    key="answer-analyst",
    app=app,
    request_base=RunRequest(agent_name="analyst", messages=[], max_steps=12),
    application_release_id="analyst-2026-11-02",
    eval_reviewer=ApproveAsProposedReviewer(
        subject="answer-reviewer",
        max_approvals=3,
        # Only with a human review policy that names no dashboard_purpose:
        review_purpose="answer-review",
    ),
)
```

`ApproveAsProposedReviewer` approves each pending tool approval of the trial's
session as the agent proposed it, never with changed arguments, and records
`subject` as the resolver (`ResolutionActor(source="system")`). It approves at
most `max_approvals` calls per trial (up to 64). Under the application's human
review policy every decision needs the review the policy shows: the reviewer
inspects it as the recipient `subject` with `review_purpose` (by default the
policy's `dashboard_purpose`) and the optional `review_tenant`, and passes the
view's reference with its approval. The policy must authorize that context to
inspect and decide, and the review must be `permitted`; otherwise the reviewer
leaves the approval pending.

The reviewer's decisions are ordinary runtime facts, `tool_approval_requested`
and `tool_approved`, so approval and process assertions read them as they read a
person's. A corpus can never supply or switch on a reviewer: it exists only on
the trusted target. The reviewer acts only inside an eval trial: on the trial's
own root session, while the eval runner runs that trial, and only on a session
the runtime marked as an eval trial when it created it, which no request can
claim. Nothing a served application or the server's run and approval routes
call reaches it, so it cannot approve anything outside an eval. It works
wherever the target runs: `cayu eval run --corpus`, and the eval worker that
runs a target declared in `[tool.cayu.evals].targets` for `cayu cloud eval run`.
A workflow target's workflow settles its own sessions' approvals, an external
process target runs no tools, and a scenario decides each approval at its own
checkpoint, so none of those takes a reviewer. The reviewer approves every call
in every case of its target, so a case that expects a run to end waiting for
approval belongs on a target without one.

The reviewer is part of the target's identity. The result's
`target.eval_reviewer` names its policy, subject and bound, the HTML report
shows it, and the server's execution profile commits it. A result under a
different reviewer, or under none, is not comparable: comparison reports
`external_target_revision_mismatch`, the slot an application's execution
target uses.

A trial whose run still stops on a pending approval, because the target
declares no reviewer, the reviewer reached its bound, or the review policy did
not let it review the call, records `execution_failure_category="awaiting_approval"`,
and reports show `Candidate run: stopped awaiting approval.` Its events, usage
and output are kept. The run never reached its answer, which is not the
candidate's failure, so the stop never fails the candidate: when one of the
case's assertions fails on it, every assertion is `unavailable` and the trial is
`unavailable`. Checks that all hold on the stop still pass, such as one that the
agent asked for approval before a tool ran. A case with a model judge, portable
or Python and also one an application evaluator builds, is not evaluated on the
stop at all, so no judge spends a call on an answer the run never reached. A case that expects the stop is
scored on it as usual, failures included: one with a portable `process_event`
assertion requiring `session_interrupted`, a `process_events_in_order` assertion
that names it, or a Python assertion whose `evaluates_awaiting_approval` is
true, such as `SessionStatusIs("interrupted")` or
`EventOccurred(EventType.SESSION_INTERRUPTED)`. A session left waiting for an
approval by a failed continuation or a recovery, whose interruption records the
error, is not such a stop and keeps its ordinary outcome.

### Application-owned workflow targets

For configurable child capture limits, precise capture failures, and read-only
recapture/rescoring, see [Workflow capture and saved-attempt recovery](workflow-eval-recovery.md).
For large saved traces, [incremental workflow evidence](incremental-workflow-evidence.md)
provides bounded disk backing, explicit aggregate admission, and declared deterministic
consumers without repeating execution.

Trial JSON and HTML expose invocation health separately from command exit, timeout,
and cancellation observations. See [Operation outcome monitoring](operation-outcomes.md)
for evidence references, bounded counts, and typed HTTP integration.

`WorkflowEvalTarget` makes a `WorkflowBase` run—not one child agent session—the
candidate under evaluation. It reuses the same `EvalSuite`, corpus compiler,
assertions, scheduler, stores, reports, CLI, and server execution path:

```python
from cayu.evals import EvalPlan, WorkflowEvalExecution, WorkflowEvalResult, WorkflowEvalTarget


def build_execution(invocation):
    runtime = build_runtime_for_trial(invocation)
    return WorkflowEvalExecution(
        app=runtime.app,
        workflow=RefundWorkflow(runtime.app),
        close=runtime.close,
    )


def project_result(evidence):
    answer = evidence.completion_event.payload["answer"]
    return WorkflowEvalResult(final_output=answer, structured_output={"answer": answer})


workflow_target = WorkflowEvalTarget(
    key="refund-workflow",
    app=build_manifest_reference_app(),
    request_base=workflow_profile_probe_request,
    application_release_id="refund-service-2026-09-04",
    workflow_spec=RefundWorkflow.spec,
    implementation_revision="sha256:...",
    result_projector_revision="sha256:...",
    execution_scope_revision="sha256:...",
    workflow_factory=build_execution,
    result_projector=project_result,
)

# Add suite=direct_suite for direct Python/CLI execution, or omit it and pass a corpus.
eval_plan = EvalPlan(workflow_target=workflow_target)
```

The three `sha256:` revisions say which code produced a result. Compute one from the
sources with `source_files_revision` and pass it for each:

```python
from pathlib import Path

from cayu.evals import source_files_revision

ROOT = Path(__file__).resolve().parent.parent

revision = source_files_revision(
    ROOT,
    [
        Path(__file__),
        "evals/cases.json",
        "app.py",
        "pyproject.toml",
        "uv.lock",
        "agents",
        "prompts",
        "workflows",
    ],
)
```

Include the Agent's own code, not only the eval file. A revision of the eval file alone
stays the same when a prompt or a tool changes, so results of different code look
comparable. The lockfile covers the installed packages, Cayu among them.

A directory counts every file below it, prompts and other data as well as Python, except
`__pycache__`, compiled Python files and hidden files. Paths are relative to the root, so
another checkout of the same sources gives the same revision, and the order of the list
makes no difference. A missing path, a path outside the root, a symbolic link and a
directory with no files are errors. When some eval files are withheld from trials, such
as a host scorer's `evals/private`, name the eval files one by one instead of including
`evals`: a revision that covers a withheld file differs where the file is absent.

`close` brings a trial's work to rest, and the runner reads the application again
afterwards to check that nothing changed. To shut down an application built for one
trial, pass `release`: it runs after that last read, however the trial ended.

When each case is one request to one agent, `agent_run_eval_target` builds this target
from a function that returns a new application, so there is no workflow to write:

```python
from cayu.evals import EvalPlan, agent_run_eval_target

target = agent_run_eval_target(build_trial_app, key="agent-output", agent_name="assistant")
eval_plan = EvalPlan(workflow_target=target, suite=suite)
```

The agent's final text is the output the assertions read. A run that fails or stops for a
person fails the trial's workflow. Projects from `cayu new` use it for their own eval.

For an agent that answers with structured output, or whose run needs something prepared
for each trial, pass `structured_output` and `build_request`:

```python
from cayu import Message, RunRequest
from cayu.context import StructuredOutputSpec
from cayu.evals import EvalPlan, agent_run_eval_target


def build_request(invocation):
    facts = load_facts(invocation.case_id)
    return RunRequest(
        agent_name="assistant",
        messages=[Message.text("user", explain_prompt(facts))],
        max_steps=6,
        labels={"case": invocation.case_id},
    )


target = agent_run_eval_target(
    build_trial_app,
    key="agent-output",
    agent_name="assistant",
    structured_output=StructuredOutputSpec(name="verdict", json_schema=VERDICT_SCHEMA),
    build_request=build_request,
    implementation_revision=revision,
)
```

Each option works without the other. Assertions read the validated answer from
`context.structured_output`; it must be a JSON object. `context.final_output` stays the
agent's final text, which can be empty for a structured answer.

`build_request` gets the trial's `WorkflowEvalInvocation` (case ID, case messages, trial
number), never the case's assertions, and may be async. It is called once per trial, and
again if another worker takes the trial over, so return the same request for the same
invocation. The request is copied, so trials can't share one. What it leaves unset keeps
the trial application's run defaults. A case request's own `limits` and `max_steps` don't
reach the trial; the ones on the request `build_request` returns do.

The request's messages replace the case's. It may set `execution_deadline`, `target`,
`failover`, `environment_name`, `labels`, `metadata`, `max_steps`, `limits`,
`budget_limits`, `retry_policy` and `thinking`. It may also set `structured_output`, when
the target has none or the same one. Another agent's name, a different
`structured_output`, or any other field, such as `session_id`, `task_id` or
`tool_capability_ceiling`, refuses the trial with an error that names it. To limit an
agent's tools, register it that way in the function that builds the application. An
exception in `build_request` fails that trial with the exception's type, and the other
trials go on.

`implementation_revision` is a revision from `source_files_revision` and part of the
target's identity. `build_request` requires it, because the application's manifest can't
show that the function changed.

With either option, a run that ends without a valid answer is an `error` whose assertions
are not evaluated, so none can pass. The trial's `error` and
`failure_evidence.exception_types` name the reason:

| How the run ended | Name |
| --- | --- |
| Its answer still didn't match the schema, or was cut off by the output limit | `StructuredAnswerInvalid` |
| It completed with no answer, or with `null` | `StructuredAnswerMissing` |
| Its answer is valid but not a JSON object | `StructuredAnswerNotAnObject` |
| A run or budget limit stopped it | `AgentRunLimitReached` |
| It waits for a person's approval or input | `AgentRunWaitingForPerson` |
| Anything else, such as a provider, tool or environment failure | `StepError` |

A valid answer that a check finds wrong is a `failed` trial, not an `error`.

The factory is invoked exactly once per concrete case trial. Its input contains
only bounded case messages, public run/suite/case/trial identities, the
recovery-stable workflow run ID and idempotency key, and the target's bounded
application context; evaluator assertions and private evaluator state are not
exposed. The default `per_trial` scope requires a fresh application and workflow
instance for every trial. `shared` is opt-in, sequential only, and requires the
factory to return the same application/workflow pair. Every factory-returned
application must resolve the target's profile-probe request to the same exact
execution-profile fingerprint as the trusted target application. A per-trial
factory that rebuilds process-local providers, tools, policies, hooks, or
environments must give those components stable behavior identities when the
rebuilt instances are intended to be equivalent.

Workflow model judges use the retained child execution routes; the profile-probe
agent does not identify the candidate model. Both model-judge assertion types
check every observed model-start route, including retries and compaction, before
judge dispatch. Any route matching the judge is labeled `same_model` and requires
`allow_same_model=True`. Multiple routes are labeled `independent_model` only
when all are known and none matches. Missing route evidence or a workflow with no
model calls is `unknown` and withholds judging, even with same-model opt-in.
Withheld judgments publish an unavailable assertion and the observed relationship.

The root ID is deterministic for the target revision and concrete run/case/trial
slot. A replacement durable worker therefore re-enters the same workflow journal
and uses Runtime's existing attempt fencing and child-step recovery instead of
creating another retry/checkpoint system. Executable factories and projectors
remain in the registered Python target; corpus and server records retain only
their public behavior identity. Recovery checkpoints discard raw text,
structured output, transcripts, and trajectories after the bounded public
projection has been prepared.

The projector runs only after Cayu proves exactly one `workflow.completed` event
for the current durable workflow attempt. Its bounded typed result is bound to
that completion event and target/projector revisions. A missing, conflicting, or
superseded completion, invalid projector output, or failed/expired `close`
callback produces a stable error diagnostic and cannot publish candidate output.
Workflow attempt anchors record `root_hash_version`. New execution and saved-store
import anchors use `framed-v2`: SHA-256 starts with the UTF-8 bytes
`cayu.workflow-attempt-root.framed-v2` and a NUL byte, then hashes the canonical
durable JSON session followed by each complete EventRecord in journal order.
Each JSON value is prefixed by its byte length as an unsigned 8-byte big-endian
integer. Sequence numbers and every session/event field remain part of the hash.
Encoding uses one record at a time, so accumulated history has no single-document
ceiling; individual durable-record limits and explicit capture bounds still apply.
Saved anchors lacking this field use `document-v1`, the original canonical JSON
object containing `session` and `records`, with its original validation limits.
Recovery never reinterprets an old digest as the new format; unknown versions
are rejected. Both recovery and post-scoring revalidation use the saved version.

The retained root trajectory contains the workflow journal, complete admitted
child tree, aggregate child usage, workflow-wide tool/process evidence, and the
typed structured output. Workspace or artifact evidence fails unavailable when
multiple child environments make one unambiguous observation impossible.
Workflow case timeout and caller cancellation cover factory construction,
workflow draining, projection, evidence capture, and assertions; the optional
`close` callback then has its own positive, finite timeout capped at 300 seconds.
`max_concurrency` continues to bound concrete Evals trials, while application
factories remain responsible for the Runtime environments owned by one trial.

Before provider dispatch, `compile_corpus_suite(...)` revalidates the complete
corpus and matches its target key, evidence-policy revision, applicable trusted
PriceBook identity, selected suite, and trial/input/case/timeout ceilings. It
compiles the allowlisted assertions through the same portable assertion adapter
used by `compile_assertion_spec(...)`; there is no second evaluator. All cost
assertions in the selected suite share one
compile-time pricing binding, so the trusted PriceBook is validated and
fingerprinted once for the suite rather than once per assertion.

### External process targets

An external process target runs an immutable multi-file candidate body through
the same corpus, scenario, assertion, usage, publication, comparison, and
durable-worker paths as an ordinary Cayu agent. It is a generic runtime seam;
benchmark selection, hidden evaluator truth, promotion policy, and baseline
policy remain outside Cayu.

`ExternalBodyReleaseV1.from_directory(...)` content-addresses every relative
regular file and executable bit, the canonical private-runtime path and file,
launch protocol, and entrypoint.
Symbolic links, special files, more than 512 files, and bodies larger than 32
MiB fail before execution. `ExternalProcessTargetIdentityV1` independently pins
that body, the evaluator runtime, target implementation, runner, environment,
fresh-reset contract, and evidence policy. Changing any one produces a new
target revision. `ExternalTrialIdentityV1` then binds the native eval run,
target, corpus, suite, case, and trial number before dispatch. These identities
are published in `CorpusExecutionResult.external_trials`; comparison validates
their order and exact contract instead of inferring lineage from a container or
session name.

```python
from cayu import AgentSpec
from cayu.evals import ExternalBodyReleaseV1, ExternalContainerOperationAdapter, ExternalProcessModelProvider, ExternalProcessTargetIdentityV1, external_container_environment_revision

image = "registry.example/candidate@sha256:" + image_digest
body = ExternalBodyReleaseV1.from_directory(
    candidate_root,
    private_runtime_path="private_runtime.py",
    launch_protocol_revision=launch_protocol_revision,
    entrypoint=(
        "python3",
        "{body}/private_runtime.py",
        "{body}/agent.py",
        "{request}",
    ),
)
identity = ExternalProcessTargetIdentityV1.create(
    body=body,
    evaluator_runtime_revision=evaluator_runtime_revision,
    target_implementation_revision=target_implementation_revision,
    runner_revision=EXTERNAL_CONTAINER_RUNNER_REVISION,
    environment_revision=external_container_environment_revision(
        image=image,
        runtime="runsc",
    ),
    reset_contract_revision=EXTERNAL_CONTAINER_RESET_CONTRACT_REVISION,
    evidence_policy_revision=evidence_policy.revision,
)
operations = ExternalContainerOperationAdapter(
    identity=identity,
    body_root=candidate_root,
    state_root=external_state_root,
    image=image,
    runtime="runsc",
)
app.register_provider(
    ExternalProcessModelProvider(identity=identity, operations=operations),
    default=True,
)
app.register_agent(AgentSpec(name="external-candidate", model="cayu.external-process.v1"))
# Set CorpusTarget.external_process=identity and use this agent in request_base.
```

The reference adapter admits only digest-pinned images on Docker with `runsc`
or Kata. Each trial receives a fresh non-root container with no network, no
mounts, no Linux capabilities, a read-only root, bounded tmpfs, CPU, memory,
PID, input, output, and daemon-log limits, and no inherited host environment.
The body and sealed request are copied while the container is stopped. Runtime
resolved attachments remain digest-attested in that bounded request. Structured
scenario JSON and files cross the existing typed provider boundary; corpus
assertions, expected answers, judge references, evaluator credentials, and
private evaluator state do not.

`RunInputSpec.opaque_external_case_ref` provides a bounded, revisioned alias for
a private evaluator case. It is accepted only for a target with an exact
`external_process` identity. A candidate may receive that alias in the private
launch envelope, but Cayu neither resolves it nor treats it as evaluator truth.
Ordinary corpus targets reject opaque references before provider dispatch.

The container name and external-effect key derive from the exact trial revision,
not from a retry-specific provider attempt. The canonical resolved launch request
has a separate digest committed into the operation authority, recovery alias,
container labels, provider state, and terminal receipt. Reusing a trial identity
with a different request fails before another effect can be adopted. Provider
start keys are atomic aliases to that bound effect, and the recoverable preparation
phase is retained before an alias becomes visible. A local phase journal and
identity labels reconcile process loss before create, after create/copy, after
start, and after completion; identity drift and ambiguous daemon state fail
closed. The reference adapter does not silently rerun a completed exact trial.
After a proven completed, failed, OOM, or cancelled state, it atomically retains
the bounded identity-bound terminal receipt and removes the container; exact
recovery validates the retained authority and request before using that receipt.
Cancellation targets the same operation, and terminal states remain distinct as
`failed`, `unavailable`, `cancelled`, `unknown`, `incomplete`, or
`identity_mismatch` through native publication and comparison. Output previews
remain bounded while the trusted assertion path consumes the complete bounded
candidate output. Candidate-private usage is retained only as explicitly
untrusted diagnostic output; it does not enter Cayu's native usage, cost, or
budget accounting. A trusted outer adapter must provide authoritative accounting
evidence through a separately owned contract when that evidence is available.

Trial scheduling is the normal work-conserving corpus scheduler: repeated trials
from one case can occupy every configured concurrency slot while published
ordering stays deterministic. Use `SQLiteEvalStore` for restart-durable embedded
admission/publication and a durable runtime `SessionStore` for production
session recovery. The reference container state directory must also survive a
worker restart. SQLite fencing controls publication; exact trial-keyed container
reconciliation controls this external effect. Custom adapters must provide an
equivalent durable idempotency and reconciliation contract before claiming
restart-safe external execution.

Portable model judges deepen that same compiler rather than introducing a
scorer or plugin registry. `ModelJudgeTarget` binds one portable evaluator key
to a locally constructed `CayuApp` and registered specialist. The agent must exist
and be tool-free. Missing keys, invalid registrations, missing or ambiguous
provider resolution, and tool-bearing
registrations reject during compilation before the candidate provider is
called. The resolved implementation revision covers Cayu's model-judge execution
semantics, evaluator key, agent name, the judge app's complete public
`AppManifest`, and the exact secret-redacted agent specification, including its
system prompt, provider options, and thinking configuration. A trusted judge
rollout changes that resolved revision, not the portable corpus contract: the
fresh revision is published with the result and cross-revision comparisons are
incomparable. Deterministic specs do not resolve or invoke this authority.
`evaluate_assertion_spec(...)` and standalone `compile_assertion_spec(...)`
therefore reject a model-judge spec: executable resolution is available only
through an explicit trusted `CorpusTarget`.

### Structured rubric judges

`StructuredModelJudgeAssertionSpec` is the typed, reproducible judge contract.
It replaces one opaque scalar decision with one to eight stable criterion IDs,
canonical decimal weights that sum exactly to `1`, a short explanation and
score per criterion, and a Cayu-computed weighted aggregate. The model does not
choose the aggregate or pass threshold. Missing, duplicated, reordered, extra,
out-of-range, overlong, or otherwise malformed criterion output is an evaluator
`error` with no candidate score. Corpus validation also caps each suite's
worst-case public explanation expansion at 2 MiB of characters before execution,
so trials and criterion counts cannot turn individually bounded responses into
an unbounded or predictably unpublishable result graph.

Every structured assertion pins an exact public `JudgeProfileIdentityV1` from
`model_judge_profile(...)` or the target catalog's `judge_profiles`. The profile
contains only its safe label, provider/model route, implementation revision,
allowed evidence, privacy-policy identity, timeout/token/cost ceilings, and
same-model posture. It contains no credential, private provider option, raw
prompt, system prompt, or executable object. Compilation rejects a missing or
changed profile before candidate dispatch. Cayu never infers a judge from the
candidate route. If the configured judge resolves to the same provider and
model, the profile must explicitly set `allow_same_model=True`; successful
results then retain `candidate_route_relation="same_model"`.

```python
from cayu.evals import EvalJudgeEvidenceSelectionV1, ModelJudgeTarget, PublicJudgeReferenceV1, StructuredModelJudgeAssertionSpec, StructuredRubricCriterionV1, StructuredRubricV1, model_judge_profile

judge = ModelJudgeTarget(
    key="quality-judge",
    label="Quality judge",
    app=judge_app,
    agent_name="judge",
)
profile = model_judge_profile(judge)
rubric = StructuredRubricV1.create(
    id="answer-quality",
    criteria=(
        StructuredRubricCriterionV1(
            id="correctness",
            name="Correctness",
            description="The answer is factually correct.",
            weight="0.7",
        ),
        StructuredRubricCriterionV1(
            id="usefulness",
            name="Usefulness",
            description="The answer directly helps the user.",
            weight="0.3",
        ),
    ),
)
reference = PublicJudgeReferenceV1.create(
    id="refund-policy-answer",
    expected_facts=("The standard refund window is 30 days.",),
)
quality = StructuredModelJudgeAssertionSpec(
    id="answer-quality",
    judge_profile_key=profile.key,
    judge_profile_revision=profile.revision,
    rubric=rubric,
    reference=reference,
    threshold="0.8",
    evidence=EvalJudgeEvidenceSelectionV1(include_transcript=False),
)
```

Public reference answers/facts are portable but evaluator-only: execution sends
them to the judge, never to the candidate. They must also cross the candidate
application's workload-secret redaction boundary unchanged before execution.
Private truth uses
`PrivateJudgeReferenceTarget.create(...)` on the trusted server and places only
its `portable_identity()`—key, content revision, and privacy-policy identity—in
the corpus. Missing content, revision drift, policy drift, or disallowed
transcript/reference selection fails before dispatch. Private content never
enters corpus JSON or public results; criterion explanations are withheld for a
private-reference judgment so a judge cannot echo that truth through the result.
For public/no-reference judgments, explanations cross both the judge and
candidate applications' redaction boundaries and publish with an explicit
`available`, `redacted`, or `unavailable` state.

Structured judge calls remain tool-free and run in a private process-local
session store rather than the configured judge application's ordinary session
catalog. This keeps evaluator prompts—including private reference truth—out of
durable/control-plane session data even if cleanup fails. Calls run under the
profile's wall-clock, input-token, output-token, and total-token ceilings. Supplying both
`max_estimated_cost` and a trusted `PriceBook` adds a priced run budget that
rejects unpriced usage. Timeout, budget, provider, session, parser, and tool-call
failures are evaluator errors and never become a zero candidate-quality score.
The weighted aggregate remains exact decimal evidence. If an aggregate and
threshold are so close that the existing public float score envelope would
reverse their exact ordering, Cayu reports an evaluator configuration error
instead of publishing the wrong pass/fail result.
Successful judgments retain bounded observed judge model-step and token usage.
Profiles with trusted pricing also retain the exact currency-local estimated
cost and priced/unpriced step partition; profiles without pricing publish an
explicit unavailable cost state rather than an invented zero.
Suite-authoring schema V1 remains closed to deterministic kinds, including the
workspace and artifact structural contracts. Schema V2 carries the separately
versioned revision-free rubric/reference draft and immutable structured-judge
document contracts rather than admitting judge authority through V1.

`run_corpus_suite(...)` and corpus-mode
`run_eval_plan(...)` execute that compiled suite through `run_eval_suite(...)`,
bind the pre-dispatch corpus contract, and publish through
`publish_eval_run(...)`. A changed AppManifest during execution rejects the
result instead of publishing it under stale target diagnostics.

The returned `CorpusExecutionResult` contains the safe `PublishedEvalRun` plus
the fresh application release and complete bounded public `AppManifest`. The
manifest is diagnostic, not a reproducibility claim, and its fingerprint is
recomputed during validation. `corpus_execution_result_to_json(...)` and
`load_corpus_execution_result(...)` provide bounded deterministic JSON;
`render_corpus_execution_html(...)` renders only the published graph. Each trial
may include a Cayu-produced preview of the same app-redacted output evidence used
by its assertions: at most 16 KiB per trial and 2 MiB across a published run,
with explicit availability/truncation state, retained size, and retained-content
digest. The raw final output and omitted preview suffix are discarded before
publication. Neither format contains trajectories, session IDs, provider
payloads, exception text, credentials, or executable target objects.

`corpus_execution_compatibility(...)` is the typed precondition for later
regression comparison. It requires the same target key, corpus/suite/case/
assertion contract, evidence policy, and applicable pricing identity, while
deliberately allowing a different fresh application release and AppManifest.
It returns stable incomparable reason codes; it does not silently compare
different evaluation contracts. Scalar model-judge rubric text/version, threshold,
transcript selection, and evaluator key contribute to the assertion and corpus
revisions. The resolved implementation revision contributes only to the
published assertion binding, so a judge rollout leaves a portable corpus valid
while making cross-revision results incomparable rather than manufacturing a
score delta. Structured judges instead pin the exact public judge-profile
revision—including its implementation revision—in the corpus; a changed
profile therefore requires a reviewed corpus revision before another run.

Portable assertions consume one immutable `AssertionEvidenceView`, produced by
`project_assertion_evidence_view(...)` from a validated `Trajectory`. The view
contains only terminal statuses, bounded redacted final output, requested tool
names and counts, model-step/token counts, optional currency-local cost totals,
and the redacted structured output that structured-output field assertions
compare: the last output the root session validated in its current run, or a
workflow's projected output, at most 256 KiB. Schema version 6 also carries one versioned
`EvalMemoryAttributionEvidenceV1` section. That section retains bounded runtime
receipt/exposure attribution, exact lifecycle states and fingerprints,
deterministic root/descendant tree paths, optional HMAC session aliases, and
explicit completeness and limitation codes. It carries no raw recalled text,
prompt, provider body, embedding, unrestricted event, or arbitrary private
metadata. The rest of the assertion view carries no session, event,
interaction, provider, model, agent,
environment, payload, tool argument/result, or cost line-item identity. Child,
output, tool, model-step, and usage completeness are explicit; unavailable or
limit-exceeded evidence is never represented as a complete observation. The
public projector derives `root_evidence_available` from the durable root session,
so detached usage fields cannot make a rootless replay conclusive. The compiled
`EvalAssertion` adapter also preserves the existing explicit complete-synthetic
context contract used by direct assertions. Exact aggregate token counts use
Cayu's canonical nonnegative decimal-string JSON representation; counts above the
IEEE-754 safe-integer assertion ceiling remain lossless but are marked
`limit_exceeded` and cannot produce a scored usage assertion. This keeps every
numeric corpus field exact across Python, browser, and other portable JSON
boundaries. The serialized evidence view is
capped at 10 MiB, enough to retain every field at its declared character and
cardinality ceiling, including four-byte Unicode.

Fresh eval execution captures memory only after the exact terminal root and
bounded descendant trajectory are available. It uses the same runtime
projection as historical `trajectory_from_session(...)` promotion and performs
a second bounded read before closing the trial; a changed closure becomes
typed `closure_changed` unavailable evidence rather than choosing either read.
The resulting trial-owned section is also the section consumed by portable
assertions, so suite-partitioned effective bounds are not replaced by defaults
during assertion or captured-result preparation.
The eval policy retains at most 100 source records per trial and partitions
aggregate 32 MiB source-read and 8 MiB runtime-projection budgets across both
closure reads before trials dispatch, with per-trial ceilings of 4 MiB and
512 KiB. It separately partitions at most 10,000 retained source wrappers and
9 MiB of final serialized memory evidence across the complete run before the
first trial dispatches. Large suites therefore reduce descendant retention—or
retain only an explicit projection-limit result—instead of completing provider
work and then exceeding the published-result ceiling. Runtime truncation remains distinct
from an eval source or byte limit because the runtime does not expose which of
its own limits fired. A complete zero-record projection is the only state that
sets `proves_empty`; missing, read-failed, redacted, truncated, contradictory,
deleted, legacy, incomplete-tree, deadline, and closure-change evidence cannot
be interpreted as empty. Deletion is asserted only from positive terminal
source evidence, never inferred from an unavailable or truncated store read.
For exposures, that positive census is the set of runtime-authored assistant
model attempts for model steps that durably admitted automatic recall;
auxiliary context-compaction attempts are excluded, and repeated count/model
events for one assistant attempt are deduplicated by runtime attempt identity.
Selected/planned, prepared, dispatch-started, acknowledged, completed, and
indeterminate exposure states remain the exact runtime lifecycle values.

When cost evidence is requested, callers inject a trusted local `PriceBook`.
`pricing_profile_identity(...)` canonicalizes and fingerprints the validated
book together with Cayu's pricing-semantics version. The evidence and corpus
carry only that identity and bounded aggregate costs, never the book or its
provider/model line items. Reordering behavior-equivalent top-level price-book
entries does not change the identity; changing pricing content or Cayu's pricing
semantics does. Every corpus cost assertion must use one of the pricing
profile's advertised currencies, keeping the complete per-trial cost projection
inside the profile's 32-currency evidence bound.

`evaluate_assertion_spec(...)` and `evaluate_assertion_specs(...)` are the pure
portable evaluation boundary: they consume only an `AssertionEvidenceView` and
return the existing four-state `EvalAssertionResult`. `compile_assertion_spec(...)`
adapts one allowlisted spec to the existing `EvalAssertion` runner interface.
Callers inject the `CayuApp` redaction boundary, evidence policy, and optional
trusted local `PriceBook`; the runner projects one immutable evidence view and
shares it across every compiled assertion in the trial. Cost assertions may
share one trusted price-book source; the runner validates each distinct source
once per trial and rejects any change from its compilation-time fingerprint.
During a fresh run, the executing `CayuApp` is the authoritative redaction
boundary; the compiler-supplied app is used for offline replay. Existing built-in
assertions and compiled specs share the same decision functions, so a missing or
bounded-away observation is `unavailable`, while a complete observed negative is
`failed`. Tool-order assertions use model-requested transcript order;
tool-presence/count assertions use calls that actually started. Tool JSON
assertions select the same canonical started-call order, but read arguments
only from the matching finalized terminal event and results only from an
explicitly enabled public-safe result projection.

A portable model judge is intentionally online rather than part of that pure
evidence adapter. It receives the candidate task and complete bounded final
output after the candidate app's secret-redaction boundary; setting
`include_transcript=True` additionally sends the redacted transcript when its
rendered text fits the portable 262,144-character bound. Treat those values as
provider-bound data and apply the same privacy review used for any external
model call. Missing, truncated, or over-limit graded evidence is `unavailable`
and does not invoke the judge. Candidate text is delimited as untrusted data and
embedded closing delimiters are neutralized; the trusted judge agent receives
no tools. The internal `LLMJudge` audit record may contain the exact prompt and
raw judge output, but portable publication projects only the frozen rubric
contract, score/outcome, and a fixed safe diagnostic (`judgment_recorded`,
`evaluator_error`, or `evidence_unavailable`). It never publishes raw judge
output, rationale, provider/model identity, prompt, exception text, app, or
credentials.

`publish_eval_run(...)` is the only public result projection for a portable
corpus run. It matches the complete internal suite result back to the corpus and
produces a content-addressed schema-version-12 `PublishedEvalRun` containing
every case, trial, exact source-trial revision, assertion outcome, safe
structural detail, duration, and identity-free aggregate usage. Every trial also
retains the exact bounded memory-attribution section used during evaluation, so
JSON, SDK, CLI, HTML, and Developer dashboard readers do not need raw runtime events
to distinguish complete, truncated, and unavailable evidence. Captured-session
scoring embeds the same
section in `CapturedRunScoreV1`; fresh and captured publications therefore use
one memory evidence model and revision contract. CLI JSON and Developer dashboard
schemas preserve the complete section. HTML reports retain its bounded
classification, limitation, and lifecycle summary while explicitly directing
full record inspection to JSON. The current compact generic
result-comparison projection explicitly reports memory attribution as
`unsupported` rather than silently dropping or comparing it; repeated-trial
memory statistics belong to the dedicated comparison contract. Every complete
trial carries its exact aggregate
usage, and conclusive
usage-derived observations cannot exist without that summary. A publishable run
carries large aggregate counters in the same canonical decimal-string JSON
representation as Cayu's other aggregate usage surfaces. Cost observations are
published only when their allowlisted metadata exactly matches any retained
`SessionCostSummary`, including currency, total, and the priced/unpriced step
partition. The run carries the exact corpus, suite, case, evidence-policy,
applicable pricing-profile, trial-count, and timeout contract fixed before provider dispatch;
publication rejects an absent or different execution contract. Every internal
assertion result must also carry the exact corpus assertion revision it evaluated,
preventing publication under a different expectation. Final-output decisions are
carried as the shared evaluator's safe boolean observation. Trusted corpus
execution can additionally carry a bounded preview of that same redacted evidence;
direct publication without the runner-owned projection marks output unavailable
instead of copying `EvalTrialResult.final_output`. Tool-order
decisions are checked against the complete bounded order retained by evaluation;
only boolean matches and safe counts cross the publishing boundary.
Scalar model-judge results retain the bounded rubric and rubric version, threshold,
transcript-selection flag, evaluator key, implementation revision, continuous
score/outcome, fixed safe diagnostic, exact admitted judge profile and route,
and observed judge usage with priced cost or an explicit unpriced state. A valid
finite score is candidate evidence: the threshold decides `passed` versus
`failed`. Missing authority, judge configuration drift, provider/runtime failure,
an attempted tool call, incomplete accounting, an incomplete session, empty
output, or an invalid score is `error` with no numeric score; judge failure is
never converted into a candidate-quality failure.
Structured model-judge results retain the exact safe judge profile, route
relation, rubric/reference identities, evidence selection, canonical criterion
weights and scores, bounded explanation publication states, aggregate, threshold,
and fixed diagnostic. They never retain the raw prompt, raw judge response,
credentials, private options, or private reference content.
Trial, case, and run scores and statuses are rederived from the retained
published children. Public diagnostics use fixed Cayu-owned reason codes and
messages that distinguish assertion, lifecycle, evidence, and timeout failures
without copying raw exception text. Raw assertion metadata, raw final output,
trajectories, concrete session IDs, and provider/model identity are never copied.
Cost results require
the corpus pricing-profile fingerprint. The closed schema-v4 graph is bounded to
32 MiB and is the reporting, comparison, and CI substrate for portable corpus
execution; the lossless `EvalRun` does not cross that publishing boundary.
The publication model defines and enforces this boundary independently of execution.
A trusted corpus executor must construct the contract from its resolved local target;
the unconstrained Python runner cannot accept a caller-supplied publication contract.

## First-party runtime acceptance suite

For a clean installed-wheel setup and the companion approval/restart checks, see
[runtime qualification](runtime-qualification.md#choose-the-evidence-for-your-question).

Cayu ships an importable, hermetic target for exercising runtime-native evals
without relying on the caller's current working directory:

```bash
uv run cayu eval run cayu.evals.internal.runtime_acceptance:build \
  --case-timeout-seconds 30 \
  --output /tmp/cayu-internal-runtime-acceptance.json
```

The target builds the stable `cayu-internal-runtime-acceptance-v1` suite. Its
cases are:

- `tool_roundtrip` — tool arguments, result propagation, and final use;
- `workspace_roundtrip` — isolated write/read calls, results, and file content;
- `context_observability` — deterministic pressure estimates, provider token
  counts, and both reconciliation event families;
- `knowledge_tool_roundtrip` — search and read of one deterministic fact that
  is seeded pending and approved before the suite runs;
- `subagent_roundtrip` — a foreground direct child with an independent model
  script, completed-child evidence, and parent result use;
- `usage_accounting` — explicit positive model usage under a token ceiling;
- `budget_interrupt` — priced caller limits interrupt before a queued external
  side effect can run, with the complete interruption evidence scored directly;

Every independent workflow has its own named `ScriptedModelProvider`, selected
through `AgentSpec.provider_name`. An environment factory retained by the app
creates a separate temporary `LocalWorkspace` for every session, so a file from
one case cannot satisfy another case. The suite uses structural assertions only:
it reads no provider credentials, makes no network calls, consumes no external
sandbox quota, and does not use `LLMJudge`.

This first slice does not cover multi-phase approval resume, live-provider
promotion, browser behavior, `SIGKILL` recovery, provider billing
reconciliation, LLM-judged quality, or baseline release gating. Those require
different dependencies or release policy and should not be inferred from a
passing hermetic report.

Interrupted sessions remain outside the production terminal-evidence contract
used by promotion. A direct Python eval can nevertheless score an interruption
that it created itself: the runner must drain that fresh execution, and an
opted-in store must atomically match every emitted root event's durable
sequence and type, through the session's terminal event. Records after that
event, such as terminal hooks or an environment's cleanup, are outside the run. A mismatch
reports what differed: the event counts and the first differing sequence and
event type. Before payload hydration, built-in SQL stores apply bounded
counts and backend-specific working-set guards; evidence that passes those
guards is then checked against the same exact canonical record and total byte
limits used by every store.
Interrupted descendants are accepted only when their direct parent is proven
inside that fresh execution tree. Any mismatch remains `unavailable`;
arbitrary historical interrupted sessions never enter through this path.

## Built-In Assertion Areas

Current assertions cover:

- session status
- final output text
- transcript text
- event occurrence and absence
- tool call counts
- exact transcript tool-call order
- tool arguments
- tool result text
- model step and token ceilings
- estimated-cost ceilings with a supplied price book
- portable workspace file presence/absence, size, and whole-file digest
- portable artifact metadata, size, count, whole-object digest, and opt-in public text
- application-owned workspace content and artifact creation assertions

`MaxEstimatedCost` fails closed: if even one observed model step has no matching
price, its outcome is `unavailable` and the retained cost summary reports both
priced and unpriced coverage instead of treating the missing price as zero.

### Output-only assertions

An `EvalAssertion` can declare that it reads nothing but the run's final output by
overriding the `reads_final_output_only` property to return `True`. The built-in
`FinalOutputContains` and `FinalOutputMatches` assertions and the corpus
`final_output_equals` and `final_output_contains` specs declare it. The default is
`False`.

The declaration matters when a completed workflow's child evidence exceeds its
capture bounds: declared assertions are still scored from the workflow's projected
output, and every undeclared assertion is `unavailable`. Declare it only when
`evaluate` reads `context.final_output` or `context.structured_output` and no
events, transcript, usage, children, probes, or memory evidence.
On partial evidence those other fields describe only the workflow root, so an
assertion that reads them under this declaration can report a wrong result.

```python
from cayu.evals import EvalAssertion


class ExactAnswer(EvalAssertion):
    def __init__(self, expected: str) -> None:
        self.expected = expected

    @property
    def reads_final_output_only(self) -> bool:
        return True

    async def evaluate(self, context):
        if context.final_output.strip() == self.expected:
            return self.passed("Answer matched.")
        return self.failed("Answer did not match.")
```

See [workflow capture and saved-attempt recovery](workflow-eval-recovery.md) for the
partial-evidence rules.

## Workspace isolation

Cases in a suite run against the **same** `CayuApp`. Each case is a separate session, but it
shares the app's workspace unless you register the environment with an **environment factory**
(`register_environment_factory(...)`), which provisions a fresh environment — and a fresh
workspace — per session.

Because of this, `WorkspaceFileAssertionSpec`, `WorkspaceFileExists`, and
`WorkspaceFileContains` assert *"the file has this state in the workspace when
the case finished"*, **not** *"this case created it"*. With a single shared
environment, a file written by an earlier case can satisfy a later case's
workspace assertion. To make creation itself meaningful, register an
environment factory or give the case a [workspace fixture](#workspace-fixtures).
The portable assertion does not infer provenance from file presence.

A coding environment (`DockerCodingEnvironmentFactory`,
`BrokeredSandboxCodingEnvironmentFactory`, `SandboxCodingEnvironmentFactory`)
creates a fresh sandbox per session but copies every session in from one
source workspace, which a session binds for its whole run. Two trials that ran
at once in such an environment would refuse each other ("SyncBinding source
workspace ... is already bound by an active session"), so the runner refuses a
suite before its first trial when more than one trial without a fixture would
run concurrently in one of them, at the run's concurrency capped by its shared
`EvalExecutionCapacity`. Give those cases a workspace fixture, or run them with
`max_concurrency=1`.

### Workspace fixtures

A workspace fixture prepares each trial's workspace from data in the case: a
repository the application registered, a full commit id, and files written over
that commit.

```python
from cayu.evals import EvalCase, EvalSuite, WorkspaceFixtureSpec, run_eval_suite
from cayu.workspaces import GitWorkspaceSource

app.register_workspace_source(GitWorkspaceSource("payments", "/srv/checkouts/payments"))

suite = EvalSuite(
    id="verifier",
    cases=[
        EvalCase(
            id="refund-rounding",
            request=RunRequest(agent_name="verifier", messages=[Message.text("user", claim)]),
            workspace=WorkspaceFixtureSpec(
                repository="payments",
                revision="9f1c2e...",  # all 40 (or 64) hex digits
                files={"tests/test_claim.py": claim_test},
            ),
        ),
    ],
)
run = await run_eval_suite(app, suite, trials=2, max_concurrency=8)
```

`CayuApp.register_workspace_source(...)` registers a `WorkspaceSource` under
its name. `GitWorkspaceSource(name, repository)` checks revisions out of a local
Git repository (a working checkout or a bare mirror) that already holds the
commits cases name: it reads the revision's tree into a private index and writes
it out with the repository's own attributes and filters, leaving the
repository's HEAD, index and working tree untouched, and the checkout gets no
`.git`. Each Git command may run for `timeout_s` seconds (300 by default).
Sources are local preparation authority, so the app manifest doesn't list them.

`GitRemoteWorkspaceSource(name, url, mirror)` keeps a bare mirror of a Git
remote in the directory `mirror` and fetches what a case needs:

```python
from cayu.vaults import SecretRef
from cayu.workspaces import GitRemoteCredentials, GitRemoteWorkspaceSource

app.register_workspace_source(
    GitRemoteWorkspaceSource(
        "payments",
        "https://github.com/acme/payments.git",
        "/srv/cayu/mirrors/payments",
        credentials=GitRemoteCredentials(
            username=SecretRef(name="payments-git-username"),  # "x-access-token" for a GitHub token
            password=SecretRef(name="payments-git-token"),
            resolver=vault,
        ),
    )
)
```

On first use the source clones the remote into `mirror`, which must be absent,
empty or a bare repository. A checkout of a commit the mirror lacks fetches
every branch and tag, then the commit by its id if it is on none of them (most
hosts allow that; the commit is then kept under `refs/cayu/revisions/`).
`await source.refresh()` fetches branches and tags ahead of a run. The remote is
an `https://` URL (`http://` only on a loopback host), or a `file://` URL or
absolute path on this machine; it can't carry credentials, a query or a
fragment, and other transports are refused. `credentials` are vault references
(a `Vault` or `CredentialProxy` resolves them) sent only to an `https://`
remote. Each fetch resolves them and hands them to Git through its own
environment, read by an askpass helper, so they never reach a URL, an argument,
the mirror's configuration, a log or an error, and resolved values are scrubbed
from Git's output. Every clone or fetch writes into a new repository beside the
mirror that borrows the mirror's objects, so Git fetches only what the mirror
lacks. It runs for at most `fetch_timeout_s` seconds (600 by default) and may
write at most `max_fetch_bytes` (4 GiB by default) in at most
`MAX_GIT_REMOTE_FETCH_FILES` (100,000) files, whichever protocol the remote
speaks: Git's dumb HTTP protocol, which writes an object per file, is measured
as it runs. A fetch past a limit is stopped and removed, and only a fetch that
finished within them moves into the mirror: its objects as packs, each visible
only once whole (loose objects are packed first), then its refs. Fetches into
one mirror wait for each other, across processes too. Hooks, the host's Git
configuration, `~/.netrc` and credential helpers, redirects and automatic
garbage collection are off for every fetch. Checkouts then work as
`GitWorkspaceSource`'s do, from the mirror. Any other source subclasses
`WorkspaceSource` and implements `checkout(revision, destination)`.

For every trial, the runner checks the revision out into a new directory under
the system temporary directory, writes the fixture's files into it, and runs the
trial in the case's own environment re-sourced at that directory:
`factory.with_source_workspace(...)` builds the environment's configuration,
with the same `execution_profile_identity`, over the checkout, and that factory
serves the environment's name only inside the trial. The application's
registration, manifest and execution profile don't change, every trial gets its
own sandbox copied in from its own checkout, and no trial sees another trial's
writes, at any concurrency. The environment's source exclusions and toolchain
checks apply to each checkout as they do to its registered source, and the
session copies its changes back into the checkout as its `sync_back` policy
says. Workspace assertions (`WorkspaceFileAssertionSpec`, `WorkspaceFileExists`,
`WorkspaceFileContains`) read that checkout after the session ended. The
directory is removed after the trial's assertions have run, unless the session's
environment cleanup is retained for a finalize retry that copies back into it
(for example after a failed copy-back): then the checkout stays, with a warning
naming it, and can be removed once `drain_environment_cleanups()` has settled the
session. Preparing the checkout is the first step of the trial, so the case
timeout (`case_timeout_seconds`, or a corpus suite's `timeout_seconds`) covers it.

A fixture's `files` maps canonical relative POSIX paths to UTF-8 text: at most
256 files and 1 MiB in total, no path inside `.git`, no two paths that differ
only in case, and no path inside another written file. A file replaces one the
revision has at that path.

The runner refuses a suite before its first trial when a fixture names a source
the application didn't register, or the case's environment isn't created by a
factory that can take another source workspace (`EnvironmentFactory.source_workspace`
and `with_source_workspace`; see
[Environment factories](environment-factories.md#choosing-a-coding-backend)). A
trial whose checkout fails, for example because the repository doesn't have the
revision, fails before its session starts: `execution_status="failed"` with the
category `setup_failure`, and its assertions are `unavailable`. Workflow targets
build their own runtime per trial and reject cases with a fixture.

Every trial of a case with a fixture records it as `workspace`, a
`WorkspaceFixtureIdentityV1` with the `repository`, the `revision` and
`files_digest`, the `sha256:` digest of every written path and its content, in
`EvalTrialResult` and in the published `PublishedEvalTrialResult`. A corpus
case's fixture is part of its case revision, so changing its revision or files
makes the old and new results incomparable. `compare_eval_runs` names a direct
case whose trials ran on a different fixture in `incomparable_cases` and
`inconclusive_reasons`, compares neither it nor the run totals, and
`cayu eval compare` exits `2`. A direct case that ran under a different trial count or
minimum is reported the same way.

An authored suite's case (`EvalCaseDraftV2`, `EvalCaseDefinitionV2` and their V1
forms) takes the same optional `workspace`, which its corpus case carries when
the suite runs. Like a corpus case's, it is omitted when absent, so a case
without one keeps its revision. A scenario case can't have one yet: a scenario
trial that waits, for an approval say, resumes after a restart from its
checkpoint, and its fixture would be checked out afresh, without the changes the
trial had made.

#### A session's workspace as a fixture

[`cayu eval add-session`](#curating-evals-from-the-cli) and the server's
session additions give a runnable case the workspace its session started from,
when the session's environment recorded it. A coding environment records it
when its factory names the source its `source_workspace` is a checkout of:

```python
app.register_workspace_source(GitWorkspaceSource("payments", checkout_path))
factory = BrokeredSandboxCodingEnvironmentFactory(
    broker=SandboxBrokerClient.from_env(),
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    egress="public_web",
    workspace_repository="payments",
)
```

`DockerCodingEnvironmentFactory` takes `workspace_repository` too. As each
session binds, the environment asks Git for the commit at the checkout's HEAD
and whether the checkout has uncommitted changes outside the paths it excludes,
and records them in the `environment.binding.completed` event's
`bound_metadata` as `workspace_origin`: `{"repository", "revision", "clean"}`.
Nothing is recorded when the source workspace isn't the top of a Git checkout or
its HEAD has no commit. Reading the revision only reads the checkout, and a
failure to read it never fails the session.

The addition reads the session's first binding (a later turn binds a checkout
the session may already have written back into) and its plan says what it
found in `workspace`, with a plain `message`:

| `state` | The case |
| --- | --- |
| `captured` | gets `workspace: {repository, revision}`. `clean` is `false` when the checkout had uncommitted changes (or Git couldn't confirm it had none): the environment doesn't record them, so the case starts from the commit alone, and the message says so. |
| `unregistered` | names the source and commit, which the eval target's application (the one that runs the case) hasn't registered; the case is added without a fixture. Register the source and preview again to add one. |
| `unsupported` | names the source and commit, but the eval target runs a workflow, which builds its own runtime for each trial and takes no fixture; the case is added without one. |
| `unrecorded` | the session's environment recorded no revision; the case is added without a fixture. |

A scored capture doesn't run, so its plan has no `workspace`. The fixture is part
of the case's definition, so the reviewed plan's revision covers it. With
`--table`, `cayu eval add-session` prints the message on a `Workspace:` line; the
JSON output carries the whole plan. The same holds with `--application`, which
reaches a Cloud Agent's own server.

## Eval modes

The same suite/assertion surface supports several modes:

- **Deterministic** — drive the run with a `ScriptedModelProvider` (and fake tools). Hermetic,
  fast, and provider-free — ideal for CI. This is what the Minimal Example and most tests use.
  A scripted route has no price, so a production request with a cost budget
  (`budget_limits=[BudgetLimit.usd(5)]`) is refused before its first model call. Name the
  real route's provider and its usage dialect instead of patching the budget out:
  `ScriptedModelProvider(script, billing_provider_name="openai",
  usage_dialect=UsageDialect.OPENAI)` with the agent's model `gpt-5.6-luna` reads the
  script's usage as OpenAI's and estimates it at that model's price-book rates, so the
  budget is checked and recorded as in production. The session keeps the provider name
  `scripted`, and each estimate's billing evidence records
  `pricing_basis="scripted_test_estimate"`. A real route without a price still fails closed.
  Each scripted completion must then report usage, for example
  `ModelStreamEvent.completed({"usage": {"input_tokens": 1000, "output_tokens": 100}})`:
  a model step without usage can't be priced, so the budget stops the trial with
  `1 model step(s) have missing or invalid completion usage`.
  The same route gives a hermetic run a priced [run cost](#run-cost) when it is run with a
  `price_book`.
- **Integration** — run against real providers, tools, runners, and environments to check whether
  the agent actually solves the task and to capture real cost/latency/tool usage. Slower and
  optionally gated behind credentials.
- **Replay / regression** — persist a run's `Trajectory`, then re-run the assertions against it
  later to catch regressions; compare a baseline to the current run with `compare_eval_runs` (or
  `cayu eval compare`). See [Trajectories & Replay](#trajectories--replay).
- **Offline** — evaluate a *captured* trajectory (`load_trajectory` → `evaluate_assertions`) with
  no live runtime, on any machine, from a saved JSON file.
- **Production replay** — promote a completed or failed durable session tree with
  `trajectory_from_session(...)`, then score or export the resulting `Trajectory` without running
  the application again. The Developer dashboard can persist this captured result and, for a simple
  safely reconstructable invocation, launch a bounded current-app trial. This uses the mounted
  application's current provider, tools, environment, approvals, and policy; it is distinct from
  the hermetic target configured through `[tool.cayu].eval_target`. Scenario-v2 extends that path
  to ordered queued input, explicit session resumes, `ask_user` answers, files, portable JSON, and
  fresh approval checkpoints when current launch authority passes readiness preflight.

## Results and repeated trials

Every captured or fresh immutable result can be compiled with
`present_eval_result(...)` into `EvalResultPresentationV1`. This bounded,
versioned projection is the single human-facing result contract used by the
protected HTTP API, Developer dashboard, and HTML reporting. It does not rerun an
assertion or reinterpret raw model output. It validates and presents only the
facts already admitted into the immutable public result.

The projection retains the result revision and its underlying published-run or
captured-score `evaluation_revision`, together with target/release, app
manifest, corpus, suite, case, trial, assertion, evidence-policy, rubric,
reference, judge-profile, and evaluator-implementation identities.

The projection deliberately separates six dimensions that a single score
cannot represent safely:

- candidate outcome;
- deterministic assertion outcome;
- semantic quality;
- evaluator health;
- candidate runtime outcome; and
- retained evidence completeness.

An evaluator error therefore appears as an evaluator error and a candidate
that was not scored, not as a zero-quality candidate. Runtime failure and
unavailable or incomplete evidence are likewise explicit. CI callers can keep
using the stable `0` / `1` / `2` exit contract: candidate failures and genuine
regressions return `1`; evaluator/runtime failure, incomplete evidence, and
incompatible or identity-unmatched comparisons return `2`.

A trial records its candidate runtime outcome in `execution_status`,
`execution_failure_category` and `execution_limit`:

- A run that fails before its session starts, for example because the
  request names an unregistered environment, has `execution_status="failed"`
  and the category `setup_failure`. A session that fails while it is being set
  up, for example because its environment factory was refused, has the same
  status and the category of the cause, such as `environment_failure`; its
  `error` keeps the refusal message and code, and `events_count` counts the
  events the run emitted. A run that raises after its session started, with no
  terminal snapshot, also has `execution_status="failed"`, with the category
  of the cause or `execution_failure`.
- The assertions of a run with `execution_status="failed"` are not evaluated.
  Each is `unavailable`, and its message names the reason:
  `candidate_did_not_run` or `candidate_run_failed`. The run's error, with a
  traceback bounded to its last 4,096 characters, is kept once, on the trial.
  The trial is a runtime error, never an evaluator error. An assertion that
  raises while it evaluates a run that did execute is still an evaluator
  `error`.
- A session that fails after it started keeps its exact snapshot and the
  category of the cause: `environment_failure`, `provider_failure` or
  `execution_failure`.
- A run stopped by a run limit has the category `limit_reached` and
  `execution_limit` naming the limit, such as `elapsed_seconds`. It keeps its
  events, usage and output, and its assertions still score what the candidate
  did before the limit, so its candidate outcome comes from them.
- A run that stopped on a tool call awaiting approval has the category
  `awaiting_approval`. It keeps its events, usage and output, but it never
  reached its answer, so it never fails the candidate: unless the case expects
  that stop, an assertion failing on it makes every assertion `unavailable` and
  the trial `unavailable`. Assertions that all hold still pass. An
  [eval reviewer](#agents-whose-answer-waits-for-a-persons-approval) approves
  such calls in a corpus trial.

A trial whose candidate run failed with `environment_failure` or `setup_failure`
also records why in `failure_evidence`, which a published corpus result keeps. Its
`exception_message` is the message of the session's `session.failed` event, the
message the trial's `error` repeats after `Session failed: `, such as an
environment that refused a tool at admission, or of the exception that kept the
run from starting, such as the checkout of a workspace fixture that fails.
`exception_types` names the exception. The message is masked with the
application's workload secret redactor, also in the quoted forms Python uses in
exception text, and bounded to 2,048 UTF-8 bytes, as a failed tool call's is. The
evidence carries no session identity. Other failures, such as `provider_failure`,
record no failure evidence, so a published result keeps no text of theirs: a
provider's error can quote what the candidate sent it. The direct trial's `error`
and the session's events still have it.

A `provider_failure` trial records the failure's identifiers in `provider_error`,
which a published corpus result keeps: `error_type` (the exception's class name),
`classification`, `provider_name`, the HTTP `status_code` and `provider_error_code`,
read from the run outcome's failure. A field is left out when the events did not
record it; an error type or code that is not an identifier (a code is at most 128
characters, without whitespace) or that holds a registered secret is left out too.

A trusted application owner can also publish a provider failure's message with
`EvaluationEvidencePolicySpec.create(include_provider_error_text=True)` on the
execution target and its corpus. The message then goes in `failure_evidence`,
masked and bounded as an environment failure's is. A provider's error can quote
what the candidate sent it, and only registered secrets are masked, so turning
this on can publish prompt text. The option is off by default, and a policy that
leaves it off keeps its revision.

The HTML reports, `cayu eval failures` and `cayu eval runs show` show this as
`Candidate run: failed (<category>): <type>: <message>`, or `Candidate run:
failed (<category>).` without a message, `(limit_reached: <limit>)` for a
run limit, and `Candidate run: stopped awaiting approval.` for a run awaiting
approval. A benchmark campaign's `cayu eval failures` table gives the reason in
its `REASON` column. `cayu eval runs show` names the failed candidate runs of the
run's first five failing cases, in `candidate_run_failures` in its JSON.

### Run cost

A direct run prices each trial's recorded model usage with a price book and
adds the trials up:

```python
from cayu.budgets import default_price_book

result = await run_eval_suite(app, suite, trials=50, price_book=default_price_book())
result.cost.estimated_cost       # Decimal, in USD
result.cases[0].trials[0].cost   # that trial's cost
```

Pricing uses the estimator behind cost budgets, `get_session_cost` and server
runs' cost assertions. A trial's cost prices the same events as its
`usage_summary`: for an app trial that is its own session, so its cost equals
that session's `get_session_cost` under the same book, and a sub-agent's
separate sessions aren't included. A workflow run (`run_workflow_eval_suite`) prices the child
sessions its usage adds up with its `WorkflowEvalTarget.price_book`. `cayu eval run` prices a direct app plan with
the project's `[tool.cayu.evals] price_book`; see
[Server-attached durable execution](#server-attached-durable-execution).

Cayu never picks a price book for an eval run on its own: the bundled book is a
dated snapshot of public rates, and a cost estimated with it would silently
change between Cayu versions and differ from negotiated or gateway pricing. To
use it, pass `default_price_book()` or declare `price_book = "bundled-public"`.

`EvalRun.cost` is `observed` when every trial's usage was completely recorded
and priced. Otherwise it is `unavailable` and `unavailable_reason` says why:

- `no_price_book`: no price book was selected.
- `usage_unavailable`: some trial's usage wasn't completely recorded, for
  example because the case timed out.
- `unpriced_usage`: the price book has no price for some model calls.
- `not_recorded`: the result was saved before runs recorded their cost.

An unavailable cost still keeps `estimated_cost` for the `observed_trials`
whose cost was observed. Each trial's `cost` has the same states, and also
keeps whatever part of an unavailable trial could be priced. The cost is an
estimate in USD from the price book's rates, not a provider bill, and it names
the `price_book_version` and `pricing_profile_fingerprint` it used. A run
saved with a cost that doesn't add up to its trials' costs is rejected when
loaded.

`cayu eval report` shows the run's cost and each trial's. `cayu eval compare`
and `compare_eval_runs` show both runs' costs and the `cost_difference`
(current minus baseline). The difference is `observed` only when both costs
are observed and were priced with the same price book; otherwise it is
`unavailable` with `baseline_unavailable`, `current_unavailable` or
`pricing_differs`. Cost never changes a comparison's exit code.

For a hermetic test of cost, let a scripted route stand in for a priced one
with `ScriptedModelProvider(..., billing_provider_name="openai",
usage_dialect=UsageDialect.OPENAI)` (see [Eval modes](#eval-modes)).

For every AI judgment, the presentation retains the safe judge-profile and
evaluator-implementation identity, independent/same-model label, diagnostic,
observed usage, and priced cost or explicit unpriced state. Structured judgments
add rubric and reference identity, evidence selection and privacy policy,
criterion scores and explanation states, exact weights and Cayu-computed
contributions, aggregate, threshold, and threshold outcome. Rubric-string
judgments retain their bounded rubric revision and threshold. Private reference
content, judge prompts, provider credentials/options, and raw judge output are
not part of this contract.

The Developer dashboard run pages expose the same projection with
case/trial drill-down. Users can see why a judgment passed or failed, including
each bounded explanation and contribution, without opening JSON. Downloaded
JSON reports use the versioned `EvalResultReportV2` envelope, which binds the
complete immutable source document to its canonical presentation. Those reports
remain valid inputs to `cayu eval report` and `cayu eval compare`; Cayu unwraps
and revalidates the binding instead of guessing the format. HTML renders the
same explainable facts for portable review.

`compare_eval_results(...)` pairs structured judgments and tool JSON
observations only when the immutable evaluation contract and exact
`(case_id, trial_number, assertion_id)` identity match. Structured comparisons
report criterion and aggregate deltas, evaluator recovery/regression, observed
usage/cost, explanation state, and exact unmatched identities. Tool JSON
comparisons separately report assertion-contract incompatibility, evidence-state
changes, safe observed-value changes, and outcome regressions. They do not
mistake a changed extra value for an assertion change. Cayu never pairs a
captured observation with a fresh trial heuristically and never diffs
incompatible contracts. The protected comparison API, Developer dashboard, CLI JSON,
and HTML comparison all consume this same schema-version-4 comparison document.

`run_eval_case(..., trials=N)` defaults to an all-trials-must-pass policy and
executes every trial with a fresh concrete session ID. Corpus and authored-suite
runs retain their exact `EvalSuiteTrialPolicyV1`; work-conserving scheduling may
fill the policy's bounded concurrency without changing deterministic trial
numbers or result order. `EvalCaseResult.trials` is an ordered tuple of
`EvalTrialResult` values; every trial retains its own status, session ID, final
output, assertion outcomes, exact-snapshot usage, assertion-specific cost
summary, duration, diagnostic, evidence-completeness flag, and optional
trajectory. Case and run aggregates are reproducible from those retained tuples.
There is no representative or implicit “last trial.” Published cases also
retain counts for passes, candidate failures, runtime errors, evaluator errors,
unavailable/cancelled trials, score range/mean, and an honest variability label.
When a structured AI judge runs on each trial, the distribution is labelled
end-to-end evaluation variability because candidate and judge variation cannot
be separated from those observations alone.

Assertion outcomes are `passed`, `failed`, `unavailable`, or `error`. Cases and
runs add `skipped` for a direct Python case with no assertions. Aggregate status
precedence is `error` → `unavailable` → `failed` → `skipped` → `passed`.
Unavailable and error results have `score = null`; aggregation never converts
them to zero or drops them from an average. A score is emitted only when every
contributing result is scored.

For fixed memory-intervention experiments, build a
`MemoryExperimentReportRequest` from exact intervention execution records,
published corpus results, execution profiles, and optional canonical
cost/overhead evidence, then call `build_memory_experiment_report(...)`. The
result preserves the complete baseline/candidate repetition matrix, including
missing and non-success outcomes, and calculates deltas only for comparable
paired rows. It reports per-pair, per-case, and per-experiment absolute and delta
distributions for latency, total tokens, memory-preparation duration, and memory
context tokens/bytes without adding them to ranking. Safety, privacy,
factual-support, hallucination, stale-memory,
false-memory, and unauthorized-memory gates run before declared task-quality
ranking. Each published assertion identity may populate exactly one declared
metric role, so a task-quality score cannot also stand in for independent
safety or evidence-gate authority. Canonical cost-quality evidence is scoped independently to each
candidate so a shared baseline is never counted twice in one aggregate. Safety
and evidence dimensions are gates, not ranking terms. Each baseline/candidate
accounting side uses `memory_experiment_accounting_task_id(experiment_id)` as its
shared paired cost-quality cohort identity, so the canonical aggregate covers all
cases and repetitions. Each side also uses
`memory_experiment_accounting_source_id(case_revision, repetition)` so row and
pair authority prevents evidence from moving between repetitions.
There is no universal aggregate score: the report recommends one fixed candidate
only when its complete evidence passes the configured gates and beats the
baseline under the declared deterministic ranking. Dispositions distinguish an
unavailable pair from an incomparable one, a baseline superseded by a selected
candidate, and an improving candidate that remained eligible but was not
selected.

Use `cayu eval memory-report REQUEST.json --format json|html` for local report
construction. A configured Developer dashboard exposes the equivalent protected
`POST /api/evals/memory-reports` and
`POST /api/evals/memory-reports/report.html` entrances. Those routes prove that
each supplied published result and its associated profile snapshot belongs to
the exact stored eval run. A result-less row retains its declared profile as
experiment-contract authority; it does not claim stored-run provenance. JSON is
the complete machine-readable contract. HTML renders a deterministic
human-readable summary of the primary identities, rows, pair classifications,
distributions, canonical accounting aggregates, gates, and recommendation
without launching another trial; consumers that require complete retained
authority use JSON.

The **Paired memory report** action in Evals Settings exposes the same protected
boundary without application code. Select an exact schema-version-1 campaign
request JSON, review its experiment/case/variant/repetition dimensions, and
build the report against stored results. The browser shows the selected variant
and every disposition's comparable, incomparable, and unavailable pair counts,
then downloads the validated report JSON or server-rendered HTML. This action
validates and reports an already defined campaign; it does not silently invent
variants, interventions, reference truth, or missing trials.

### External-private memory-ablation campaigns

Applications can run the same intervention executor and memory-report schema on
a production-shaped corpus that must remain private. The
`external_private_memory_ablation` SDK is deliberately application-owned: Cayu
does not discover private files, provider credentials, targets, snapshots,
budgets, or destinations, and it never starts such a campaign automatically.

The application performs four explicit steps:

1. Load one standard Evals corpus with
   `load_external_private_memory_ablation_corpus(...)`. Both the file and the
   retained executor state must be below one approved private root.
2. Declare a fixed `MemoryExperimentReportRequest`, exact
   `ExternalPrivateMemoryAblationTrial` matrix, schedule policy, and
   `ExternalPrivateMemoryAblationAuthorization`. The authorization pins the
   corpus, suite, experiment gates and ranking, target/release/manifest,
   AgentSnapshot, execution profiles, evaluator, provider/model configuration,
   pricing, evidence/redaction/retention policy, case/repetition/trial ceilings,
   timeout/model/token/cost bounds, the per-trial report-evidence ceiling, the
   supplemental-evidence ceiling when a collector is authorized, cache policy,
   state storage, and report destination.
3. Pass the application's exact `MemoryInterventionExecutor` to
   `prepare_external_private_memory_ablation(...)` before giving it any work,
   then pass that same executor and the prepared value to
   `run_external_private_memory_ablation(...)`.
4. Optionally commit the returned report and content-free methodology to a new
   private directory with
   `write_external_private_memory_ablation_artifacts(...)`. Cayu durably stages
   the report and methodology before `COMPLETE`, verifies the exact tree, then
   makes it visible through an atomic no-replace publication. Consumers
   therefore cannot observe published completion without both matching payload
   files.

For live trials, put a causal `BudgetLimit` in `CorpusTarget.request_base`
with `key=EXTERNAL_PRIVATE_MEMORY_ABLATION_TRIAL_BUDGET_KEY` (exported from
`cayu.evals`). This explicit template keeps the shared corpus request stable.
Preflight replaces only that key with each trial's runtime-owned causal budget
identity and freezes the resolved request for execution and recovery. Pricing,
reservation, ceiling, and every other request field must still match the
compiled corpus exactly. Supplying the exact previously resolved request is
also supported; a foreign causal key is rejected. Execution profiles compare
the validated causal budget policy independently of the allocated scope key,
while ledger identities and request fingerprints retain the exact trial key.
Read-only profile preparation uses the target's single causal key without
admitting a session or modifying the target.

For structured answers, `FinalOutputEqualsAssertionSpec(comparison="json", ...)`
compares parsed JSON values: object-key order and whitespace are insignificant,
array order and scalar types are significant, and equivalent JSON numbers compare
equally. Invalid JSON, duplicate object keys, nonfinite numbers, markdown fences,
and extra fields fail. The expected value must itself be valid JSON. The mode is
bound to the assertion revision and retained in published evidence; omitting it
preserves exact text comparison and existing serialized assertions.

For an authored compaction-and-resume experiment, set
`context_preparation="compact_then_resume"` on both the trial request and its
external-private authorization. The compiled messages must contain trusted
history followed by the final user query, and run limits must be session-scoped.
The runner starts a native interaction containing only the history, interrupts
it before provider work, invokes native idempotent compaction, and resumes with
the final query. The complete input and preparation choice remain bound to the
trial identity. Both phases share its causal budget and original deadline.
This preparation requires `AutomaticRecallContextPolicy` wrapping the exact
native `CheckpointCompactionContextPolicy` and provider-free
`TranscriptDigestCompactor`; preparation requires a completed compaction for the
trial with positive source-prefix progress retained in the checkpoint. A digest
capacity limit that leaves zero messages compacted fails preparation before
provider work. Recovery verifies that progress and the declared continuation,
and never starts a third interaction.
The default `"none"` preserves ordinary single-interaction execution.
Trusted bootstrap defaults to 16 messages. A target can explicitly increase
`CorpusExecutionLimits.max_bootstrap_messages` up to 128 for a longer fixture;
the total input-text and expanded-suite bounds still apply. Portable case input
retains its existing 16-message ceiling.

Preflight reloads and hashes the bounded corpus, revalidates the approved paths,
compiles every case through the selected target, and requires the complete
case/repetition/variant matrix exactly once. Fixed, deterministic-randomized,
and counterbalanced schedules retain their exact realized order and stable
execution identities. A changed gate, snapshot, profile, source manifest,
provider/model, evaluator, budget, schedule, executor, or destination fails
before the first provider dispatch. Each trial request is bound at preflight;
changing its prepared input before execution is rejected. The runner executes
detached copies so later caller mutations cannot alter trials awaiting admission.
Executor preflight binds the overlay, runtime runner, evaluator, declared
provider configuration, factory-owned
provider execution mode, exact execution profiles, and the snapshot,
execution-journal, and runtime-session files that
the executor actually uses, including each file's stable filesystem identity.
SQLite `:memory:` stores are process-local and do not qualify as durable state
files. That binding is checked again around every trial, so swapping an owner,
factory configuration, store, file path, or same-path state-file object cannot
silently continue an authorized campaign. Sequential execution is intentional:
the current contract authorizes concurrency one so trial order, failure
position, and recovery remain unambiguous. Preflight also reserves the
complete report's worst-case bounded execution, intervention, published metric,
judge-explanation, and authorized supplemental evidence before provider work.
The per-trial report-evidence ceiling must be between the independently bounded
1 MiB execution record plus its small JSON envelope and 4 MiB. The lower bound
guarantees that byte capacity alone cannot exclude a complete terminal
execution, so an impossible ceiling is refused before dispatch. If evaluator or
completed-intervention binding evidence exceeds the selected ceiling or fails
the portable redaction boundary, the campaign stops and retains that terminal
trial as unmatched rather than rewriting completed work as missing. Its exact
binding fingerprint and execution-lineage revision remain in the report; only
the unsafe or unrepresentable binding body and optional evaluator evidence are
omitted, and the methodology records `report_evidence_omitted`. The report
schema cannot make that omission claim for an abnormal terminal binding. If
such a binding is unsafe, the portable row is missing while the complete
terminal evidence remains in the private execution store.

The complete missing-row report and methodology are redaction-checked again
immediately before the first provider dispatch. Report-level redaction failure
then removes optional evidence and retains only terminal projections that pass
the current boundary; if none can be retained, the runner returns that
content-free incomplete result. A static publication-boundary change is
rejected before provider work whenever observable at admission. If it races
with provider execution and also makes the content-free result unsafe, the
runner returns no unsafe value and leaves the completed evidence recoverable in
the private execution store. Invalid or oversized portable evidence is
distinguished from runtime failure by the typed `report_evidence_failed` run
code. If execution has already stopped for another reason, that original run
failure and ordinal remain authoritative while a `report_evidence_failed`
limitation records the later report fallback; neither failure replaces the
other.
Collectors that exceed their authorized byte ceiling fail closed as invalid
evidence instead of allowing an oversized final artifact.

Private filesystem authority is object-bound, not only path-bound. Corpus and
state paths are traversed from pinned roots without following substituted
ancestors, and their stable identities are revalidated at each use boundary.
Artifact publication uses descriptor-relative POSIX writes and guarded Windows
publication. Windows retains and verifies the protected private destination
DACL; private bytes are not written until the exact authorized parent has been
pinned or namespace-fenced. Exact retries authenticate and reuse only the
already-complete expected tree, while conflicting preexisting content fails
closed.

Corpus, destination, and prepared campaign values retain process-local
filesystem authority. Treat each returned value as a closeable resource: keep
the prepared campaign open through artifact publication, then call `close()` or
use its context-manager protocol. Validation creates independent authority
leases, so closing an input after successful preparation does not invalidate
the prepared campaign. Reusing a closed value fails before private access.

The application must retain exclusive namespace-mutation ownership of the
approved private root for the campaign lifetime. Cayu pins identities and
rechecks them inside executor admission, but it does not sandbox or constrain a
non-cooperating process running as the same filesystem principal. Native local
artifact publication is supported on Linux, macOS, and Windows; other POSIX
platforms fail closed before publication.

The methodology binds content fingerprints of the exact executor authority,
its relative state-file set, the canonical private root, state directory,
artifact directory, and their application-owned IDs without retaining those
paths. Artifact writing rejects a different path even when a caller reuses the
same IDs, so a reviewed result cannot be redirected to another root after
execution.

Preflight also rejects legacy free-form model-judge rubrics and assertion kinds
whose published detail embeds case-owned JSON, paths, or artifact names. Use the
structured judge/private-reference privacy contract—which suppresses generated
judge explanations—or content-free assertion projections instead. The
private-safe set is an explicit allowlist, so a future assertion projection is
rejected until its portable shape is reviewed. A private corpus is not
permission to place its case data inside a portable report.

Structured judges are currently limited to hermetic external-private campaigns.
Live campaigns reject them during preflight because judge calls use separate
provider work that does not yet participate in the campaign's reservation-backed
total-cost authority. This prevents a reviewed campaign ceiling from describing
only candidate spend while silently admitting additional judge spend.

Live mode additionally requires an explicit live-execution authorization ID,
a session-cumulative total-token ceiling for every trial, an all-time causal
cost limit keyed to that trial's durable causal-budget identity, a conservative
per-model-step cost reservation, a total campaign cost ceiling, an exact
pricing identity, and an application-owned evidence collector. Run-scoped
token limits and run/session-scoped or rolling cost limits do not qualify: they
can reset across recovery or omit related session usage. The collector can
project canonical accounting, memory-preparation overhead, cache read/write
counts, and provider retry counts; it never returns raw provider bodies or
prompts. Each accounting attempt must name the trial's root runtime session or
a durably recorded child session with the same root session and causal budget;
foreign-session evidence fails closed. Live trial agents that expose child-
session tools are rejected until total-token authority can cover the complete
causal session tree, rather than only the root session. Credentials stay in the
application's provider adapter and are neither
accepted nor persisted by this API. Hermetic tests and CI need no credential. A
hermetic campaign may omit cost authority, but any declared total cost cap in
either mode requires matching pricing and per-trial fail-closed budgets and is
enforced across the complete matrix.
The application runtime factory independently classifies its provider authority
as `hermetic` or `live`; preflight requires that classification to match the
campaign authorization. A caller cannot label an API-backed runtime hermetic to
bypass the live authorization, evidence, token, or cost gates.

Every terminal intervention outcome stays in the ordinary
`MemoryExperimentReport`; unstarted coordinates remain explicit missing rows.
The methodology records the provider/model/configuration, attempt time, realized
order, terminal states, cache/retry availability, report revision, and bounded
limitations. Candidate output text is replaced by a fixed omission marker for
an external-private campaign, and the application workload-secret redactor
checks both portable documents before they can be returned. Raw cases, prompts,
recalled contents, unrestricted runtime events, credentials, and provider
bodies are not written. Artifact files use private permissions, an existing
destination is never overwritten, and neither execution nor artifact writing
publishes to an EvalStore or changes canonical production knowledge.

Use durable, application-owned snapshot, session, intervention-execution, and
overlay state under the authorized state directory when restart recovery is
required. External-private preflight requires the snapshot store, execution
journal, runtime session store, and reservation ledger to name their primary
durable database files; the built-in SQLite stores provide that evidence, while
in-memory, remote, or custom stores without explicit path evidence fail closed.
Every disposable `CayuApp` is sealed and boundedly drains
Runtime-owned provider cancellation work before the trial entrance returns.
Re-running the same exact trial identities lets
`MemoryInterventionExecutor` recover terminal work without a duplicate provider
dispatch; changing the contract requires a new authorization and destination.

## Capturing terminal session evidence

The built-in in-memory, SQLite, and PostgreSQL session stores expose
`load_terminal_session_evidence(session_id, limits=...)` as the safe input
boundary used by production-session trajectory promotion. The operation accepts
only a coherent completed or failed session and returns one detached, bounded snapshot:
the session, its durable event prefix through the matching terminal event, its
attributed transcript, publication-marker state, and exact boundary/count/byte
metadata, including the complete canonical returned size. It excludes later
event telemetry and fails with a typed error instead of truncating incomplete,
contradictory, or oversized evidence.
A session is refused for good once SQLite's `prune_events` has taken one of its chained
events; the error names the last one's sequence. Pruning only events without a chain hash
(streamed deltas, and events from before the [event chain](event-chain.md)) leaves no record,
so such a session is judged by the events it still has.

After a fresh completed or failed eval drains `CayuApp.run(...)` completely
(including runtime hooks), the runner uses this operation to build the root
trajectory and derive usage from the same terminal-bounded event prefix. A
runner-owned fresh interruption uses the narrower reconciliation described
above without expanding production-session eligibility. A typed incomplete,
contradictory, unsupported, or oversized snapshot becomes an `unavailable`
trial with no score; an unexpected execution/evaluation failure becomes
`error`. Neither can pass.

This operation does not itself create an eval case or corpus and does not add a
control-plane route. Those product steps build on this storage guarantee. See
[Runtime Contracts](runtime-contracts.md#sessionstore) for the snapshot and
resource-limit contract.

For payload-free operational/accounting evidence rather than a transcript-based
eval trajectory, use `runtime_evidence(app, request)`. That public v4 projection
accepts a bounded nonterminal or terminal lineage, preserves attempts, retries,
operation-specific usage, governing execution-profile fingerprints, tools,
approvals, taint, recovery, receipts, and optional causal-budget totals, and
excludes prompts, outputs, and tool payloads.
It does not replace the coherent terminal snapshot required for trajectory
promotion. See [Bounded runtime-evidence projection](runtime-contracts.md#bounded-runtime-evidence-projection).

## Promoting a durable session trajectory

`trajectory_from_session(...)` turns one already-finished production session
tree into the same `Trajectory` assertion substrate used by fresh eval runs:

```python
from cayu.evals import SessionCompleted, ToolsCalledInOrder, evaluate_assertions, trajectory_from_session, write_trajectory_json

trajectory = await trajectory_from_session(app, session_id)
outcomes = await evaluate_assertions(
    trajectory,
    [SessionCompleted(), ToolsCalledInOrder(["search", "read"])],
)
write_trajectory_json(trajectory, "production-session.json")
```

This is historical evaluation, not re-execution. The operation only reads the
configured session store. It does not call providers, tools, environments,
hooks, recovery code, or other application behavior, and it does not write to
the store. Production probe data is therefore marked unavailable rather than
read from the app's current environment; assertions that need an uncaptured
workspace or artifact report `unavailable`.

The root and every admitted descendant must independently be a coherent
`completed` or `failed` terminal snapshot. A child belongs to the trajectory
when its first durable `session.started` or `session.forked` event is no later
than its direct parent's terminal event. A background child that began before
that boundary remains included even if it finished later; a fork created after
the boundary is excluded. Every retained origin must also carry the
runtime-owned `parent_session_id` matching the session record; a
`session.forked` origin must carry the same `source_session_id`. This validation
also applies when a non-root session is promoted directly. Matching
caller-authored text is not authority: built-in stores discard untrusted origin
linkage at ingestion, and custom terminal-evidence readers must preserve or
reconstruct equivalent runtime provenance. The same admission rule is applied
at every level.

Capture fails closed if an admitted node is active, interrupted, incomplete,
contradictory, oversized, or changes while the tree is being read. One
`SessionTrajectoryBounds` budget applies across the whole retained tree, with
default limits of 100 sessions and 32 tree levels, plus the terminal-evidence
count and byte limits documented under
[SessionStore](runtime-contracts.md#sessionstore). The caller may raise the
session limit to 500 and lower the depth limit when needed; Cayu's hard depth
ceiling is 32. The explicit depth ceiling keeps every accepted tree within the
serialization and replay envelope of the public recursive `Trajectory` model;
historical promotion never truncates at that boundary. Stable
`SessionTrajectoryErrorCode` values let callers classify rejection without
parsing error text. Repeating the read against unchanged durable state produces
an equal trajectory. The retained-session limit does not count children excluded
by the terminal boundary. Lineage discovery has a separate non-configurable
hard ceiling of 500 unique child candidates across the capture, so extreme
fan-out remains bounded before admission.

Every promoted session also receives the same typed `MemoryAttribution` used by
`runtime_evidence(...)`. Promotion queries only the dedicated bounded receipt/exposure
surface and shares one `SessionTrajectoryBounds.memory_attribution_bounds` budget across the
whole tree. Projection-level `unavailable`, `redacted`, `truncated`, and `contradictory`
states remain distinct from exposure-level `indeterminate`; none is rewritten as complete
empty memory use. This promotion is read-only and does not call providers, tools,
environments, applications, or recovery.

The built-in memory, SQLite, and PostgreSQL stores provide every required read.
A custom store must implement and advertise exact terminal evidence and bounded
session lineage. The lineage projection contains only pre-hydration-bounded
structural identity and payload-free origin-event fingerprints; Cayu does not
fall back to full topology objects or payload-bearing event reads.

`promotable_run_input(app, trajectory, source_agent_name=...)` is the narrower
automatic portable-corpus boundary. It returns a bounded, redacted
`PromotableRunInputV1` only when the configured source agent matches and the
captured tree is complete and quiescent. The root and all descendants may be
completed or failed; a failed run remains useful as a regression to fix.

Schema v1 accepts exactly one fresh invocation containing one or more
caller-supplied user messages with exactly one text part per message. It rejects
resumes, approval continuations, queued or later input,
caller-supplied system/assistant/tool messages, and file or other structured parts
with stable `SessionPromotionErrorCode` values. These rules affect automatic
portable promotion only: normal Cayu sessions and direct Python evals retain all
of those capabilities, while runtime tool calls, artifacts, and admitted child
agents remain eligible. Tool calls and child status remain available as portable
assertion evidence; corpus v6 does not silently infer replay input or an artifact
assertion from uncaptured state. Caller-driven approval, resume, queued-input, and
later-interaction phases are checked recursively across every admitted descendant,
not only on the root.

For a structured response, register a trusted `CorpusTarget` whose
`request_base` includes the original `StructuredOutputSpec` and an explicit
`ToolCapabilityCeiling(tool_names=())`. Leave bootstrap messages empty.
Register the replay agent without provider-hosted tools. The direct tool
ceiling does not limit them, and a captured provider-hosted tool call also
prevents structured replay. A completed session with one user message,
no tools or descendants, and a validated answer can then become a case.
The SDK takes this target as
`replay_target` when building and scoring the promotion. The case carries
only a digest of the schema, name, strategy, repair prompt and retry count.
Compilation checks it again. A generated target without the schema cannot
replay the session. A captured score remains available.

Add a `structured_output_field` assertion to a new suite to check a JSON
pointer such as `/answer` against an independently reviewed value. Completion
alone says nothing about that value.

The initial-input boundary is a single versioned runtime-attested fact emitted by
new runs and preserved by the built-in stores. Caller-authored copies are stripped
before persistence. SQL revision 31 also stores an explicit runtime-ownership proof
bit. Revision 31 is a breaking schema boundary because pre-31 readers would expose
the unknown marker as ordinary event payload; mixed-version operation is rejected.
Rows written before migration retain a false proof bit, so payload presence alone
never grants authority. The marker binds the exact transcript start index, message
count, and canonical SHA-256 digest of the redacted request messages. Promotion
verifies the complete marker facts and their selected messages against a recursively
revalidated trajectory before accepting input. A domain-separated capture
fingerprint commits the finalized public trajectory together with the marker's
private start, count, message digest, redaction mode, and output mode, so neither side
can be changed independently. The marker and its private interpretation are
intentionally absent from serialized trajectories, so a detached or older trajectory
cannot guess which
transcript messages were caller input; it fails closed as
`input_evidence_unavailable` instead. Multiple text parts reject because their
provider-specific boundaries cannot be represented exactly by corpus v6's single
text field. The resulting sanitized input and redaction fact carry one exact content
revision.

`build_promotion_candidate(...)` applies that eligibility boundary and produces
one immutable `PromotionCandidateV1`: the sanitized input, standard public
assertion evidence, evidence policy, optional pricing identity, diagnostic
`PromotionSourceV1`, one suite, one case, and stable warning codes. Source
provenance records the application release ID and diagnostic app-manifest
schema/fingerprint together with the selected source agent, sanitized-input
revision, and redaction fact; it is useful for review but is not executable
authority or a claim that the application can be rebuilt from the corpus alone.
Warning codes are derived from those captured facts and the evidence status;
callers cannot remove or invent them.

Every new candidate starts with one `root_status` assertion expecting
`completed`, even when the captured source failed. The failure is therefore a
regression to fix rather than a golden failed result. The case and suite are
ordinary corpus specs: an author may recreate them with their `.create(...)`
factories to edit names, trial settings, input, or assertions, then recreate the
candidate to obtain exact new content revisions. The default case ID is derived
from the target key, captured sanitized-input revision, diagnostic source
identity, and public-safe evidence revision. It stays fixed across candidate
edits and contains no raw session ID.
Candidate configuration labels are rejected if the application redactor detects
a workload secret. This boundary includes the target-derived suite identity and
every persisted pricing-profile identity string.

`score_promotion_candidate(...)` evaluates the reviewed case against that same
captured evidence through `evaluate_assertion_specs(...)`; it does not introduce
a second scorer. Before scoring, it rechecks the target, release, app manifest,
selected source agent, promotion eligibility, exact sanitized-input revision and
redaction fact, evidence policy, public evidence revision, and redaction-safe
configuration identity. A changed snapshot, source-agent mapping, sanitized
source input, or relevant redaction result requires a new candidate. Only
currencies requested by edited cost assertions are reprojected, and supplied
pricing must match the candidate's exact `PricingProfileIdentityV1`. Missing or
partially unpriced cost evidence produces an `unavailable` assertion and a null
score—it cannot pass. The returned
`CapturedRunScoreV1` contains bounded published assertion details and content
revisions, never raw assertion metadata, exception text, or session identity.

After review, `corpus_from_promotion_candidate(...)` constructs the exact
one-suite, one-case `EvalCorpusDocument`; `export_promotion_corpus(...)` returns
its canonical UTF-8 JSON bytes. Export revalidates every candidate, source,
policy, pricing, suite, case, assertion, and content revision through the corpus
factories. Cost assertions without a compatible pricing-profile identity reject.
Preview evidence, warnings, app internals, runtime configuration, and session
identity are not corpus fields. The same valid candidate produces byte-identical
output across processes.

### Click-to-evaluate captured sessions

On an authenticated server with a generated or explicitly registered eval
target, every coherently retained completed or failed session exposes
**Add to evals** in its action menu. The destination picker supports existing
or new suites and distinguishes immutable case membership from a one-case
captured score. The **Captured evidence, export and fresh execution** disclosure
retains the detailed review, export, standalone save and launch controls.
No per-session Python configuration is required. The server maps
the session's root agent to one unambiguous target, reconstructs bounded terminal
evidence, and returns a side-effect-free preview. Preview never calls a provider,
tool, environment, hook, or application workload and never writes a corpus or
result.

The review sheet shows retained status, output, tool, structural, step, usage,
and cost evidence when each area was captured. Assertion quick-adds begin only
from complete observed facts; operators can
edit suite/case identity and any portable non-judge assertion before rescoring.
The initial root assertion always expects `completed`, so a captured failure is
saved as a regression to fix rather than silently approved as correct behavior.
Every edit makes the displayed score stale and disables save/export until the
server has reconstructed the current session and scored the exact edited
candidate again. A changed session, release, manifest, evidence policy, pricing
profile, target mapping, or redaction result returns a conflict and requires a
new preview.

**Save evaluation** atomically persists two immutable documents: a one-case
expectation corpus and its captured score result. That corpus deliberately uses
`input: null`; Cayu does not invent a prompt, flatten a resumed conversation, or
pretend that historical execution authority is replayable. The saved result is
valid and useful for review, baselining, release comparison, and future scenario
authoring even when runnable corpus-v2 conversion is unavailable. **Export eval
JSON** returns the same deterministic captured-only corpus without writing.

Runnable corpus-v2 conversion and scenario-v2 capture are independent
capabilities. Simple fresh invocations may satisfy
`build_promotion_candidate(...)`. Multi-stage sessions can instead produce an
ordered scenario preview from their retained initial, queued, resumed,
approval-checkpoint, and file-backed stimuli. Neither conversion controls
captured scoring or persistence: when exact source material is missing, the
captured evaluation remains usable and only the affected conversion reports why.

When that conversion is available, the same review sheet exposes **Run on current
app**. The default is one trial at concurrency one. Operators can contract the
published target's trial timeout and model-step ceiling, add run-scoped token,
tool-call, or elapsed-time limits, and—when the server owns a compatible
`PriceBook`—set an estimated-cost ceiling. The browser never supplies tools,
environments, credentials, pricing schedules, approval rules, or other execution
authority. It submits the reviewed expectation contract and bounded settings;
the server reconstructs runnable input from its current target baseline, scores
and saves the captured result, then admits the current-app run through the ordinary
durable worker.

Runtime and estimated-cost ceilings apply independently to each current-app trial;
they are not aggregate ceilings across the eval run. Trial count and concurrency
bound the run's aggregate scale. Generated project targets permit only one trial,
while an application-owned target that permits multiple trials must account for
that multiplication when choosing per-trial limits.

The current-app session uses the target's normal provider, tools, environment,
approval, and operator policy. Authenticated HTTP provenance and every requested
contraction are persisted with run admission, so a worker restart cannot silently
turn an operator launch into unattributed SDK work or recover with broader
limits. Before writing, the server resolves the target's normal provider/model
route and accepts a cost ceiling only when the current server-owned price book
has compatible pricing in the selected published currency. It then preflights
the complete effective request and enforces target ceilings again during
compilation and execution. Tool-effect metadata neither grants nor denies
authority.

### Comparing baselines across restarts and deploys

A custom tool or model provider needs a stable execution identity for its eval
runs to remain comparable after the agent restarts. Without one, Cayu binds its
behavior to the current agent instance. Runs in that instance can compare, but
a new instance cannot prove that the undeclared behavior stayed the same and
safely refuses the comparison. `cayu check` names these components with the
`EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL` warning. Comparison results retain the
general exposure mismatch and add `process_local_execution_identity` with the
component names when recorded process scopes differ.

For a custom tool, declare the identity on its `ToolSpec`:

```python
from cayu import ToolSpec
from cayu.runtime import ExecutionProfileBehaviorIdentity

spec = ToolSpec(
    name="lookup",
    description="Look up a record",
    input_schema={"type": "object", "additionalProperties": False},
    execution_profile_identity=ExecutionProfileBehaviorIdentity(
        name="my-agent:lookup",
        behavior_version="1",
        implementation_version="1",
    ),
)
```

Run comparisons show a bounded preview of affected components. If it is incomplete,
run `cayu check` to see all missing declarations. This preview never replaces the
full runtime fingerprint or permits comparison across an incompatible contract.

For a custom provider, override its `execution_profile_identity` property to
return an `ExecutionProfileBehaviorIdentity` with the provider's own name and
versions. Keep the same declaration across restarts of the same implementation;
change `implementation_version` when its implementation changes, and
`behavior_version` when its observable behavior changes. These declarations
are assertions you maintain, not automatic hashes of your code. Cayu's supported
built-in adapters can supply runtime-owned identities; custom subclasses and
opaque wrappers may still need declarations.

After adding identities, run the suite again and approve a new baseline. This
does not make previously recorded undeclared runs comparable retroactively.
Other execution, evidence, work-limit, pricing, or private target-material
changes can still make two runs incompatible; declaring an identity does not
bypass those checks. Private configuration can also remain process-bound for
confidentiality even when behavior identities are declared.


Every fresh launch also carries the execution-profile revision shown by its
server preflight. HTTP can select that exact revision and narrow its published
ceilings; it cannot submit or alter provider, model, environment, fixture,
reset, effect, evidence, target request, bootstrap, or runtime identity.
Admission resolves the profile again and fails on a changed revision. The
durable run stores the full server-prepared runtime profile binding, and a
worker re-resolves and compares it before compilation or provider dispatch. A
deployment, registration, model route, environment, request base, bootstrap,
execution ceiling, evidence policy, or isolation change therefore produces a
visible readiness/compatibility conflict instead of silently running against a
different candidate. The operator refreshes the preview or catalog and makes a
new launch decision. Controlled scenarios repeat the same manifest and runtime
profile check before an approval, user-input, or manual-resume continuation can
dispatch more provider or tool work.

The profile carries an opaque target-material identity over the complete
request base, bootstrap messages, and `CorpusExecutionLimits` object used by
compilation. Public-safe material receives a restart-portable structural
SHA-256 identity. If any of that material crosses the application's configured
workload-secret boundary, Cayu publishes only a process-keyed HMAC and public
process-scope commitment. Raw target material is never returned. The same
private material remains stable within the serving process, while a restart
changes its scope and safely prevents old admitted work from running against an
unverifiable private configuration.

A scenario-selected registered environment is part of its exact profile. The
same environment is retained in durable launch identity, reconstructed by a
worker after restart, and used for the fresh session; it is never reduced to a
preflight-only label or replaced by the application's default.

Generated project targets deliberately permit only one trial at concurrency one.
Increasing repetition or parallelism, substituting fixtures, bypassing normal
approvals, or selecting different tool/environment authority requires an
explicit application-owned target profile. A session that cannot be
reconstructed is not partially replayed; captured scoring remains usable while
conversion returns a factual diagnostic.

Saved results appear in the target-scoped **Evals** suite list and each suite’s run history alongside
fresh results. Selecting a result exposes its immutable public-safe score and
corpus identity. **Approve baseline** performs an actor-attributed, idempotent
compare-and-swap update; the request cannot supply or spoof its actor. Concurrent
baseline changes fail instead of silently overwriting another operator's choice.

### Portable multi-stage scenarios

Corpus v2 remains the supported assertion and execution contract. Scenario v2
adds a separate, authority-free description of external stimuli for sessions
that need more than one initial user message. A scenario can contain:

- exactly one initial input, followed by ordered queued or resumed inputs;
- checkpoints that require a new approval decision when the named tool call is
  reached;
- text, portable JSON, and file parts whose content is resolved through a
  declared fixture digest or stable artifact reference; and
- named provider, tool, environment, artifact, or other secret requirements
  without their values or handles.

```python
from cayu.evals import EvalScenarioDocumentV2, ScenarioInitialInputEventV2, ScenarioInputV2, ScenarioTextPartV2, ScenarioUserMessageV2, compile_eval_scenario

message = ScenarioUserMessageV2.create((ScenarioTextPartV2(text="Start checkout"),))
scenario = EvalScenarioDocumentV2.create(
    id="checkout",
    target_key="support-agent",
    name="Checkout",
    events=(
        ScenarioInitialInputEventV2(
            sequence=0,
            id="initial",
            input=ScenarioInputV2.create((message,)),
        ),
    ),
)
compiled = compile_eval_scenario(scenario)
```

Compilation validates and indexes the portable template; it does not resolve a
provider, tool, environment, artifact, secret, actor, or approval. Those are
trusted launch-time bindings. An approval checkpoint deliberately carries no
approve/deny choice or reusable authorization. `scenario_from_corpus_case(...)`
provides the explicit corpus-v2 bridge for runnable cases, while captured-only
cases fail until input is authored.

The runner queues queued inputs in their listed order. A `next_turn` ("Next
turn") step listed before any `on_idle` step is queued as the run starts and
joins its first model step. An `on_idle` ("When idle") step, and every step
listed after it, including later `next_turn` steps, is held until the first
completed model step of a run or resume and then arrives at the next boundary.
Approval and `ask_user` resolutions continue their turn, so steps after them
are queued at once. If a run or resume fails before any model step completes,
held steps count as not reached and the failed run is graded.

Scenario JSON is strict, deterministic, content-revisioned, and capped at 8
MiB. Event, message, part, text, JSON-part, artifact, secret, and aggregate
artifact-byte limits are validated before persistence. Built-in stores expose
`save_scenario`, `load_scenario`, and `list_scenarios`; every save crosses the
configured credential-redaction boundary before it writes. SQLite and
PostgreSQL scenario persistence requires additive storage revision 53.

`capture_eval_scenario_from_session(...)` reconstructs one bounded terminal
session without executing application work. Initial, ordinary resume, and
delivered queue boundaries are accepted only when runtime-owned transcript
attestations bind their exact message positions and digests. Approval history is
projected as a fresh-decision checkpoint, never as reusable authorization. File
parts are read from the source environment's current artifact store, checked
against retained attachment metadata and scope, and matched to a private
runtime-owned digest of the exact bytes resolved for the source model request.
They are represented only by a content digest plus artifact reference; file
bytes do not enter the scenario.
Caller-supplied file-attachment metadata has no scenario-v2 representation and
therefore returns an unsupported-part diagnostic instead of being silently
dropped.
SQLite and PostgreSQL session stores require breaking storage revision 54 before
writing these private attestations. The revision adds an independent
file-attachment proof column but performs no historical backfill; older sessions
that contain files but lack source-time proof fail conversion closed, and older
readers cannot share the migrated store.

Capture is fail-closed and diagnostic rather than all-or-nothing for the
surrounding evaluation workflow. Redacted input, historical evidence that
predates the required attestation, missing or inaccessible artifacts,
contradictory boundaries, and bounded-size failures return stable messages and
remediation while the captured score remains available. The operation reloads
terminal evidence after artifact reads so a changing source cannot be published
as one coherent scenario. The authenticated Developer dashboard preview exposes this
result and never invokes providers, tools, environments, hooks, recovery, or
mutation paths.

The captured evaluation details sheet also opens an ordered scenario editor. Operators can
rename the scenario, edit text and portable JSON, add/remove/reorder queued,
resumed, and approval-checkpoint events, edit named secret requirements, select
an environment, and set ordinary trial, concurrency, timeout, and per-run
bounds. Saving writes the exact immutable revision shown by preview; a stale
revision fails before any store or artifact mutation. Saved scenarios appear in
the target-scoped **Evals → Settings → Production scenarios** disclosure and can be reopened, edited into a new
revision, and downloaded.

**Check readiness** performs launch preflight against current server authority.
It does not invoke a provider, run a tool, materialize an environment factory,
or start application work. A successful result freezes the current release,
AppManifest fingerprint, target, agent, environment, fresh-approval behavior,
the unchanged target limits, any separate operator-selected run contraction,
cost budget, named vault requirements, and verified
environment-scoped artifact identities in a content-revisioned binding. Secret
preflight checks only the selected environment's published logical-name mapping;
it neither resolves nor serializes a vault handle or secret value. An
unsuccessful result returns stable, public-safe diagnostics tied to the exact
event or requirement when applicable. Target/provider/environment mismatches,
broadened limits, missing pricing, unavailable tools, policies that do not prove
a fresh approval pause, unpublished secret bindings, and unsafe public content
all fail closed.

Target and operator limits remain separate authorities in that binding. In
particular, adding a per-run contraction never converts a session-cumulative
target ceiling into a fresh allowance for each scenario stage or resume. File
attachment count and byte ceilings are checked independently for every initial,
queued, and resumed input. Each file part is one runtime attachment occurrence,
so repeated references to the same immutable requirement count repeatedly.

A session-scoped artifact cannot be attached to the fresh session. For a
retained source artifact in the selected static environment, **Prepare fixture**
verifies the exact size, media type, filename, and SHA-256 digest, then performs
an explicit idempotent copy into that environment's artifact store under an
environment-scoped identity. It returns a new unsaved scenario revision and
reruns preflight. The operation never searches another environment's store,
and factory-backed environments remain gated until a concrete server-published
binding can be proven without allocating work.

The protected API exposes the same bounded workflow at:

- `POST /api/evals/scenarios/preview` for canonical draft compilation and
  side-effect-free current-authority preflight;
- `POST /api/evals/scenarios` plus target-scoped `GET` catalog/detail/download
  routes for immutable persistence;
- `POST /api/evals/scenarios/artifacts/{requirement_id}/materialize` for the
  explicit idempotent fixture operation;
- `POST /api/evals/scenarios/{scenario_revision}/runs` to admit the exact saved
  revision and reviewed binding as durable work; and
- `POST /api/evals/runs/{run_id}/scenario-approval` to submit a fresh,
  actor-attributed approve or deny decision for one current trial checkpoint.

`cayu eval scenario list|show|check|run` calls the catalog, preview, save and launch routes
from a terminal; see [Curating evals from the CLI](#curating-evals-from-the-cli).

**Run scenario** executes the reviewed document through the target's ordinary
`CayuApp` runtime. Initial, queued, resumed, file, and structured inputs retain
their typed message shape; scenario approval decisions are never copied from a
source session. The worker records each trial's bounded cursor and phase on the
fenced eval claim. An approval pause, `ask_user` answer, or explicit session
resume survives coordinator and runtime-store restart and continues the same
durable session. All other interrupted stages begin a new attempt after claim
loss rather than being presented as exactly resumed.

The `manual_recovery` scenario-v2 wire value means an ordinary explicit
`CayuApp.resume(...)` interaction captured or authored by the operator. It does
not assert the outcome of an externally effectful tool whose result is unknown;
that runtime condition still requires the normal application-owned recovery
contract and is not portable scenario input.

Cancellation remains store-authoritative while a trial is running or awaiting
approval. Claim epochs fence progress and result publication, so a stale worker
cannot publish after ownership changes. This does not make provider billing or
external tool effects exactly once: work dispatched immediately before lease
loss may be repeated unless the provider or tool uses its own durable
idempotency/reconciliation contract.

Scenario runs publish the same `CorpusExecutionResult` shape as corpus-v2 runs.
Their JSON and HTML downloads therefore work with `cayu eval report` and
`cayu eval compare`, including the existing stable CI exit codes; no separate
scenario-only result format or execution engine exists.

### Durable eval catalog and run state

Use an `EvalStore` when promoted corpora, queued work, and published results
must survive beyond the promotion request. `SQLiteEvalStore` is restart-durable
for one embedded database; `PostgresEvalStore` supports shared multi-worker
claims; `InMemoryEvalStore` is intentionally process-local and is suitable for
tests and transient SDK workflows only. SQLite and PostgreSQL require storage
schema revision 50 for corpora and run state, and revision 53 for scenario
persistence. Session-backed production capture additionally requires revision
54. Controlled scenario progress and operator decisions require additive
revision 56. Typed queued messages, including file references used by a running
scenario, require breaking revision 57; stop older session workers before
migration because they would deliver only the text projection. Corpus and
scenario saves, run admission, and result publication require
the active application's complete JSON redaction boundary. A configured
workload secret or redaction failure rejects before any write; the store never
retains the redaction function or secret registry.

```python
from cayu.evals import EvalRunFailureCode, EvalRunRequest, EvalRunStatus
from cayu.storage import SQLiteEvalStore
from cayu.evals.execution import run_corpus_suite
from cayu.storage.migrations import SchemaMode

store = SQLiteEvalStore("cayu.db", schema_mode=SchemaMode.MIGRATE)
await store.save_corpus(
    corpus,
    redact_json=target.app.redact_json,
)

request = EvalRunRequest(
    run_id="refund-regression-2026-08-07",
    idempotency_key="sha256:" + request_digest,
    corpus_revision=corpus.revision,
    target_key=corpus.target_key,
    suite_id=corpus.suites[0].id,
    suite_revision=corpus.suites[0].revision,
    max_concurrency=4,
)
await store.admit_run(
    request,
    redact_json=target.app.redact_json,
)

lease = await store.claim_run()
if lease is not None:
    if lease.run.status is EvalRunStatus.CANCELLING:
        await store.finish_cancel(lease.claim)
    else:
        try:
            result = await run_corpus_suite(
                target,
                corpus,
                lease.run.spec.suite_id,
                max_concurrency=lease.run.spec.max_concurrency,
            )
        except Exception:
            # Persist a closed diagnostic code; do not persist exception text.
            await store.fail_run(lease.claim, EvalRunFailureCode.EXECUTION_FAILED)
            raise
        else:
            await store.publish_result(
                lease.claim,
                result,
                redact_json=target.app.redact_json,
            )
```

Corpus revisions and results are immutable. Admission is idempotent, claims use
expiring fenced epochs, cancellation intent is durable, and publication is
atomic with terminal run state. A retry with a stale lease cannot heartbeat,
publish, fail, cancel, or release another worker's run. Ordinary run reads never
contain the private claim token or admission idempotency digest. Every run
record retains a bounded `attempt_count`: zero before first claim and otherwise
the latest fenced ownership epoch, including after terminalization. This makes
recovery/retry attempts attributable without exposing the private claim token.
Workers must heartbeat active claims before their lease expires, stop work when
cancellation is requested, and release still-owned work during a controlled
shutdown. Those execution-loop policies are deliberately outside the store;
the server-attached coordinator described below provides the built-in durable
implementation.

A run's owner can also open its trials to every worker with the run's target
registered. `open_run_trials(claim, slots)` lists exactly the trials of the run's
suite, in the order they are handed out. `claim_run_trial(target_keys)` then
claims the next open trial of the oldest running run: one with no checkpoint and
no live claim, while the run has fewer live trial claims than its
`max_concurrency`. A trial claim is fenced like a run claim, by a private token,
its own epoch and a lease. `heartbeat_run_trial` renews it and reports the run's
lifecycle, `save_claimed_trial_checkpoint` retains the trial's terminal result as
the run's ordinary checkpoint and ends the claim, and `release_run_trial` gives
the trial back. A worker that is lost keeps nothing: its claim expires and the
trial is claimed again under the next epoch, and the lost claim can no longer
retain a result. Trial claims also end with the owner's own lease: from then on no
trial is claimed, renewed or saved until another worker owns the run, so a helper
stops a trial whose result nobody could store.
A later owner opens the trials again under its own ownership
epoch, which ends every trial claim taken under an earlier owner, while retained
checkpoints stay. `unfinished_run_trials(claim)` counts the open trials still
without a checkpoint. Stores declare this with `trial_distribution = True`; the
built-in stores need storage revision 138 for it.

Catalog and run lists use opaque keyset cursors plus caller-controlled item and
byte ceilings. Full corpus and result reads check their exact stored UTF-8 size
before hydrating the document. The durable result is the bounded,
credential-redacted `CorpusExecutionResult`; stores never retain trajectories,
provider request payloads, credentials, executable targets, or arbitrary
exception text. Claim APIs do not accept or persist worker labels; private,
random claim tokens and fenced epochs provide ownership. `EvalStore` owns
persistence and coordination only—the caller still supplies the trusted target
and performs execution.

Captured-session scores and fresh executions use different immutable source
documents but one comparison contract. `CapturedEvaluationResultV1` binds a
`CapturedRunScoreV1` to the exact stored corpus, suite, case, assertion,
evidence-policy, pricing, application-release, and AppManifest identities that
produced it. It deliberately contains no session identifier, executable app,
store handle, credential, or historical runtime authority.
Each captured result uses a single-case suite containing exactly the scored
session; a partial score cannot be published as the result of a larger suite.

`save_captured_result(...)` validates and redaction-scans the complete corpus
and result before atomically saving both. A process loss cannot leave a visible
captured result without its immutable corpus. `load_result_by_revision(...)`
and `load_result_record(...)` address captured and fresh results through the
same content revision; the metadata record exposes the origin explicitly.
Fresh publication writes its origin-aware record in the same transaction as
the existing terminal run result.

```python
from cayu.evals import CapturedEvaluationResultV1, EvalBaselineKey, EvalBaselineUpdate, EvalResultTargetIdentityV1

captured = CapturedEvaluationResultV1.create(
    corpus=corpus,
    target=EvalResultTargetIdentityV1(
        target_key=corpus.target_key,
        application_release_id=source.application_release_id,
        app_manifest_schema_version=source.app_manifest_schema_version,
        app_manifest_fingerprint=source.app_manifest_fingerprint,
    ),
    score=captured_score,
)
record = await store.save_captured_result(
    corpus,
    captured,
    redact_json=app.redact_json,
)
```

Baselines are explicit mutable pointers to immutable results. The key is the
exact target, corpus revision, and suite; a result from another scope cannot be
selected. Every update carries an authenticated actor identifier, an expected
generation, and an idempotent operation digest. The store performs an atomic
compare-and-swap and appends an immutable mutation record. Retrying the same
operation returns the original audit fact, while reusing its digest for another
mutation or losing the generation race fails closed.

```python
key = EvalBaselineKey(
    target_key=corpus.target_key,
    corpus_revision=corpus.revision,
    suite_id=corpus.suites[0].id,
)
mutation = await store.set_baseline(
    EvalBaselineUpdate(
        key=key,
        result_revision=record.revision,
        expected_generation=0,
        operation_id="sha256:" + operation_digest,
        actor_id=authenticated_subject,
    ),
    redact_json=app.redact_json,
)
```

`eval_result_projection(...)`, `eval_result_compatibility(...)`, and
`compare_eval_results(...)` provide the common captured/fresh comparison path.
Application releases may differ, but target, corpus, suite, case, assertion,
evidence-policy, and applicable-pricing contracts must match. Cayu never picks
a baseline inside the comparison function. The Developer dashboard uses the suite's
explicitly approved baseline pointer by default and permits a manual immutable
result-revision override. Existing custom `EvalStore` implementations remain
source-compatible and advertise this optional contract only when
`captured_results` is true.

### Server-attached durable execution

When a project is started with `cayu serve`, Cayu assembles the non-executable
part of this configuration from project-owned declarations:

- `[project].name` becomes the normalized project identity.
- The [Release the application records](runtime-contracts.md#release-identity)
  on its runs, from `CAYU_RELEASE_ID` or `CayuApp(release_identity=...)`, is the
  application release identity. When neither states one, Cayu uses the bounded
  public application-manifest fingerprint for Evals only; runs record no Release.
- `CAYU_DATABASE_URL` or `[tool.cayu.session_store]` selects the durable
  `EvalStore` backend. Trusted loopback `cayu serve --dev` may instead create
  the project-local `data/cayu.db` default.

After the application is built, project assembly generates one trusted
normal-authority target for every registered specialist. The empty request base names
that agent and otherwise retains ordinary runtime defaults. A target key is
derived from length-delimited UTF-8 project, agent, and profile identities under
the `cayu-generated-eval-target-v1` domain and published as
`eval.<sha256>`. Release identity is deliberately absent from this derivation;
results separately retain the current release and exact application manifest.

The registry is process-local and bounded to 128 targets. It publishes only safe
identity through `GET /api/evals/targets`; the application object and executable
request authority are never serialized. Corpus and run list queries are scoped
to a published target key, with the registry's deterministic default used when
the query omits one. Imports, reads, admission, cancellation, comparison, and
worker claims resolve persisted target identity back through the registry, so
work for an unknown or foreign target is neither exposed nor claimed.

The generated profile id is currently `default`. It preserves normal agent
provider, tool, environment, approval, and policy selection. Before publishing
the target catalog, Cayu resolves that runtime authority into a public execution
profile. The profile identifies the candidate agent, provider/model route,
environment, application release and manifest, evidence policy, runtime
execution fingerprint, exact target-material commitment, fixture/reset/effect
posture, and complete case, trial, concurrency, timeout, bootstrap, input,
compiled-input, model-step, and run-limit ceilings. It contains no credentials,
callback handles, raw bootstrap content, or private runtime objects. If current
runtime preparation fails, the target remains visible with an exact not-ready
state and cannot be launched. Catalog diagnostics use stable
`not_resolved`, `application_identity_changed`, or
`runtime_authority_unavailable` codes with bounded remediation copy, so clients
do not need to parse error prose.

Generated targets use the conservative profile automatically: no managed
fixture, a fresh Cayu session for each trial, ordinary application authority,
one trial, and concurrency one. The profile dimension is part of stable target
identity so applications can later publish deliberate fixture, isolation, or
authority changes without changing existing target keys. Catalog entries also
publish the server-enforced timeout and model-step ceilings plus the
target-compatible cost currencies, if any. A
non-empty currency list is the only condition that marks cost budgets available;
the browser cannot invent another currency and admission repeats compatibility
preflight against current pricing. An
explicit `EvalsConfig` remains the complete low-level contract
and takes precedence as one indivisible singleton registry; Cayu never merges its
target with the automatically assembled store. Arbitrary embedded
`create_server(...)` and `mount_cayu(...)` integrations continue to provide
trusted runtime objects explicitly.

A project can also serve its own eval targets next to the generated ones, so
corpora written for them run on the deployed Agent:

```toml
[tool.cayu.evals]
targets = ["evals.questions:build_corpus_eval"]
```

Each entry is a `module:function` (at most 16) returning an `EvalPlan` with a
`corpus_target` or a `workflow_target` and no direct suite, or a bare
`WorkflowEvalTarget`; an async function is awaited. The target keeps the app it
was built with, and its key is the `target_key` its corpora name. The catalog lists
it with `source = "explicit"`, its key as `profile_id`, and the plan's
`execution_profile_policy` (the one-trial default when the plan declares none),
so a plan that declares an application-managed reset contract with
`max_trials = 3` can run three-trial suites. `cayu serve` loads the declarations
after reading the project; one that fails to load is reported on standard error
and left out, and the Agent still serves. Try a declaration before deploying by
running one of its corpora locally: `cayu eval run module:function --corpus FILE
--suite ID`. A server built with an explicit
`EvalsConfig` serves only that target, as before.

The web process runs a declared target's eval runs itself unless a worker does:

```toml
[tool.cayu.workers]
evals = "workers:run_evals"

[tool.cayu.evals]
targets = ["evals.questions:build_corpus_eval"]
worker = "evals"
```

`cayu serve` then still lists the targets, imports their corpora and admits their
runs, but runs only the generated targets' runs; `cayu worker evals` loads the same
declarations and runs the declared targets' runs beside its own entrypoint, from
the same durable eval store. On Cayu Cloud that is what keeps a long eval run
going: a worker that declares `[worker] drain_seconds` finishes the run it holds
when a deploy replaces it, claiming no new one, and a worker that runs until idle
(`cayu worker evals --until-idle`) returns only once no run of its targets is
queued or held, adds the runs it took to the result's `handled`, and is woken for
the next one (the schedule summary reports them as `eval_runs`). While eval runs
go on it runs its entrypoint again every few seconds, and once more after them,
so tasks their workflows create are served. The worker and the server close the
declared targets' own applications when they stop. A web process
that runs eval runs itself stops them when it sleeps or a deploy replaces it. The
worker's entrypoint runs until the `stop` event it is given is set, as any
`cayu worker` entrypoint does; `run_task_worker` or `run_task_worker_until_idle`
over the app's tasks serves. The worker needs the server extra and the project's
durable store (`CAYU_DATABASE_URL` or `[tool.cayu.session_store]`); without
either it says so and runs no eval runs. Its runs use the execution profile the
web process admitted them under, so a target with process-local components,
whose profile differs between processes, can't move to a worker.

#### Spread a run's trials across worker processes

A run whose trials may run concurrently (its `max_concurrency` is above one)
doesn't have to run them all in the process that claimed it. That process, the
run's owner, opens the trials, and every process with the run's target
registered claims them one at a time from the durable store: the owner's own
trials and those of any worker that has no run of its own to claim. Each
process runs at most its share of the run's concurrent trials, and the store
never lets more than the run's `max_concurrency` run at once across all of them.

```bash
cayu worker evals --processes 4
```

`cayu worker evals` starts one process per CPU by default (see [use multiple CPU
cores](project-workers.md#use-multiple-cpu-cores)); `--processes N` chooses the
count. The processes of one `cayu worker NAME --processes N` share each run: with
`max_concurrency` 8, each runs at most two of its trials at once
(`ceil(8 / 4)`), so the run uses four cores instead of queuing eight sessions on
one (see [project workers](project-workers.md#one-process-is-one-cpu-core)). A
process started on its own counts as one and may take a run's whole
concurrency; `execution_capacity` still bounds every process. All the
processes must use the same durable store (SQLite allows one writer at a time,
so sustained use wants PostgreSQL) and run the same release: a process whose
target's execution profile differs from the one the run was admitted under
leaves its trials to the others.

The owner waits until every trial has a checkpoint, its own or another
worker's, and then aggregates them in trial order exactly as a run resumed from
its checkpoints does, so the published run has the same case and trial order,
aggregates and identities as one process running every trial. A worker lost
mid-trial keeps nothing: its trial's lease expires and the owner, or another
worker, claims the trial again under a new epoch. If the owner is lost, the next
owner takes the run over as before, opens its trials again, and keeps the
checkpoints already retained; trials other workers were still running then are
run again. Runs that stay in one process: scenario runs, runs with a
`recovery_policy` (it counts whole run attempts), workflow targets, and runs at
concurrency one. Direct runs of `cayu eval run` spread over processes with
`--processes` instead (see [multiple CPU cores from the
CLI](#multiple-cpu-cores-from-the-cli)).

A project may also declare one bounded default model judge without writing
Evals-specific Python:

```toml
[tool.cayu.evals]
price_book = "bundled-public"

[tool.cayu.evals.default_judge]
provider = "anthropic"
model = "claude-sonnet-4-6"
privacy_policy = "public-only"
allow_same_model = false
timeout_seconds = 120
max_input_tokens = 32768
max_output_tokens = 4096
max_total_tokens = 36864
max_estimated_cost = "0.1"
cost_currency = "USD"
```

The named provider must already be registered by the application. Cayu creates
a separate tool-free judge application, publishes only the declared route and
ceilings, and uses the provider's normal credential authority. It never infers
a judge from an API key or candidate route. `public-only` permits final output
and bounded public reference truth; `public-and-transcript` also permits the
retained transcript. Neither declaration permits private reference content.

`price_book = "bundled-public"` deliberately selects Cayu's packaged, dated
public-rate snapshot for generated candidate and judge cost enforcement, and for
the [run cost](#run-cost) of direct app plans from `cayu eval run`; it is never
inferred. Applications with negotiated or gateway pricing must continue to
publish one complete application-owned `PriceBook` through server
configuration. A judge cost ceiling requires a configured project price book.

Author-first launch readiness can additionally accept a per-trial candidate
cost budget from the Developer dashboard when the target publishes compatible pricing.
That value narrows only the reviewed launch, is retained in its accepted
exposure, and becomes a fail-closed observed-cost interruption threshold. As
with other runtime cost budgets, one provider completion can cross the
threshold before its usage is known, so the exposure remains labeled
`candidate_cost_not_hard_bounded` rather than misrepresenting it as a strict
pre-dispatch maximum.

When the declared route equals the candidate route, `allow_same_model = true`
is required to make that judge selectable for the candidate, and an operator
must still explicitly choose **Add same-model AI judge**. Cayu labels that
relation in the catalog, result, and report. Omit the declaration when no
project-wide judge decision has been made; deterministic evaluation and
retained-session promotion remain available.

Generated maintained-service factories carry an opaque
`ProjectControlPlaneContext` into `create_agent_service(...)`. Existing
factories continue to start unchanged, but `cayu check` reports
`EVALS_SERVICE_FACTORY_CONTEXT_MIGRATION_REQUIRED` until they are updated. Run
`cayu generate service-context --dry-run`, review the edit, then run
`cayu generate service-context`. Customized factories fail closed for manual
review instead of being rewritten heuristically.

An embedded authenticated Cayu server can attach exactly one trusted
`CorpusTarget` to a durable `SQLiteEvalStore` or `PostgresEvalStore`.
`EvalsConfig` is complete programmatic V1 wiring and is off by default:

```python
from cayu.evals import EvalExecutionCapacity
from cayu.storage import SQLiteEvalStore
from cayu.server import BasicAuth, EvalsConfig, ServerConfig, create_server
from cayu.storage.migrations import SchemaMode

eval_store = SQLiteEvalStore("cayu.db", schema_mode=SchemaMode.MIGRATE)
server = create_server(
    target.app,
    config=ServerConfig.protected(
        BasicAuth(username="operator", password=resolved_password),
        evals=EvalsConfig(
            target=target,
            store=eval_store,
        ),
    ),
)
```

The default explicit profile is also conservative and needs no additional
configuration. An application may enable repeated or concurrent trials only
when it owns a real reset boundary and publishes that promise explicitly:

```python
from cayu.evals import EvalExecutionProfilePolicyV1
from cayu.server import EvalsConfig

evals = EvalsConfig(
    target=target,
    store=eval_store,
    execution_profile_policy=EvalExecutionProfilePolicyV1(
        fixture_strategy="application_managed",
        reset_strategy="application_managed",
        effect_posture="isolated_application_authority",
        # Change this content revision whenever the fixture/reset boundary changes.
        isolation_revision="sha256:" + resolved_isolation_digest,
        max_trials=5,
        max_concurrency=2,
    ),
)
```

`isolation_revision` is an application-supplied SHA-256 content identity, not a
secret and not a callback. Declaring application-managed behavior is a truthful
operational contract: Cayu does not create, reset, or validate an external test
tenant on the application's behalf. Any managed fixture, reset, or isolated
effect claim requires that revision. Repetition or concurrency additionally
requires an application-managed reset strategy, and the configured scale can
only narrow the attached target's own limits.

For a host-owned FastAPI application, pass the same complete wiring directly to the
mount. The `CorpusTarget.app` must be the exact `CayuApp` being mounted:

```python
from cayu.evals import EvalExecutionCapacity
from cayu.storage import SQLiteEvalStore
from cayu.server import AuthenticatedAccess, EvalsConfig, mount_cayu
from cayu.storage.migrations import SchemaMode

eval_store = SQLiteEvalStore("cayu.db", schema_mode=SchemaMode.MIGRATE)
eval_capacity = EvalExecutionCapacity(max_active_trials=100)
mount_cayu(
    server,
    target.app,
    access=AuthenticatedAccess(dependency=require_operator),
    evals=EvalsConfig(
        target=target,
        store=eval_store,
        execution_capacity=eval_capacity,
    ),
)
```

An embedded mount must supply `access`; `OpenAccess` with Evals and an incomplete
`EvalsConfig` both fail construction. When `evals` is omitted, the dashboard keeps Evals
visible but marks execution and catalog operations not ready and names the missing target
or durable store wiring. An arbitrary embedded mount does not infer executable authority
from registered specialists. `cayu serve --dev` is different: project assembly creates trusted
loopback access, a project-local durable store when needed, and server-published targets
for registered specialists.

The target must reference the exact `CayuApp` attached to the server. Open
access, a disabled API, an in-memory store, incomplete wiring, or an unavailable
target identity rejects during construction and mounts no Evals execution
surface. `target`, `store`, and `execution_capacity` are excluded from
configuration serialization and diagnostics. `ServerSettings` does not deserialize application objects,
credentials, database handles, or executable targets from environment values;
applications resolve those trusted objects before constructing `EvalsConfig`.
`execution_capacity` is a process-local aggregate trial governor. Share one
`EvalExecutionCapacity` instance across every coordinator that should compete
for the same capacity domain. It defaults to 100 active trials, accepts larger
operator-selected values such as 10,000, and remains independent of each run's
`max_concurrency`. The per-run value bounds how much that run can request; the
shared capacity bounds how many trials cooperating runs may execute at once.
The default 100 is the N9 deployment target, not a power-of-two implementation
choice or a Runtime-wide maximum. Configure it from measured provider, session,
store, memory, and CPU capacity: every trial it admits runs on the same CPU
core, so past a few trials it buys overlap of model and command time, not
throughput (see [how many trials one process runs
well](#how-many-trials-one-process-runs-well)). Durable per-run `max_concurrency` fields have the
separate portable representation limit 2,147,483,647 so PostgreSQL, SQLite, and
browser clients reject an out-of-range value before storage.

The protected `/api/evals` surface imports and downloads immutable corpora,
lists corpora/suites/cases, creates and lists runs, reads status and terminal
results, requests cancellation, checks comparison compatibility, and downloads
deterministic JSON or standalone HTML reports. Run admission requires an
`Idempotency-Key` header; Cayu persists only a target-scoped SHA-256 digest of
that value. HTTP documents can select only a stored corpus revision, suite, and
bounded concurrency, and can contract model steps or run-scoped token,
tool-call, elapsed-time, and server-priced cost limits. They cannot broaden the
target request or carry an application, import path, provider
credential, callback, PriceBook, tool/environment wiring, request template, or
another target.

Every Evals request authenticates before its handler runs, and JSON request
bodies cross a byte ceiling before parsing. Corpus import compiles every suite
against the attached target before the immutable revision is saved. Run
creation repeats the selected-suite compatibility check before persisting
admission, and the provider is never invoked in either path. A shared store is
filtered at its query and claim boundaries by target key; another target's
corpora and runs are neither exposed nor claimed by this server.

HTTP admission records a bounded server-verified subject/tenant projection, or
an explicitly unattributed HTTP source when the server is configured for open
access, alongside those contractions. It contains no authentication claims or
executable authority. The worker combines that durable invocation with the
current server-owned target and may only narrow the target's request. A stored
HTTP run that tries to inherit host-asserted SDK origin is rejected rather than
laundered across the server boundary.

The embedded coordinator claims persisted work with the store's private token,
epoch, and expiring lease, then invokes the same compiled execution core used by
the SDK/CLI `run_corpus_suite(...)` entry point. It heartbeats ownership,
observes durable cancellation, cancels fresh execution cooperatively, and
atomically publishes one credential-scanned terminal result. Ownership loss
stops local work without publishing. Controlled shutdown cancels and releases
still-owned work so another process or restart can claim it; an unclean stop
remains recoverable after lease expiry. No partial run is ever represented as
passed.

Claim monitoring uses `EvalStore.load_run_observation(...)`, a bounded projection
of only run ID, status, attempt count, update time, and public ownership epoch and
lease expiry. Built-in in-memory, SQLite, and PostgreSQL stores implement that
projection without loading or parsing the immutable invocation, execution
profile, or scenario progress. Full `load_run(...)` validation remains in the
admission, explicit reconstruction, and publication paths where the complete
contract is required. The coordinator also uses
`heartbeat_run_observation(...)`; the existing full-record `heartbeat_run(...)`
API remains available to callers that need it. File-backed SQLite observations
use a dedicated read-only WAL connection, so status reads do not queue behind
that store instance's writer executor.

`EvalStore.wait_for_run_terminal(...)` is the application-facing bounded wait.
Each call is limited to at most 300 seconds, returns `None` immediately for an
unknown run, returns an `EvalRunObservation` for a terminal run, and raises
`TimeoutError` when its deadline expires. Its adaptive polling starts no faster
than 50 ms and backs off to a caller-selected ceiling of at most one second; the
default ceiling therefore bounds transition-observation latency to one second
plus one status-read operation. The coordinator applies the same exponential
backoff between heartbeats. A configured polling interval slower than one second
remains an explicit operator choice and is also the resulting observation-latency
bound. Callers load the immutable result once after observing `completed` instead
of repeatedly loading both the result and full run record.

The fence covers publication, not external side effects. If a lease is lost
after a model request began, recovery may execute the candidate and judge calls
again; Cayu does not claim exactly-once model calls. Only the current fenced
owner can publish, and the terminal run's `attempt_count` records how many
ownership epochs were issued. Corpus trial/case/assertion ceilings and the
configured concurrency bound each attempt; operators should also apply normal
provider budgets and rate limits to judge apps.

SQLite is the embedded single-database choice. PostgreSQL permits multiple
server processes to compete safely for the same target's queued work through
fenced claims. This is not an arbitrary target registry, generic queue, remote
worker protocol, or hosted eval service.

One process may construct several `SQLiteEvalStore` instances over that embedded
database. Claim-heartbeat, trial-checkpoint, and terminal-result commits therefore
use an explicit `SQLiteEvalWriterContentionPolicy` instead of accidentally
inheriting the generic five-second SQLite timeout. The default gives each database
lock attempt 250 ms, retries with cancellation-aware exponential backoff from
10 ms through 250 ms, and stops after a cumulative 60 seconds. That cumulative
budget begins before a caller enters the store instance's writer queue, so local
queueing cannot multiply the bound. Applications may pass a narrower policy to
`SQLiteEvalStore(writer_contention_policy=...)`; every duration must be finite and
positive.

Each retry begins a fresh transaction. Claim ID, ownership epoch, lease expiry,
and run status are checked only after `BEGIN IMMEDIATE` acquires the writer lock,
so waiting never lets stale authority publish. Cancellation settles the current
lock attempt and rolls back before it is delivered. If the total contention
budget expires, the store raises `EvalStoreTransientContention`. The embedded
coordinator keeps a completed trial attached to its current execution and retries
that exact checkpoint after bounded, cancellation-aware pauses; it does not make
the run claimable while the completed result exists only in memory. A deferred
final-result publication may release the run for recovery because all of its trial
checkpoints are already durable. Neither case is marked `execution_failed`, while
a contended heartbeat keeps the current execution attached and retries. A competing claim cannot be published
while that SQLite writer lock is held; after the lock is acquired, the transaction
either renews the still-live exact claim or reports authoritative claim/lease loss.
Already committed trial checkpoints remain available, and a deferred final-result
publication can rebuild from them without rerunning those trials. Process loss
before a completed trial checkpoint commits still requires the target's normal
durable idempotency or reconciliation boundary, as described above; live contention
exhaustion alone does not manufacture that redispatch boundary.

Structured `cayu.storage.evals_sqlite` log records expose
`cayu_eval_store_event` values for `sqlite_writer.lock_wait`,
`sqlite_writer.retry`, `sqlite_writer.contention_exhausted`,
`sqlite_writer.claim_lost`, and `sqlite_writer.permanent_storage_failure`.
Records also carry the operation, bounded run ID, attempt count, accumulated
wait, and next retry delay. Other SQLite eval mutations retain the shared
five-second policy. Debug-level structured records separately identify
`run_status_read`, `full_run_rehydration`, `checkpoint_write`, and
`result_publication`; each includes elapsed duration, while worker-originated
checkpoint and publication records work consistently across store backends.

### Suite-centred runtime reads

Server contract 63 adds three authenticated read endpoints under `/api/evals`:

- `GET /suite-views` lists authored definitions and corpus suites. Omit
  `target_key` for all configured targets, or provide it for one target. `limit`,
  `cursor`, and `max_result_bytes` bound the page.
- `GET /suite-views/{suite_key}` returns suite metadata, case definitions with
  their latest published outcomes, and run history. Cases and runs have separate
  `cases_cursor`/`cases_limit` and `runs_cursor`/`runs_limit` parameters.
- `GET /run-views/{run_key}` returns run metadata, progress, and case evidence.
  `compared_with` selects another run/result; otherwise the approved baseline is
  used when available. Case results use `cases_cursor` and `cases_limit`.

Use the opaque identifiers returned by these endpoints. A cursor is bound to
its query scope; it cannot be reused for another suite or comparison. Page
responses include `items`, `next_cursor`, `has_more`, and `total`. A null total
means the exact count is unavailable; it is never inferred from page length.
An individual response that exceeds the requested byte bound returns HTTP 413.

Authored definitions use `baseline_scope: "execution_group"` and have a null
suite-level `baseline`. Each history run exposes its exact corpus/suite identity
and that execution group's baseline, including approving actor, time and
generation. `baseline_result` supplies the baseline's case counts, judge score
and other retained metadata without another client request. Different authored
execution groups can have different baselines;
no single aggregate baseline or aggregate comparison is inferred. Corpus
suites use `baseline_scope: "suite"` and expose their own baseline directly.

Case counts keep `passed`, `failed`, `error` and `unavailable` disjoint. Display
`flaky` separately as **Flaky variability (overlapping)**: it counts cases with
both passed and nonpassed trials, including a case that passes its configured
minimum-pass threshold. Do not add it to the outcome counts or total. During a
live run, only settled cases contribute outcomes; incomplete cases are reflected
in trial progress until the complete trial policy can be applied.

The `eval_suite_views` capability is read-only. Both full-access and member
roles can use these three endpoints; existing launch, approval, baseline and
other mutation permissions remain full-access. Missing configuration or an
adapter without suite-view support returns HTTP 409. These runtime reads do not
change the bundled Evals page's separate UI contract.

Run identities distinguish native durable runs from captured results. Missing
native run IDs, source sessions, actors, start/finish times and candidate
profiles remain null rather than being inferred from HTTP access or labels.
A fresh result selector preserves its result identity and includes native actor,
profile and timing metadata when its catalog retains a native-run link.
Run result cases support optional `case_filter=regressed|improved|failing|flaky`;
omit it for all cases. Filtering covers the complete bounded result before
pagination. `results.total` counts matching cases, while run and comparison
summaries retain whole-run counts. Directional filters include tradeoffs;
`failing` includes failed, error and unavailable outcomes; `flaky` is the
separately labelled overlapping variability count. Case cursors bind the filter,
resolved current and comparison result revisions, and baseline generation.
Reusing a cursor after any of those values changes returns HTTP 422; restart
from the first page after changing a filter or baseline.

Published case presentations retain assertion outcomes, reliability, output
preview availability and truncation. Candidate token totals are exact decimal
strings and explicitly distinguish complete from partial evidence. A complete
total requires positive complete usage evidence for every trial. Missing or
unavailable usage evidence contributes no observed tokens; known partial usage
remains a partial observation rather than a complete total. They cover
candidate execution only; aggregate monetary cost is unavailable, while retained
per-check evidence remains available in case results.

Live progress is one atomic lifecycle/terminal-outcome observation. A case is
classified only after all trials required by its immutable trial policy have
settled. Published results supersede checkpoints. Failed or cancelled runs
without retained results report unavailable progress instead of claiming zero
work. No claims, raw checkpoint payloads or private error strings are exposed.
Comparisons reuse the result comparator in both directions: a regression only,
an improvement only, both, or neither produces `regression`, `improvement`,
`tradeoff`, or `tie`. Pending, unavailable, missing-baseline and incompatible comparisons have
no verdict. Terminal runs without a result are unavailable, not pending. Named
comparison selectors are resolved even while the current run is pending.
Unavailable and incompatible comparisons retain their reasons. Both regression
and improvement details use `baseline_*` for the compared result and `current_*`
for the selected current result, including status, score and reliability.
The run read's `compared_run` carries the selected run/result's metadata and
counts; its case evidence is retained beside each current case. Run metadata
also includes the suite name and specialist. Baseline and compared metadata use
a nonrecursive projection: they do not trigger a chain of further comparisons.
Check definitions include an explicit `judge` flag alongside their label and
complete specification.

Built-in memory, SQLite and PostgreSQL eval stores implement the optional
`suite_views` extension. Custom stores opt in with `suite_views = True` and
implement `list_view_index(EvalViewQuery)`,
`load_latest_case_results(EvalCaseHistoryQuery)`,
`load_run_view_snapshot(run_id)`, and `load_result_run_view_snapshot(result_revision)`.
The result lookup uses the catalog’s recorded native-run linkage without scanning
history. Captured results have no native linkage. A linked snapshot must publish
the requested result revision; all run/result scope validation still applies.
Index reads must enforce the complete target and immutable-suite scope before pagination, including configured-target
filters. Latest-case reads return at most one result reference per requested
case. Run snapshots must atomically observe lifecycle and unique terminal
(case, trial-number) outcomes without acquiring or exposing a worker claim.
Stores without this extension remain explicitly unavailable; the server does
not scan their complete histories as a fallback.

#### Summary tables (storage revision 154)

Suite views read summary rows, not whole documents. A result document holds
every trial's evidence and can reach 40 MB, so decoding results, corpora and
trial checkpoints on every request made the Evals pages take seconds. Since
storage revision 154, SQLite and PostgreSQL eval stores (`view_summaries = True`)
keep:

- `cayu_eval_suite_catalog`: each corpus suite's specification and its cases'
  specifications, cut out of the corpus document by a trigger on
  `cayu_eval_suites`.
- `cayu_eval_trial_checkpoint_summaries`: each trial checkpoint's status, score,
  diagnostic code and size, kept by triggers on the checkpoints, so a live run
  view never parses a checkpoint.
- `cayu_eval_result_summaries` and `cayu_eval_case_outcomes`: a result's counts,
  scores, usage and catalog metadata, and each case's canonical presentation and
  evidence. The store writes them in the same transaction as the result record.
- `cayu_eval_result_comparisons`: the comparison of two results, a pure function
  of the pair. Publication records a result's comparison with its suite baseline,
  selecting a baseline records the suite's latest 20 runs' comparisons in the
  background, and a reader records any other pair the first time it compares it.

Summary rows are deleted with the result, checkpoint or suite they summarize.
The migration fills the catalog and checkpoint summaries from existing data.
A result published before revision 154, or by an older binary, has no result
summary; a run view then derives it from the document and records it. Write
them ahead of time with `cayu eval runs rebuild-summaries --write`, and check a
run's stored summary against a recompute from its result with
`cayu eval runs check RUN_ID` (exit status 1 when they differ). Both take
`--sqlite PATH` or `--postgres DSN`, or read the project's store. A page's
values are the same either way: `cayu.server._eval_view_reader.EvalViewReader`
with `use_summaries=False` derives every value from the documents, and the
tests compare the two on random histories.

`GET /run-views/{run_key}/status` is what a live run page polls: one run row
with `status`, `completed_trials` and an opaque `version` that changes whenever
anything the run view shows can change (lifecycle, result, trial checkpoints,
scenario progress, the suite baseline). It answers with an `ETag`, and with an
empty `304` to a matching `If-None-Match`. The dashboard reloads the run view
only when the version changes.

### First-class dashboard Evals area

The **Evals** navigation area is available when `surfaces.eval_suite_views.read`
is enabled. `/evals` lists authored and corpus suites with server-provided case
counts, latest runs, recorded origins, verdicts and baseline approval metadata.
`/evals/suites/:id` shows the baseline scope, independently paged runs and cases.
Authored suites use a baseline per exact execution group, never one aggregate
baseline across unrelated selections.

`/evals/runs/:id` compares against the approved baseline or the run selected in
**Compared with**. Regressed, Improved, Failing and Flaky filter the full run
before pagination. Flaky measures variability and overlaps the settled outcome
counts; it is never added to passing or total cases. Missing provenance, usage,
output, source-session and trace linkage are shown as unavailable, without
reconstructing facts from a display label. The case drawer shows retained
trial outputs and checks, including judge scores and reasons. The collapsed
**Details** section retains lifecycle, all six result dimensions, manifests,
evidence and trial policies, pricing, revisions, raw results and reports.

**Settings** holds execution profiles and readiness reasons, configured judges
and limits, corpus import, memory reports, scenario editing and full suite
and judge authoring. **New suite** and **Run suite** keep the existing checked
immutable authoring and launch workflow reachable. Corpus imports preserve the
selected bytes after bounded preflight; strict duplicate-key, UTF-8, portable
JSON and corpus validation remain server-owned.

Members may read suite and run comparison views. Launch, cancellation, baseline
approval, session evaluation and authoring require full access. Native lifecycle,
report and retained trace-link reads currently require full access too. The
server remains authoritative for every request; client controls only mirror
its role and capability policy. A missing `eval_suite_views` capability produces
an unavailable screen without probing the absent endpoints.

Launches use a cryptographically random `Idempotency-Key`. An ambiguous retry of
the same exact launch reuses the key. Baseline approval binds the result revision,
expected baseline generation and operation ID. Cancellation requests a durable
server transition; it does not fabricate a local terminal state. Reads use
independent cursor identities and abort observation when navigation supersedes
them. Old `/evals?tab=runs&run=…` and result links redirect to the corresponding
run page; old corpus/suite links resolve their complete selector from the catalog.

The session-side **Run on current app** action uses the same retry registry and run
worker. It executes through the current server-published application target, not the
hermetic `[tool.cayu].eval_target`. Its request identity includes the captured candidate
revision and every execution setting, so changing a bound creates a new admission
identity while an ambiguous retry of unchanged work remains idempotent. Successful
launch opens the ordinary Evals run view; there is no dashboard-only execution engine.

A completed run exposes the complete safe published graph. The result view
shows target release/AppManifest identity, run/case/trial status and score,
duration, evidence completeness, output availability/truncation, usage,
observed or unavailable cost, diagnostics, and every assertion's structural
evidence. Cases and trials are selected rather than rendering as many as 10,000
assertion results into the DOM at once. JSON and standalone HTML downloads come
from the server's deterministic report endpoints. Only the actively viewed
complete result graph is retained by the query cache; switching runs or leaving
the result view evicts it immediately.

Comparison also remains server-authoritative. The dashboard uses the suite's
approved captured or fresh result by default; the operator can instead select
or paste another immutable `sha256:` result revision. The server returns both
origin-aware catalog records, its typed compatibility verdict, and immutable
summaries side by side. Different
application releases are allowed, while changed corpus, suite, case, assertion,
evidence-policy, target-key, or applicable-pricing contracts are explicitly
incomparable. For compatible runs, status regressions and score drops beyond the
selected tolerance are reported at run and case scope. The browser never invents
a baseline or a universal regression score.

Fresh authored-suite results retain both identities required for that decision.
The exact accepted-exposure revision remains the immutable preview, admission,
worker, and result identity. Comparison derives a separate compatibility revision
that excludes application-release and presentation metadata only; candidate and
runtime identity, target material, isolation, evidence, resource ceilings, selected
work, and pricing remain comparison-relevant and fail closed on drift.

The SDK, server, dashboard, JSON, HTML, and CLI share that same comparison
projection. `compare_eval_results(...)` accepts captured and fresh origins;
`eval_result_to_json(...)` and `render_eval_result_html(...)` report either
origin without reading an application or recomputing assertions.
`corpus_execution_comparison_to_json(...)` and
`render_corpus_execution_comparison_html(...)` render the shared comparison.
An incompatible comparison contains only typed mismatch reasons and result
summaries—never fabricated regressions.

### Curating evals from the CLI

These commands call the server API the Evals area calls, so a terminal or a coding agent
can list and open suites and runs, cancel a run and download its report, add a finished
session to a suite, approve a baseline, calibrate an AI judge and check, prepare, run and
approve production scenarios without the browser:

```console
cayu eval targets list
cayu eval suites list
cayu eval suites show SUITE
cayu eval suites draft --new refund-regressions --file suite.json
cayu eval suites check --file suite.json --save
cayu eval suites run SUITE --preview
cayu eval runs list
cayu eval runs show RUN_ID
cayu eval runs cancel RUN_ID
cayu eval runs report RUN_ID --json-output result.eval-result.json --html-output report.html
cayu eval add-session SESSION_ID --suite SUITE --mode case --preview
cayu eval baseline approve RUN_ID
cayu eval calibrate --suite SUITE --case CASE_ID --assertion ASSERTION_ID \
  --evidence evidence.json --labels labels.json --preview
cayu eval corpora import evals.json
cayu eval scenario check --session SESSION_ID
cayu eval scenario prepare-fixture REQUIREMENT_ID --session SESSION_ID
cayu eval scenario run --scenario REVISION
cayu eval scenario approve RUN_ID --event CHECKPOINT_ID
```

| Developer dashboard | CLI | Server API |
| --- | --- | --- |
| **Evals** suite list | `cayu eval suites list` | `GET /api/evals/suite-views` |
| A suite's page | `cayu eval suites show SUITE` | `GET /api/evals/suite-views/{suite_key}` |
| **Settings**: readiness, **Execution profiles**, the project's judges | `cayu eval targets list` | `GET /api/evals/targets` |
| **New suite**, **Edit suite** | `cayu eval suites draft (--new SUITE_ID \| SUITE) --file FILE` | `GET /api/evals/targets`, or `GET /api/evals/suites/{suite_revision}` |
| **Check suite**, **Save revision** | `cayu eval suites check --file FILE [--save] [--parent REVISION]` | `POST /api/evals/suites/preview`, then `POST /api/evals/suites` |
| **Run saved revision**: **Check launch**, **Run selected** | `cayu eval suites run SUITE [--case CASE_ID ...] [--preview]` | `POST /api/evals/suites/{suite_revision}/runs/preview`, then `POST /api/evals/suites/{suite_revision}/runs` |
| A corpus suite's **Run suite** | `cayu eval suites run SUITE [--max-concurrency N] [--preview]` | `GET /api/evals/targets` and `GET /api/evals/corpora/{corpus_revision}`, then `POST /api/evals/runs` |
| A target's runs | `cayu eval runs list` | `GET /api/evals/runs` |
| A run's status, progress and failed candidate runs | `cayu eval runs show RUN_ID` | `GET /api/evals/runs/{run_id}` and `GET /api/evals/run-views/{run_key}` |
| **Cancel** on a run | `cayu eval runs cancel RUN_ID` | `POST /api/evals/runs/{run_id}/cancel` |
| **Download JSON** and **Download HTML** on a run | `cayu eval runs report RUN_ID --json-output FILE [--html-output FILE]` | `GET /api/evals/runs/{run_id}/report.json` |
| **Add to evals** on a session | `cayu eval add-session SESSION_ID ...` | `POST /api/evals/sessions/{session_id}/additions/preview`, then `POST /api/evals/sessions/{session_id}/additions` |
| **Approve as baseline** on a run | `cayu eval baseline approve RUN_ID` | `GET /api/evals/runs/{run_id}/result`, then `POST /api/evals/results/{result_revision}/baseline` |
| A session's captured evaluation details: **Preview score** | `cayu eval capture preview SESSION_ID ...` | `POST /api/evals/sessions/{session_id}/evaluation/preview` |
| **Save evaluation** | `cayu eval capture save SESSION_ID ...` | `POST /api/evals/sessions/{session_id}/evaluation/preview`, then `POST /api/evals/sessions/{session_id}/evaluation/save` |
| **Approve baseline** of a saved captured evaluation | `cayu eval baseline approve --result REVISION` | `GET /api/evals/results/{result_revision}`, then `POST /api/evals/results/{result_revision}/baseline` |
| **Run on current app** | `cayu eval capture run SESSION_ID ...` | `POST /api/evals/sessions/{session_id}/evaluation/preview` and `GET /api/evals/targets`, then `POST /api/evals/sessions/{session_id}/evaluation/launch` |
| **Judges and calibration**: **Check calibration**, **Run calibration** | `cayu eval calibrate --suite SUITE --case CASE_ID --assertion ASSERTION_ID ...` | The suite's `GET /api/evals/suites/{suite_revision}` or `GET /api/evals/corpora/{corpus_revision}`, then `POST /api/evals/judge-calibrations/preview` and `POST /api/evals/judge-calibrations` |
| **Settings → Import / export**: import, saved corpora, **Download** | `cayu eval corpora import FILE`, `cayu eval corpora list`, `cayu eval corpora download REVISION --json-output FILE` | `POST /api/evals/corpora`, `GET /api/evals/corpora`, `GET /api/evals/corpora/{corpus_revision}/download` |
| **Production scenarios** library | `cayu eval scenario list`, `cayu eval scenario show REVISION` | `GET /api/evals/scenarios`, `GET /api/evals/scenarios/{scenario_revision}` |
| **Check readiness** and **Save** | `cayu eval scenario check ... [--save]` | `POST /api/evals/scenarios/preview`, and `POST /api/evals/scenarios` |
| **Run scenario** | `cayu eval scenario run ...` | `POST /api/evals/scenarios/preview` and `POST /api/evals/scenarios`, then `POST /api/evals/scenarios/{scenario_revision}/runs` |
| **Prepare fixture**, then **Save** | `cayu eval scenario prepare-fixture REQUIREMENT_ID ...` | `POST /api/evals/scenarios/preview`, `POST /api/evals/scenarios/artifacts/{requirement_id}/materialize`, then `POST /api/evals/scenarios` |
| **Approve** and **Deny** on a scenario run | `cayu eval scenario approve RUN_ID`, `cayu eval scenario deny RUN_ID` | `GET /api/evals/runs/{run_id}`, then `POST /api/evals/runs/{run_id}/scenario-approval` |

They reach the project's running server, `cayu serve`'s `http://127.0.0.1:8000`, or
`--server-url URL`, including a mount prefix. For a protected server, set the complete
Authorization header in `CAYU_API_AUTHORIZATION`, or name another variable with
`--authorization-env`; HTTPS is required outside loopback. With `--application NAME` they
reach a Cayu Cloud Agent instead, signed in as `cayu cloud` is (`--context` selects its
context, and `--organization` the Organization to act in). Each prints a JSON envelope: `{"ok": true, "operation": ..., "result": ...}`, whose
result names the server (`server_url`) or the Agent (`application_id`), or `{"ok": false,
"error": {"category": ..., "message": ...}}` with exit code `2`. `--table` prints text.

`corpora` is **Settings → Import / export**. `corpora import FILE` checks a portable corpus
file locally, then imports it into the server's eval store, checked against the eval target it
names, and returns its catalog `entry` and each suite's `id` with the `suites show` command
that opens it; a revision is its content, so importing it again changes nothing. `corpora
list` lists the default eval target's saved corpora, or `--target-key KEY`'s, newest first.
`corpora download REVISION --json-output FILE` writes a saved revision as the server's
**Download** serves it, the file `cayu eval validate` and `cayu eval run --corpus` read.
**Settings → Memory reports** has no server command: `cayu eval memory-report REQUEST_JSON`
builds the same report from the same request, without checking it against stored results.

`suites list` lists authored and corpus suites, each with its opaque `id`, case count, latest
run and baseline, and the reported series that `cayu eval run --report-to` publishes;
`--target-key KEY` keeps one eval target's. `suites show SUITE` returns the suite, a page of
its cases with their latest outcomes and a page of its runs, newest first. A reported series
(`suite.source` is `reported`) stores no case definitions, so its `cases` is null and its
`runs` are the reports.
Pass the `id` to `suites show` and to `add-session --suite`. A page's `next_cursor` goes to
`--cursor` (`--cases-cursor` and `--runs-cursor` for `suites show`), and `--limit`
(`--cases-limit`, `--runs-limit`) sets the page size.

`runs list|show|cancel` and `baseline approve` are
[`cayu cloud eval runs` and `cayu cloud eval baseline`](cayu-cloud.md#running-an-agents-evals),
with the same implementation: with `--application` they give the same answers. `runs list`
lists the runs of every eval target, newest first, or only `--target-key KEY`'s, filtered
by `--status`.
`runs show` also returns a scenario run's `scenario_progress`: each trial's `phase`, and for
a trial awaiting approval the checkpoint it waits on (`pending_event_id`) and its tool
(`pending_tool_name`). `runs cancel` asks the server to cancel the run; its running trials
stop and it ends `cancelled`, and cancelling a run that already ended changes nothing.
`runs report` writes a completed run's JSON report to `--json-output FILE`, as the server
renders it (the file `cayu eval report` and `cayu eval compare` read), and its standalone HTML
report to `--html-output FILE`, rendered from that JSON by the renderer the server's
`report.html` uses; a run without a completed result fails with `eval_run_unfinished`.
`baseline approve` decides over the baseline's current generation; approving the run that is
already the baseline changes nothing. A run of an authored suite is one execution group, so
the approval sets that group's baseline. When its answer is lost, the error's
`commands.continue` repeats the same decision with `--operation-id ID --expected-generation
N`, and a baseline that has moved past generation `N` since fails with
`eval_baseline_conflict` instead of being overridden.

`add-session` is [Add a session to a suite](#add-a-session-to-a-suite) from a terminal. A
runnable case starts from the commit its session's coding checkout was at, when the
environment recorded it; the plan's `workspace` says whether it did and why not
([A session's workspace as a fixture](#a-sessions-workspace-as-a-fixture)).

`targets list` is **Settings**' readiness: every eval target the server publishes and its
`default_target_key`, each with `execution_profile_ready`, its `execution_profile` or the
`execution_profile_diagnostics` that say why it can't run, its `max_trials`,
`max_concurrency`, `max_timeout_seconds` and `max_steps`, its pricing
(`cost_budget_available`, `cost_budget_currencies`), and its `judge_profiles` with their
candidate-route relation (`judge_profile_routes`).

`suites draft|check|run` are the [suite editor](#developer-dashboard-create-and-run-an-evaluation).
A suite draft is the editor's material (`schema_version` 3): the suite's `id`, `target_key`,
`name`, `description`, `trial_request` (`trials`, `timeout_seconds`, `minimum_passed_trials`,
`max_concurrency`) and `cases`. Each case has an `id`, a `name`, a `stimulus`, either
`{"kind": "simple_input", "input": {"messages": [{"role": "user", "text": ...}]}}` or a saved
scenario's `{"kind": "scenario", "scenario_id": ..., "scenario_revision": ...}`, and its
`assertions` in the corpus assertion format; an AI judge with weighted criteria is a
`structured_model_judge` check with its `rubric`, `threshold` and judge profile
(`judge_profile_key`, `judge_profile_revision`). `suites draft --new SUITE_ID --file FILE`
writes **New suite**'s draft: one case with sample input and the completed-session check, on
`--target-key KEY` (default: the server's default target) and named `--name NAME`. `suites
draft SUITE --file FILE` writes a saved authored suite's draft, as **Edit suite** opens it, and
prints `commands.check`, which saves the edited file as that revision's child (`--parent
REVISION`), so cases it leaves unchanged keep their link to the session they were added from.
The file must not exist yet, so no edits are overwritten.

`suites check --file FILE` is **Check suite**: it returns the canonical `suite` revision, its
`suite_id` (the id `suites show` and `suites run` take), `ready`, and the `diagnostics` that
block saving. The file may also hold a saved revision's JSON, made a draft as **Edit suite**
makes it. A ready check prints `commands.save`; `--save` saves the revision, as **Save
revision** does, and prints `commands.check_launch`. A revision is its content, so saving it
again changes nothing and a lost save answer is retried by running the command again. A
revision already saved under another parent, or a `--parent` that isn't a saved revision of
the same suite on that server, fails with `suite_conflict`, and a scenario a case runs that changed after the check with
`suite_scenarios_changed`.

`suites run SUITE` runs a saved suite under an operation ID, its `Idempotency-Key`, and
returns once the runs are admitted, with `commands.list` to follow them. For an authored suite
it is **Run saved revision**: `--case CASE_ID` (repeatable) selects a subset, `--max-cost
AMOUNT [--currency CODE]` sets the maximum cost per trial, and the suite's trial policy sets
the concurrency. The command checks the launch first (`preview`: the selection, one launch
group per execution profile, and the maximum work, `exposure`), then admits one run per
group. `--preview` is **Check launch**: it runs nothing and prints `commands.run`, which admits
that reviewed launch with `--operation-id ID --expected-exposure-revision REV` and one
`--expected-execution-profile CASE_ID[,CASE_ID...]=REV` per group. For a corpus suite it is
**Run suite**: the whole suite, `--max-concurrency N` (default `1`) trials at a time, with the
`bound` `cayu cloud eval run` states, and its `commands.run` pins `--operation-id ID
--expected-execution-profile-revision REV`. A run with these pins sends that admission first,
as given, so it answers with the runs the key already admitted, also after a deploy changed
the current execution profiles. A selection the server can't run fails with
`suite_launch_not_ready` and its diagnostics, reviewed work that changed since with
`suite_launch_changed`, an operation ID that admitted another launch with
`operation_id_conflict`, and a lost answer with `outcome_unknown` and `commands.continue`.

`calibrate` is the [calibration workbench](#developer-dashboard-calibrate-an-ai-judge). It
picks one structured AI judge check (`structured_model_judge`) of one case of a saved suite,
authored or corpus, by the suite's `id`, the case's id and the check's id. `--evidence FILE`
holds the fixed evidence as one JSON object: `final_output`, the candidate answer to judge;
`task`, the request it answered (default: the case's name); `transcript`, only when the
check judges the transcript; and `source_id`, an operator-declared source (default:
`ASSERTION_ID-known-evidence`). `--labels FILE` holds a human score from `0` to `1` for each
criterion of the check's rubric, by criterion id, such as `{"correctness": 1, "usefulness":
0.5}`. `--trials N` repeats the judge call (default `3`, at most `10`), and
`--calibration-id` names the calibration (default `ASSERTION_ID-calibration`): the defaults
are the workbench's.

The command previews the calibration, which states the judge work and its token and cost
ceilings and calls no judge, then runs it under a run ID. `--preview` stops after the
preview and prints `commands.run`, the command that runs that reviewed definition with
`--run-id ID --expected-definition-revision REV`. The run's answer, `report`, is the stored
report, which keeps every trial's judgment, its absolute error against the human aggregate
and its pass agreement. Running `commands.run` again returns that stored report without
another judge call, also after a server restart; evidence or labels files changed since the
preview are refused with `calibration_changed`, and a run ID that already ran other input
with `run_id_conflict`. A check the server can't run now, such as one whose judge profile
changed, fails with `calibration_not_ready` and the server's `diagnostics`; a `--run-id` that
already has a stored report still returns it. A lost or late answer fails with
`outcome_unknown` and the same `commands.run`: the server returns the report if it stored one, and runs the judge again if
the earlier run stopped before storing its report. A calibration answers once its judge calls
finish, so its `--timeout-seconds` defaults to `600`. Calibration never runs the candidate
agent, its tools or its sessions. The two files are the calibration's draft, which the
workbench keeps only in its open tab.

`capture` is a session's [captured evaluation details](#click-to-evaluate-captured-sessions).
`capture preview SESSION_ID` is **Preview score**: it returns the capture's `baseline_revision`,
the `candidate` (the retained `evidence`, the suite and case, and their checks), its
`captured_score` over that evidence, and whether the session can run afresh
(`runnable_conversion`) or as a scenario (`scenario_conversion`). Without options the candidate
is the one the capture proposes; `--suite-id`, `--suite-name`, `--case-id`, `--case-name` and
`--assertion JSON` (repeatable, in the corpus assertion format, in place of the proposed
checks) edit its draft, as the details do. Nothing runs or is saved. The preview prints
`commands.save` and, for a runnable session, `commands.run`, which repeat the options with
`--expected-candidate-revision REV`: when the session's evidence or the options no longer give
that candidate, they fail with `capture_changed` and do nothing. `capture save` is **Save
evaluation**: it records the captured result (`record`) and its suite's `suite` id, and
prints `commands.baseline` and `commands.show`; a result is its content, so saving it again
changes nothing. `baseline approve --result REVISION` approves a saved result, such as that
one, as its suite's baseline, with the same decision, continuation and
`eval_baseline_conflict` as `baseline approve RUN_ID`. `capture run` is **Run on current
app**: it runs the session's input afresh on the current release with the candidate's checks,
under an operation ID, with `--trials`, `--max-concurrency`, `--trial-timeout-seconds` (default
`300`), `--max-steps`, the per-trial limits `--max-total-tokens`, `--max-tool-calls` and
`--max-elapsed-seconds`, and `--max-cost AMOUNT [--currency CODE]`. It returns the captured
`record` and the admitted `run`, with `commands.show`. Its `commands.continue` repeats that
admission with `--operation-id ID --expected-candidate-revision REV
--expected-execution-profile-revision REV`, so it answers with the run the key admitted while
the session's captured evaluation is unchanged. The candidate records the release it is
evaluated on, so a deploy changes it too, and the server checks it before it replays a launch:
a continue command whose candidate changed fails with `capture_changed` and `commands.list`,
since whether its key admitted a run is then unknown. A session that can't run afresh fails
with `capture_not_runnable`, an operation ID that admitted another run with
`operation_id_conflict`, and a lost answer with `outcome_unknown` and `commands.continue`.

`scenario` is the [production scenario editor](#portable-multi-stage-scenarios). `check` and
`run` take the scenario from `--file FILE` (a revision `scenario show` printed, as
`result.scenario`, or a draft without `revision`), from `--session SESSION_ID` (the scenario
the finished session's capture proposes) or from `--scenario REVISION` (a saved revision
from `scenario list`), and the launch settings the dashboard offers: `--environment NAME`,
`--trials N`, `--max-concurrency N`, `--trial-timeout-seconds N` (default `300`), `--max-steps
N`, the per-run limits `--max-total-tokens`, `--max-tool-calls` and `--max-elapsed-seconds`,
`--max-cost AMOUNT [--currency CODE]` and, for each file requirement, `--artifact
REQUIREMENT=ARTIFACT_ID`. `check` is **Check readiness**: it returns the scenario's revision
and its `preflight` (`ready`, the reviewed `binding` or the `diagnostics` with their
remediation) and runs nothing; `--save` also saves the revision to the library. A ready check
prints `commands.run`, which runs that revision under a fresh `--operation-id`, pinned with
`--expected-scenario-revision` (unless the source is `--scenario`),
`--expected-binding-revision` and `--expected-execution-profile-revision`.

`run` checks the scenario, saves its revision and admits one run of the binding the check
reviewed, with the operation ID as its `Idempotency-Key`, and returns the admitted `run`;
`cayu eval runs show RUN_ID` (`commands.show`) follows it. Its `commands.continue` repeats
that admission with `--scenario REVISION --operation-id ID --expected-binding-revision REV
--expected-execution-profile-revision REV`; until the scenario is known to be saved, it names
the scenario's source and `--expected-scenario-revision` instead of `--scenario`, so that it
can still save it. A run with a reviewed binding, the check's
`commands.run` or a run's `commands.continue`, sends that admission first, as given: it
answers with the run the key already admitted, also after a deploy changed the current
binding, and a key that admitted nothing admits a run only under that same binding and
execution profile, or fails with `scenario_changed`. Only when the server doesn't hold the
scenario yet does it check the source, save it and send the admission again; a file or
session that no longer holds the checked revision then fails with `scenario_changed`. A lost
answer fails with `outcome_unknown` and `commands.continue`. A scenario the server can't run
now fails with `scenario_not_ready` and its diagnostics, and an operation ID that already
admitted another run with `operation_id_conflict`.

`scenario prepare-fixture REQUIREMENT_ID` is **Prepare fixture** for a file requirement that
a check reports as `artifact_binding_required`. It takes the same scenario source and launch
settings as `check`, and the retained file comes from the requirement's own reference or
from `--artifact REQUIREMENT_ID=ARTIFACT_ID`. The server copies that file into a fixture of
the scenario's environment, under an ID derived from its content, and returns the scenario
revision whose requirement points at it; the command saves that revision to the library, as
**Save** does, and returns it with its `preflight`. A ready revision prints `commands.run`,
which names it with `--scenario` and leaves out the spent `--artifact`. Preparing again
changes nothing. A requirement the scenario doesn't have fails with `requirement_not_found`,
and a file the server can't copy, such as one no longer retained, with
`fixture_not_prepared` and the server's reason.

`scenario approve RUN_ID` and `scenario deny RUN_ID` are the run page's **Approve** and
**Deny**: they decide the fresh tool call a trial waits on at an approval checkpoint, with
`--reason TEXT` recorded beside the decision and its actor. The command reads the run and
decides the checkpoint of the only trial awaiting approval, or of `--trial N`; `--event
CHECKPOINT_ID` decides only while the trial still awaits that checkpoint, and
`--trial-session SESSION_ID` only while the trial runs in that session, and otherwise it
fails with `scenario_approval_changed`. The server records a decision only over the run's
current progress revision, so a checkpoint takes one decision: a run that isn't running, or
a trial that awaits no decision now, fails with `scenario_approval_not_pending`, and several
awaiting trials without `--trial` with `trial_required`. When another trial changes the
run's progress before the decision lands, the command sends it again over the new revision,
for the same trial and checkpoint only. A lost answer fails with `outcome_unknown`,
`commands.show` and `commands.continue`, which repeats the decision with `--trial N --event
CHECKPOINT_ID --trial-session SESSION_ID`. Every trial of a run has the same checkpoint IDs,
and a trial that starts over does so in a new session, so the continuation decides only the
checkpoint the lost answer was for, and records nothing new if that decision was recorded.

### Browser acceptance profiles

Browser acceptance is a separate, versioned conformance layer above unit tests and
generic runtime Evals. The deterministic command owns its checked-in
`BrowserAcceptancePlanV1`, starts `BrowserAcceptanceFixtureV1`, and routes virtual
egress through that fixture. The repository command runs the pinned manifest through
the ordinary `CayuApp`, `WebBridge`,
`browser_session`, runner, virtual-egress, artifact, and durable-session surfaces:

```bash
python scripts/run_browser_acceptance.py \
  --mode deterministic --output-directory browser-acceptance-results
```

The command does not build or pull a container image, install Playwright, or download
Chromium. It requires Cayu's already prepared pinned browser workload. Missing
Docker, image, worker, or application prerequisites produce a content-free
`browser acceptance unavailable (...)` diagnostic and exit status 2. A complete
conforming report exits 0; failed or incomplete required evidence exits 1. Set
`CAYU_REQUIRE_STRONG_RUNTIME_BUILD_PROVENANCE=1` when the gate must reject an editable
source tree and require exact built-artifact provenance.

The command owns the deterministic fixture for the complete run and the scorecard
fails any relative-route case unless the fixture actually observed the route. The
deterministic profile is credential-free and uses only the two pinned local fixture
origins and Cayu's checked-in deterministic provider; no live model is called. It
covers navigation, redirect, back, forward, and reload behavior; semantic scroll;
strict reference-bound hover; artifact-backed file-input upload; supported form and
action operations; delayed, replaced, hidden, detached, occluded, duplicate, stale,
frame, popup, truncation, artifact, denial, hostile-content, capacity, cancellation,
crash, acknowledgement-loss, replay, conflict, and cleanup cases. Multiple-page
control and visual-only interaction have executable corpus cases. Trace/video
capture remains explicitly `unsupported`. Absence of a required case, trial, semantic oracle,
diagnostic, or terminal allocation disposition can never be reported as a pass.

The `profile-cookie-restoration` case uses disposable local fixture state. It
navigates to the fixture login, closes and checkpoints the browser, opens a new
browser session, verifies the account cookie at the fixture, and closes again.
Its oracle requires two distinct browser-session identities, two profile generation
advances, restore/checkpoint receipt identities, and an available profile with no
active writer. The authenticated-request count comes from exact fixture cookie
validation, not a page URL or a model's completion text. Profile evidence records
the store kind; the default deterministic builder uses an in-memory encrypted
profile store. The gated SQLite test exercises the same canonical case with a
caller-owned durable profile binding. Neither result alone proves worker-restart
recovery or authenticated access to an external account.

Cases can bind different registered WebBridge instances through
`BrowserAcceptancePlanV1.case_bridges`. These bindings remain subject to the
common browser schema, workload, artifact-store and environment checks; each
case's structural browser configuration is included in the executable suite
identity. This keeps profile-bound capture restrictions separate from the
credential-free visual cases. The artifact ceiling is checked against the sum
of each case's own bounded allowance.

The deterministic `operator-private-handoff` case uses disposable private fixture
input through the protected operator API, not through a model tool. Its evidence
requires acquired and handed-back control epochs, two settled input operations,
the fixture's input effect, a durable protected fresh observation, and closed
control with no pending input or uncertain mutation. The report contains hashed
authority and audit identities, not the input value or operator credential. This
case proves local operator handoff, not authentication to an external account.
Without an application-owned operator fixture binding, the case is reported as
`operator_configuration_unavailable` before provider or environment dispatch.

For the complete deterministic corpus, run the command **inside an existing
application container** configured for Cayu's documented colocated Docker egress
adapter. Supply its exact container ID and private TLS file paths; the certificate
must cover `cayu-control` and `127.0.0.1`, and port 8443 must be available there.

The integrated corpus has a finite 20-minute trial budget, including profile,
operator and fresh-process recovery cases. Fixture-server setup and final fixture
cleanup are additional; successful trial rows alone do not establish successful
cleanup.

```bash
export CAYU_BROWSER_ACCEPTANCE_CONTROL_CONTAINER='<exact 64-character container ID>'
export CAYU_BROWSER_ACCEPTANCE_CONTROL_CERTIFICATE='/private/control.crt'
export CAYU_BROWSER_ACCEPTANCE_CONTROL_PRIVATE_KEY='/private/server.key'
python scripts/run_browser_acceptance.py --mode deterministic \
  --operator-setup cayu.evals.internal.browser_acceptance_operator_server:configured_fixture \
  --output-directory browser-acceptance-results
```

This opt-in fixture uses the existing protected server, verified HTTPS/WSS,
temporary operator credentials and disposable private input. It installs no
dependencies and creates no application container. Only parsed public certificates
are copied into the browser workspace; the server key stays outside it. Environment
cleanup runs before server/client retirement. Failed or uncertain cleanup fails the
command, even if trial report files have already been written; inspect both the
report and command outcome. The setup is not authorization for live-account tests.

An application may instead name a trusted async context factory yielding an
`OperatorFixtureSetup`. Its binding supplies the existing operator client; its
`serve(plan)` context must serve the exact supplied canonical application and own
the selected apps through environment cleanup and store closure. The outer context
owns client and private configuration lifetime. The command still invokes Cayu's
canonical builder and checks the canonical manifest, execution identity and bounds;
the setup does not replace the corpus. `--operator-setup` is deterministic-only.

Deterministic plans may use `case_apps` with matching `case_bridges` to isolate
operator-specific secret and control configuration from visual and restart cases.
Registration checks, dispatch and evidence readback use the selected application;
the runtime identity binds each case's runner and execution profile, and provider
configuration is keyed by case rather than shared provider name. The pinned
browser workload, public schema, artifact-store identity and manifest egress
allowlist remain common. Case-specific applications are not accepted for live
campaigns, where splitting app-wide spend authority would weaken the budget.
The caller owns every selected application's lifetime through cleanup and report
projection. Colocated Docker workers use the explicit container identity for
broker routing; that infrastructure setting does not grant operator authority.

Redirect conformance binds the final browser-observed destination rather than only
the submitted navigation target. Stale-observation coverage retains a pre-action
revision across each admitted state-invalidating operation: back, forward, reload,
scroll, hover, upload, click, fill, select, press, wait, screenshot, and download.
Upload rows seed a bounded session-scoped fixture artifact and submit only its durable
artifact reference to the public `browser_session` tool; the fixture confirms file
selection without treating selection as proof that any remote form accepted the file.
Missing, malformed, or contradictory browser execution evidence is incomplete and
cannot be inferred as a pre-dispatch intent.

Cancellation and process-loss rows are executable scenarios, not labels applied to
ordinary successful runs. Each row binds the injected lifecycle boundary, delivered
control signal, fresh-application recovery where applicable, and the number of browser
dispatches that crossed the boundary. Access observations use the closed
`available`/`blocked`/`unknown` vocabulary and the report aggregates each state; the
challenge-page oracle requires positive `blocked` evidence.
Browser-crash rows terminate the guest browser daemon before dispatch, during
execution, after an effect, and during cleanup while the Cayu owner remains alive;
they are distinct from the fresh-process recovery rows that terminate Cayu itself.

Public-web variability is invoked separately with the same model-facing
`browser_session` surface and strict allowlist, operation, concurrency, token, cost,
artifact, and wall-time ceilings:

```bash
python scripts/run_browser_acceptance.py myapp.browser_acceptance:build_live \
  --mode live_public --output-directory browser-acceptance-live-results
```

It records three immutable trials per case and reports variability instead of folding
an unavailable provider or site into deterministic conformance. Authenticated-site
acceptance is separately opt-in. Without `--authorize-authenticated`, selecting
`live_authenticated` exits unavailable before loading a target or resolving
credentials. An authorized target is an async context factory yielding a
`BrowserAcceptancePlanV1` with an exact `BrowserAcceptanceAuthenticatedConfigV1`
and a bounded, application/site-owned authenticated-request counter. The canonical
manifest binds explicit consent, opaque account/observer revisions, profile and
operator-policy fingerprints, one HTTPS origin, exact GET/POST routes, and a finite
cost ceiling. All live modes share the existing pricing, aggregate-token and
reserving app-budget checks; authenticated mode cannot split its budget across apps.

The authenticated scorecard requires two distinct browser sessions, successful
fresh protected observations after handback and restoration, exact durable
operation identities, settled operator control, and matching profile checkpoint/
restore evidence. Site-owned request counts are sampled around the trial; prior
requests cannot satisfy a later trial. An application-registered
`BrowserAcceptanceAuthenticationCollector` samples the exclusive site counter at
ordinary tool boundaries; its exact instance must also belong to the plan. Durable
readback binds each sample to its invocation, tool call and browser operation.
Both post-handback and restored observations require positive phase-local evidence;
requests from the first browser cannot satisfy restoration. Reports retain these
phase counts and observation/browser digests. Reports contain bounded counts and evidence
digests, not profile plaintext or private operator input. The setup context owns
its protected server and stores through positive environment cleanup. See the
[complete disposable local MFA example](../examples/browser_acceptance/README.md)
for public Cayu/WebBridge setup and the standard JSON/HTML report path. Local
fixture acceptance is not evidence that an external account or site is available.

Every trial is published to the output directory's `.trials` journal before the next
trial starts. Re-running an interrupted command with the same exact runtime and output
directory reconstructs completed trials and executes only rows that have no durable
dispatch intent. If a process disappears after that intent but before the terminal
receipt, recovery records the exact attempt as incomplete instead of dispatching it
again; another attempt requires an explicit retry. An intentional retry names both the
immutable source report and each exact case/trial pair:

```bash
python scripts/run_browser_acceptance.py myapp.browser_acceptance:build_live \
  --mode live_public --output-directory browser-acceptance-live-results \
  --resume-report browser-acceptance-live-results/sha256-REPORT.json \
  --retry live-iana-navigation:2
```

The retry creates another immutable report, retains the superseded attempt in
`prior_rows`, and never rewrites its trial receipt. If the retry receipt commits before
the command exits or loses acknowledgement, the next invocation reconstructs that
exact next attempt from the journal rather than dispatching it again. A journal entry
ahead of the source report's exact next attempt is a conflict. Live plans must supply an
exact `PriceBook` and currency selection. Every executable request must use one exact,
reserving app-wide budget authority whose currency, pricing, and cost ceiling equal the
manifest ceiling, so per-case budgets cannot partition the campaign cap. Journal-lock
waiting consumes the same campaign wall-time ceiling and expires without dispatching
when another owner does not release it. The scorecard binds the pricing fingerprint and
retains input, output, total-token, and estimated-cost evidence when available.

`BrowserAcceptanceReportV1` binds the case/corpus revisions to runtime build,
browser protocol and worker, Playwright/Chromium, runner/environment, workload,
egress, artifact store, the ordered case-to-execution-profile mapping,
provider/model, platform, and execution mode identities. Timestamps are evidence,
not identity. Each immutable trial row
keeps expected versus observed state, separate fixture-semantic and agent-self-report
states, operations, artifacts, usage/cost/time, stable errors, truncation, and the
browser allocation disposition.

Portable JSON and standalone HTML contain bounded structural diagnostics only:
operation identities/states, observation revisions, counts and sizes, artifact
descriptors, and sanitized request summaries. They exclude raw page bodies, stderr,
cookies, browser storage/profile data, credentials, headers, query values, and raw
artifact bytes. Generic Evals remain the application behavior layer, existing
browser unit/process tests remain component evidence, the deterministic profile is
the release conformance gate, and the live-public profile is an opt-in variability
signal rather than a deterministic release gate.

Every later browser-capability slice must update the appropriate versioned manifest,
promote any newly supported expectation, and publish an exact-head acceptance report
before that capability is considered integrated. Component tests alone do not replace
the public application scorecard.

### Release acceptance: dashboard to local CI

The repository's credential-free browser contract proves the complete
promotion, save/download, durable launch/cancellation, result inspection,
comparison, report, local rerun, and CI-exit journey against an installed Cayu
package:

```bash
python examples/dashboard_behavior_live.py
```

Release-artifact CI runs that script with the built wheel's Python executable,
with `PYTHONPATH` and provider credentials removed. Its local rerun deliberately
uses a different application release ID and must still compare cleanly against
the downloaded dashboard result.

The focused real-application check starts from a freshly generated project and
an actual OpenAI or Anthropic model. It adds an explicit project judge
declaration to `pyproject.toml`—but no Evals-specific Python—then runs `cayu
serve --dev`. In the Developer dashboard it creates one source session, promotes and
baselines that retained result, launches one production-first current-app
trial, authors one same-model judged suite and trial, and verifies their
results, reports, comparisons, route labels, and stable CLI exits:

```bash
# Three candidate executions plus one bounded judge execution.
CAYU_PROVIDER=openai OPENAI_API_KEY=... \
  uv run python examples/evals_release_acceptance_live.py

CAYU_PROVIDER=anthropic ANTHROPIC_API_KEY=... \
  uv run python examples/evals_release_acceptance_live.py
```

Model overrides use `CAYU_OPENAI_MODEL` or `CAYU_ANTHROPIC_MODEL`. The check is
credential-gated and never falls back to a scripted provider; a missing or
mismatched selected credential exits before project creation or application
execution. Nightly verification exposes it as
`evals-release-acceptance-live`.

The separate judge-calibration live contract proves the evaluator authority
boundary with a real provider and a candidate sentinel that must receive zero
requests:

```bash
CAYU_PROVIDER=openai OPENAI_API_KEY=... \
  uv run python examples/evals_judge_calibration_live.py

CAYU_PROVIDER=anthropic ANTHROPIC_API_KEY=... \
  uv run python examples/evals_judge_calibration_live.py
```

It registers the selected provider only inside an explicit `ModelJudgeTarget`,
previews the immutable fixed evidence, executes one judge trial through the
protected HTTP contract, and fails if the candidate provider is called.
Nightly verification exposes it as `evals-judge-calibration-live`.

`ToolsCalledInOrder([...])` requires an exact sequence: reordered, missing, or
additional calls fail. It reads model-requested `ToolCallPart` values in durable
transcript order rather than scheduler event timing, so parallel tool execution
does not change the result.

Trajectories may contain prompts, model output, tool arguments/results, and
session metadata. Export and retention policy remains the application's
responsibility; Cayu does not automatically publish or retain promoted data.

## LLM Judges

For *subjective* quality — "is this answer helpful / accurate / on-tone?" — a deterministic
check isn't enough. `LLMJudge` is a graded assertion: a model scores the run's output on a
continuous 0..1 scale against a rubric, and that score flows into the case/run score via the
score-first format (`score >= threshold` decides pass/fail).

```python
from cayu import AgentSpec, CayuApp
from cayu.providers import AnthropicProvider
from cayu.evals import EvalCase, LLMJudge

# A judging runtime — typically a stronger / different model than the agent under test.
judge_app = CayuApp()
judge_app.register_provider(AnthropicProvider(), default=True)
judge_app.register_agent(AgentSpec(name="judge", model="claude-opus-4-8"))

case = EvalCase(
    id="helpfulness",
    request=...,
    assertions=[
        LLMJudge(
            judge_app,
            agent_name="judge",
            rubric="Score how helpful and accurate the answer is.",
            threshold=0.7,
        ),
    ],
)
```

The judge runs **its own** agent (you configure the provider/model on `judge_app`), so judging is
an explicit, separate dependency rather than reaching into the run under test — and it is
deterministically testable by injecting a scripted provider. Every judgment is **auditable**:
`metadata` records the judge's provider/model, the `rubric` (and optional `rubric_version`), the
exact `prompt`, the raw `judge_output`, and the parsed `score`/`rationale`. Pass
`include_transcript=True` to give the judge the full transcript, not just the final output.

Each `LLMJudge` session applies a durable zero-application-tool capability
ceiling. The registered judge agent may therefore have tools for other
workloads, but judge requests contain none of their definitions, and even a
provider-fabricated hidden call is blocked before authorization, approval, or
execution. This controls tool visibility and authority; it does not remove
candidate text from the judge prompt or replace the application's privacy
review for provider-bound evaluation data.

For authority-free corpora, use `ModelJudgeAssertionSpec` plus a trusted
`ModelJudgeTarget` on `CorpusTarget`. SDK `run_corpus_suite(...)`, corpus-mode
`cayu eval run`, and the server-attached durable worker all resolve and execute
that same compiled assertion. Unlike direct `LLMJudge` results, the portable
published result deliberately omits raw audit metadata and retains only its
bounded contract, score/outcome, and safe diagnostic.

Candidate quality and judge health are separate outcomes. Only a successfully parsed,
finite score can produce `passed` or `failed`. Invalid judge configuration, provider or
runtime failure, an attempted tool call, an incomplete judge session, empty output, and an
invalid score produce `error` with no numeric score. Release gates must treat that state as
inconclusive rather than evidence that the candidate failed the rubric.

## Trajectories & Replay

A **`Trajectory`** is the serializable *record* of one run — its session, events,
transcript, usage, a captured probe snapshot (the workspace files and artifacts the
case's assertions need), and any sub-agent runs as nested children. It is also the
assertion substrate: assertions evaluate against a `Trajectory` (via the `EvalContext`
their `evaluate()` receives — `EvalContext` is the assertion's *view* of a trajectory plus
the case identity).

Because it is serializable, a run can be saved and re-checked later **without a live
runtime** — the replay loop:

```python
from cayu.evals import run_eval_case, write_trajectory_json, load_trajectory, evaluate_assertions

# 1. Run, asking the runner to retain the probe-complete trajectory it built.
result = await run_eval_case(app, case, suite_id="suite", retain_trajectory=True)
trial = result.trials[0]
assert trial.trajectory is not None  # populated because retain_trajectory=True

# 2. Persist it (opt-in; a plain JSON file you manage — no automatic retention).
write_trajectory_json(trial.trajectory, "run.json")

# 3. Later / elsewhere: reload and re-run the same assertions offline.
restored = load_trajectory("run.json")
results = await evaluate_assertions(restored, case.assertions)
assert all(r.passed for r in results)
```

`retain_trajectory` defaults to `False`, so a normal run does not retain trajectory
payloads after each trial result is built. When enabled, every trial retains its own
trajectory. Trajectories are **excluded from saved `EvalRun` JSON** and remain separate,
opt-in exports.

Saved `EvalRun` baselines use schema version `11`. Version 11 preserves the complete
ordered trial graph, explicit outcome/null-score contract, conclusive-evidence
state, the exact portable assertion revision behind each result, and the optional
portable execution contract a trusted executor fixes before dispatch. It retains
identity-free aggregate usage for every complete trial, canonical large counters,
durable-JSON validation, and the structural workspace/artifact assertion result
contract, including the exact memory-attribution observation used by a portable
memory assertion. A contracted run must retain exactly the requested number of
trials for every case.
`load_eval_run(...)` rejects missing versions and versions 1–10;
regenerate those baselines with the current Cayu version. No compatibility loader
or migration is used.

Standalone exports use a versioned document envelope. The current trajectory
schema version is `5`; `load_trajectory(...)` rejects files without that version
or with an unsupported version before validating the trajectory payload. This is an
intentional clean break from Cayu's earlier unversioned preview exports: they
are not migrated and must be regenerated. The trajectory schema version is
independent from `EvalRun.schema_version`. Version 5 retains immutable session
invocation provenance, typed memory attribution, and bounded structural workspace
and artifact probes in session-backed trajectories while preserving Cayu's
durable-JSON contract: nonportable text or numbers, duplicate object keys, and
excessive nesting are rejected before an existing export can be overwritten or
an imported trajectory can be replayed. Earlier exports must be regenerated;
Cayu does not invent provenance while loading them.

Replay is faithful for the assertions the run captured: event / transcript / usage / output /
tool assertions always re-check correctly, and a workspace or artifact assertion replays as long
as it was part of the original run (its probe was captured then). Replaying with a *new*
workspace/artifact assertion whose path or scope the original run did **not** probe reports
`unavailable` with no score rather than inventing a negative observation. Probe
capture retains successful and unavailable workspace paths and artifact scopes
separately. A confirmed missing file or an empty successfully listed artifact
scope is negative evidence and can fail; a backend error cannot. Workspace file
content is captured through a byte ceiling. Finding the expected text in that
window passes, while not finding it in a truncated file is `unavailable` because
the unseen suffix could still contain the text. A truncated artifact listing is
also `unavailable`; it is never treated as a complete empty scope.

### Runtime-contract replay

Static assertion replay asks whether retained evidence satisfies assertions. It does not run
the application. **Runtime-contract replay** asks a different, narrower question: if recorded
model completions and tool results are treated as fixtures, does a candidate Cayu application
still construct the same model requests, authorize the same tool path, and reach the same
terminal outcome?

```python
from cayu.evals import RuntimeReplayDisposition, RuntimeReplayRequest, trajectory_from_session

# Capture an exact runtime-attested trajectory from the durable source store.
trajectory = await trajectory_from_session(source_app, session_id)

# The candidate can be the current app or another app with the same public agent name.
report = await candidate_app.replay_session(
    RuntimeReplayRequest(trajectory=trajectory)
)
assert report.disposition is RuntimeReplayDisposition.MATCHED
```

The source run and its store are read-only. Replay creates a private in-memory session, sends
recorded assistant messages through a `ModelProvider` adapter, and substitutes every recorded
`ToolResult`, including artifact-bearing and error results, through the ordinary tool-round
machinery. Sequential and parallel calls in the recorded round are all matched by logical call
identity, tool name, exact model-authored arguments, effect, round linkage, and terminal result.
The candidate's context selection,
request construction, tool exposure, and tool policy still run. Registered provider dispatch,
registered tool implementations, environments, runners, workspaces, vaults, and external
effects do not. This includes tools declared `EXTERNAL`. Replay retains the source session's
resolved provider/model target rather than re-resolving a possibly different application
default.

Keyed request identities must have been enabled when the source ran, and the candidate must use
the same fingerprint key ID and secret. Missing source footprints report `unavailable`; a
different key reports `unavailable` because the HMACs are not comparable. The default report is
safe to serialize: it contains redacted execution-profile identities, keyed request identities,
hashed source/trajectory identities, typed reasons, and source event IDs, but no prompt text,
transcript content, tool arguments/results, metadata, provider error bodies, or credentials.
When contextual pricing participates in candidate budget admission, replay serves the exact
request/completion billing identities retained by source budget reservations. It never invokes
the provider's billing hook. A source without exact request billing evidence reports
`source_billing_evidence_unavailable` instead of guessing from completion-time accounting data.
Date-effective pricing is evaluated at the source session's creation time, keeping replay both
historically faithful and deterministic.

Completed-session evidence retains the resulting execution-profile identities, but it does not
retain every caller-owned invocation setting. If the source and candidate profiles differ in a
component that can be affected by unretained `RunRequest` settings—invocation loop policies,
thinking, request budget limits, run limits, retry policy, or `max_steps`—replay reports
`source_invocation_evidence_unavailable`. It never reconstructs those values from candidate
defaults and mislabels the resulting request/profile difference as candidate drift. Sources using
the candidate's matching defaults remain replayable.

Schema V1 is deliberately fail-closed and bounded. It accepts one completed fresh session with
exact runtime-owned text-only caller input, exactly two model steps, and one bounded tool round.
The default bound is 16 calls and callers may raise it to the hard limit of 256. Normal sequential
and parallel rounds retain exact finalized argument evidence only after every call's secret scope
has sealed. If argument publication is disabled, secret redaction changes an argument, or the
runtime cannot prove the final secret scope complete, replay returns
`source_tool_argument_evidence_unavailable`; it never executes with a redacted or guessed value.
Subagents,
forks, resumes, queued input, approvals, retries, compaction, hooks, custom loop/context/tool
policies, tool discovery, MCP/runtime/hosted tools, result projection, knowledge injection, and
registered environments report a typed `unavailable` result. A trajectory reloaded from a
standalone JSON export has no runtime-owned fresh-input attestation and therefore cannot be used
for runtime-contract replay; use that export for static assertion replay. Capture the replay
source directly from its durable session store instead.

These operations make different claims:

- `evaluate_assertions(...)` re-checks captured facts without running an application.
- `replay_session(...)` re-drives orchestration with recorded provider/tool outcomes and no live
  effects.
- A corpus run or **Run on current app** is a fresh evaluation and can call the configured live
  provider, tools, and environment under its eval limits.
- A session fork is a new live continuation from retained state, not replay.

A `matched` runtime replay is not model-behavior reproducibility. It does not claim that a model
would return the recorded completion today, that an external tool would return the recorded
result, or that two prompts are semantically equivalent beyond the versioned fingerprint
canonicalization contract.

## Interop

The default result format is JSON. It is intentionally simple so downstream
systems can consume it in CI or adapt it to external eval platforms.

Cayu should own the runtime-native view. External tools can own broader
experiment management, hosted dashboards, human review queues, and organization
level workflows.

### Add a session to a suite

Server contract 65 supports adding a finished session to an exact existing
suite revision, or creating a new suite. Both authored and corpus destinations
are supported. These operations require the existing full-access authorization;
the three member-readable suite/run views do not grant write or source-link access.
`evals_readiness.session_additions` reports whether the configured durable store
supports atomic publication. SQLite and PostgreSQL require storage revision 130.

`POST /api/evals/sessions/{session_id}/additions/preview` accepts `mode` (`case`
or `score`), a `destination`, `case_id`, `case_name`, and optional assertions.
An existing destination is `{ "kind": "existing", "selector": "…" }`; use the
opaque suite identifier from the catalog. A new destination is
`{ "kind": "new", "suite_id": "regressions", "name": "Regressions" }`.
The server resolves the session and target, validates the exact destination, and
returns a content-bound plan with the canonical case definition, source revision,
destination case count, and execution coverage. An opaque source commitment also
binds the resolved private source identity, so remapping a public session ID to
identical evidence cannot reuse a reviewed plan. Preview does not publish data or
start another agent execution.

- `case` converts retained source input into one runnable case. Existing members,
  assertions, trial policies, scenarios, judges and other corpus suites remain
  unchanged. Publication creates a new immutable document revision. An identical
  existing case is a no-op; the same case ID with different content is a conflict.
  A new destination uses the current authored V3 format.
- `score` scores retained evidence and records a one-case captured execution.
  For an existing destination, it records an explicit association without changing
  runnable membership. The destination history labels this placement separately
  from the result's actual execution suite. Its baseline and comparison scope
  remain those of that single-case execution. The underlying captured corpus
  remains separately visible in the catalog. A new score-only destination is a
  captured corpus.

To publish, repeat the preview request at
`POST /api/evals/sessions/{session_id}/additions`, add
`expected_plan_revision` and `expected_source_revision`, and supply an
`Idempotency-Key` header. The server revalidates the source and destination before
atomically publishing the document/result, association, private source linkage,
and operation receipt. A stale plan or changed request under the same key returns
409. Repeating the exact committed request returns its original receipt, including
after source deletion or a lost response. `GET /api/evals/additions/{operation_id}`
recovers a receipt for its authenticated owner. Authentication and current role
policy run before replay; tenant identity is operator provenance, not a new tenant
isolation mechanism.

From a terminal, `cayu eval add-session SESSION_ID --suite SUITE --mode case|score`, or
`--new-suite ID [--suite-name NAME]` for a new suite, sends these requests (see
[Curating evals from the CLI](#curating-evals-from-the-cli)). `--case-id`, `--case-name` and
the new suite's name default to what the session's capture proposes
(`POST /api/evals/sessions/{session_id}/evaluation/preview`), as in the dashboard. Each
`--assertion JSON` is one corpus assertion; without one, the server uses the checks the
capture proposes. The command previews the addition and publishes that plan under an
`Idempotency-Key`: `--operation-id ID`, or a fresh one. `--preview` stops after the preview
and prints `commands.publish`, the command that publishes exactly the reviewed plan: it
spells out every default and adds `--operation-id`, `--expected-plan-revision` and
`--expected-source-revision`. Running it again, for example after a lost answer
(`outcome_unknown`, whose error carries the same command), returns the original receipt. A
plan the session or suite no longer matches fails with `eval_addition_changed` and publishes
nothing; a key that already published another request fails with `operation_id_conflict`.
The result carries the `request`, the `plan`, the server's `receipt` (null for a preview) and
the destination suite's `id` as `destination`.

Two different additions to the same immutable parent create two independently
addressable child revisions. There is no mutable suite head or implicit merge.
Scored history deduplicates repeated associations to the same immutable result.
A run view can take `placement=<destination-selector>` to validate that association
and return its destination breadcrumb while retaining the actual execution identity.

Operational session links are separate from portable case provenance.
`GET /api/evals/suite-views/{suite_key}/cases/{case_id}/source` resolves a case
addition; supply `result_revision` for a scored attachment. It returns an available
public session link only from a recorded server-owned association whose source
still resolves to the same existing private session. Otherwise it returns an
unavailable state. A server-published child revision preserves existing private
associations for unchanged case IDs and revisions, including other suites in the
same corpus, while each original operation receipt keeps its original destination.
The child associations commit atomically with the child document and receipt.
Copying or importing identical diagnostic source fields does not recreate an
operational link. The existing capture preview, save, export,
launch, reporting and authoring endpoints remain available.

The suite editor retains the exact reviewed launch request in this browser tab before
starting work. If the response is lost, reopen the saved suite and choose **Retry exact
launch** to recover the original run, including its case selection, cost ceiling and
reviewed profiles. **Abandon launch recovery** deliberately permits a separate new
launch; it does not cancel an earlier run. Private calibration evidence remains only
in the open editor. Finish or explicitly discard calibration edits before changing
cases or suite fields. For an unconfirmed paid calibration, retry the retained
request or explicitly **Abandon calibration recovery** before leaving. Abandonment
keeps the draft, releases only local recovery and does not cancel server work.
A fresh check is required before a deliberate new run. Exact retry does not
prevent repeated paid calls when the previous report was never stored; see
[calibration recovery](#developer-dashboard-calibrate-an-ai-judge).
