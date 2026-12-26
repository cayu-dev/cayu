# Make an Agent improvable

An improvement mission on Cayu Cloud proposes a change to an Agent, scores it on
the Agent's own eval and accepts it only if the Agent's objectives still hold.
This page is the checklist a coding agent follows to make a Cayu project ready
for one, and how to check it. Compass needs only the objectives to watch an
Agent; missions need all four items.

## Checklist

1. **Objectives**: `cayu-objectives.toml`, named by `objectives` in
   `[tool.cayu.improvement]` (`cayu guide evals-production#objectives-for-compass`).
2. **An eval target**: `eval_targets` names the eval a change is scored on, in
   the `module:attribute` form of `[tool.cayu].eval_target`. Its plan must run a
   workflow (see "Run the agent in a workflow" below).
3. **A host scorer** for each eval target: a `[tool.cayu.improvement.host_scorers]`
   entry whose checks decide every case outside the agent's process.
4. **A held-out split** for each eval target: a `[tool.cayu.improvement.held_out]`
   entry naming a split file that seals some cases.

`cayu new` writes all four for presets whose eval checks its cases from the
output alone. Add what a project lacks by hand.

## Check

```console
uv run --no-sync cayu objectives validate
uv run --no-sync cayu objectives validate --json
```

Besides validating the declaration, the command reports whether the project is
ready for improvement missions, and for each missing item a stable `code`
(`no_improvement_declaration`, `invalid_improvement_declaration`,
`no_eval_target`, `no_host_scorer`, `no_held_out_split`,
`held_out_split_missing`, `host_verification_required`), what is missing and the fix. A missing item never
changes the exit status: a project that wants no missions is still valid. After
deploying, Cayu Cloud checks the rest:

```console
cayu cloud compound readiness --application my-agent
```

## Who decides the objectives

The Agent's owner does. Before writing `cayu-objectives.toml`, a coding agent
asks the owner four questions and writes down the answers:

- What must not get worse? Each answer is a suite in `correctness_floor`.
- What may a change edit? New projects request `scope = "whole_agent"`
  under `[mutable_surfaces]`. To limit edits to selected files or directories,
  use `scope = "restricted"` with `body_paths`. Either scope accepts additional
  `protected_paths`. State `scope` in existing projects too. Without it, listed
  `body_paths` mean restricted editing, and no paths or an empty list request
  the whole Agent.
- What always needs a person's approval? List each such tool or approval gate
  under `[[mandatory_controls]]`. You can keep `scope = "whole_agent"`. A change
  to a control needs a separate decision from a person.
- What are the targets, if any (cost, time or attention per verified
  completion)? Those go in `targets`.

Never invent objectives to get past a check: leave the file out and say what
the owner has to decide. Improvement loops only read the file and never edit it.

## Run the agent in a workflow

The evaluator decides a case in its own process only when the eval's plan has a
`workflow_target`: the workflow's record says whether the agent finished, apart from
how the case's checks went. A mission refuses a plan made with `EvalPlan(app=...)`
when it starts. `cayu objectives validate` runs none of the project's code, so it can
only remind you of this. When each case is one request to one agent,
`agent_run_eval_target` makes the target:

```python
# evals/agent.py
from cayu.evals import EvalPlan, agent_run_eval_target


def build_eval():
    target = agent_run_eval_target(build_trial_app, key="agent-output", agent_name="my-agent")
    return EvalPlan(workflow_target=target, suite=suite)
```

`build_trial_app` returns a new application for each trial, with stores of its own.
The parts it builds each time need stable identities (`execution_profile_identity`), or
the trial is refused because its application doesn't match the target's. An agent whose
answer waits for a person's approval needs a workflow of its own that settles it: see
`WorkflowEvalTarget` in the evals documentation.

For an agent that answers with structured output, pass its `structured_output` spec: the
checks then read the answer's fields. To prepare each trial's request, with other
messages, limits or labels than the case's, pass `build_request` and an
`implementation_revision`.

## Write a host scorer

Cayu Cloud's evaluator imports the scorer's `entry_point` in a process of its
own and calls it with no arguments. It returns, per case id, the list of
`cayu.evals` assertions for that case. The evaluator gives those checks only the
run's recorded final output (and a workflow's structured output), so each must
declare `reads_final_output_only`. A custom check also needs an
`assertion_revision` for `cayu eval run --processes`. Run the same checks in the
eval itself, so they are defined once:

```python
# evals/agent_scorer.py
import hashlib
import json
import re
from pathlib import Path

from cayu.evals import EvalAssertion, FinalOutputMatches

EXPECTED = Path(__file__).resolve().parent / "private" / "expected-output.json"


class ExpectedOutput(EvalAssertion):
    def __init__(self, case_id):
        self.case_id = case_id

    @property
    def reads_final_output_only(self):
        return True

    @property
    def assertion_revision(self):
        reference = EXPECTED.read_bytes() if EXPECTED.is_file() else b"withheld"
        return "sha256:" + hashlib.sha256(self.case_id.encode() + reference).hexdigest()

    async def evaluate(self, context):
        if not EXPECTED.is_file():
            return self.unavailable("Withheld here; the host scorer decides this case.")
        expected = json.loads(EXPECTED.read_text(encoding="utf-8"))[self.case_id]
        return await FinalOutputMatches(re.escape(expected)).evaluate(context)


def build_scorer():
    cases = json.loads(EXPECTED.read_text(encoding="utf-8"))
    return {case_id: [ExpectedOutput(case_id)] for case_id in cases}
```

Reference material the scorer reads goes under an `evaluator_only_paths`
directory and is listed in `withheld`, so the agent being evaluated never sees
it. The eval's cases use `ExpectedOutput(case_id)`; where the file is withheld
the check reports itself unavailable and the host scorer decides the case.

## Write a held-out split

The split file is TOML under an `evaluator_only_paths` directory. `sealed` lists
the case ids a change is accepted on; every other case of the target is a
development case that a mission searches on. `submission_limit` is how many
times missions may score on the sealed cases, counted across every mission on
that eval; one mission needs two, one for the Agent as it is and one for a
change. A split needs at least one sealed and one development case.

```toml
# evals/private/held-out.toml
sealed = ["returns-output-reworded"]
submission_limit = 2
```

Declare both next to the eval target:

```toml
[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.agent:build_eval"]
evaluator_only_paths = ["evals/private"]

[tool.cayu.improvement.host_scorers."evals.agent:build_eval"]
entry_point = "evals.agent_scorer:build_scorer"
withheld = ["evals/private/expected-output.json"]

[tool.cayu.improvement.held_out."evals.agent:build_eval"]
split = "evals/private/held-out.toml"
```
