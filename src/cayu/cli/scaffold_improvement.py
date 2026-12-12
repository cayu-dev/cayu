"""What `cayu new` adds so a project's eval can be improved on Cayu Cloud.

A project whose `evals/agent.py` checks its cases with `evals.agent_scorer` also gets that
host scorer, the reference material it reads and a held-out split, all declared under
`[tool.cayu.improvement]`. Every project with evals gets the `AGENTS.md` pointer to the
`improvable-agents` guide, which says how to add what a project lacks.
"""

from __future__ import annotations

SCORER_IMPORT = "from evals.agent_scorer import ExpectedOutput"

_AGENT_SCORER_PY = '''"""The host scorer of evals.agent:build_eval, and the check its cases run.

`build_scorer` is named by [tool.cayu.improvement.host_scorers] in pyproject.toml.
Cayu Cloud's evaluator calls it in a process of its own and decides each case
from the output the agent's run recorded, so a change to the agent never grades
itself. evals/agent.py runs the same `ExpectedOutput` check, so it is defined once.

The text each case's output must contain is in evals/private/expected-output.json,
which the evaluator withholds from the tree the agent runs in. Where it is
withheld, `ExpectedOutput` reports itself unavailable and the host scorer decides
the case. Each check reads only the final output: that is all the host scorer
gets of a run.
"""

import hashlib
import json
import re
from pathlib import Path

from cayu.evals import (
    EvalAssertion,
    EvalAssertionResult,
    EvalContext,
    FinalOutputMatches,
)

EXPECTED_OUTPUT = Path(__file__).resolve().parent / "private" / "expected-output.json"


def expected_outputs() -> dict[str, str] | None:
    """Each case's expected text by case id, or None where the file is withheld."""

    try:
        return json.loads(EXPECTED_OUTPUT.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


class ExpectedOutput(EvalAssertion):
    """The run's final output contains the text expected for `case_id`."""

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id

    @property
    def reads_final_output_only(self) -> bool:
        return True

    @property
    def assertion_revision(self) -> str:
        # What the check compares with, so a changed reference changes the revision.
        expected = (expected_outputs() or {}).get(self.case_id)
        held = json.dumps([self.name, self.case_id, expected])
        return "sha256:" + hashlib.sha256(held.encode("utf-8")).hexdigest()

    async def evaluate(self, context: EvalContext) -> EvalAssertionResult:
        expected = expected_outputs()
        if expected is None:
            return self.unavailable(
                "The expected output is withheld from this process; the host scorer "
                "decides this case."
            )
        if self.case_id not in expected:
            return self.error(f"expected-output.json has no {self.case_id!r}.")
        check = FinalOutputMatches(re.escape(expected[self.case_id]))
        result = await check.evaluate(context)
        # Reported as this check, with its revision, though FinalOutputMatches decides.
        return result.model_copy(
            update={"name": self.name, "assertion_revision": self.assertion_revision}
        )


def build_scorer() -> dict[str, list[EvalAssertion]]:
    """Each case's checks by case id, for the evaluator's host scorer."""

    return {case_id: [ExpectedOutput(case_id)] for case_id in expected_outputs() or {}}
'''

_EXPECTED_OUTPUT_JSON = """{
  "returns-output": "Agent result",
  "returns-output-reworded": "Agent result"
}
"""

_HELD_OUT_TOML = """# The held-out split of evals.agent:build_eval, named by
# [tool.cayu.improvement.held_out] in pyproject.toml. An improvement mission
# searches on the development cases and accepts a change only on the sealed ones.
# Every case of the eval that is not sealed here is a development case.
sealed = ["returns-output-reworded"]

# How many times missions may score a change on the sealed cases, counted across
# every mission on this eval. One mission needs 2: one for the Agent as it is and
# one for a change, so 2 allows a single mission. Raise it to allow more.
submission_limit = 2
"""

_HOST_SCORED_TOML = """evaluator_only_paths = ["evals/private"]

# Cayu Cloud's evaluator decides each case of the eval with this scorer, in a
# process of its own, and keeps evals/private out of the tree the agent runs in.
[tool.cayu.improvement.host_scorers."evals.agent:build_eval"]
entry_point = "evals.agent_scorer:build_scorer"
withheld = ["evals/private/expected-output.json"]

# The eval's sealed cases; every other case is a development case.
[tool.cayu.improvement.held_out."evals.agent:build_eval"]
split = "evals/private/held-out.toml"
"""

_AGENTS_GUIDANCE = """
## Improvement on Cayu Cloud

`cayu-objectives.toml` and `[tool.cayu.improvement]` in `pyproject.toml` say what
Compass and improvement missions on Cayu Cloud judge a change by. The objectives
are the Agent owner's decisions: ask them, never invent objectives to pass a check.
Run `uv run --no-sync cayu objectives validate` to see what a mission still needs,
and `uv run --no-sync cayu guide improvable-agents` for how to add it.
"""


def improvement_files(files: dict[str, str], improvement_table: str) -> dict[str, str]:
    """The files to add or replace in a generated project with evals.

    ``improvement_table`` is the `[tool.cayu.improvement]` text already in
    ``files["pyproject.toml"]``; the evaluator-only path and both per-target tables
    follow it when the eval checks its cases with the host scorer's check.
    """

    updated = {"AGENTS.md": files["AGENTS.md"] + _AGENTS_GUIDANCE}
    if SCORER_IMPORT not in files["evals/agent.py"]:
        return updated
    pyproject = files["pyproject.toml"]
    if pyproject.count(improvement_table) != 1:
        raise ValueError("pyproject.toml must hold the [tool.cayu.improvement] table once.")
    updated.update(
        {
            "pyproject.toml": pyproject.replace(
                improvement_table, improvement_table + _HOST_SCORED_TOML
            ),
            "evals/agent_scorer.py": _AGENT_SCORER_PY,
            "evals/private/expected-output.json": _EXPECTED_OUTPUT_JSON,
            "evals/private/held-out.toml": _HELD_OUT_TOML,
        }
    )
    return updated
