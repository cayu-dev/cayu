# Structured output without credentials

Use `StructuredOutputSpec` on `RunRequest` when the runtime must validate a JSON
value and repair invalid model output. The provider-neutral tool strategy is the
default. A successful tool-strategy run normally has an empty `final_text`; read
`outcome.structured_output.output` instead.

This complete example uses public imports only and exercises an invalid first
attempt followed by a valid repair:

```python
import asyncio

from cayu import AgentSpec, CayuApp, Message, RunRequest, run_to_completion
from cayu.evals import ScriptedModelProvider, scripted_structured_output
from cayu.context import StructuredOutputSpec

provider = ScriptedModelProvider(
    [
        scripted_structured_output({"wrong": "shape"}),
        scripted_structured_output({"invoice_total": 42.5}),
    ]
)
app = CayuApp(enable_logging=False)
app.register_provider(provider, default=True)
app.register_agent(AgentSpec(name="invoice_analyst", model="scripted-model"))

request = RunRequest(
    agent_name="invoice_analyst",
    messages=[Message.text("user", "Extract the invoice total")],
    max_steps=2,
    structured_output=StructuredOutputSpec(
        name="invoice",
        max_retries=1,
        json_schema={
            "type": "object",
            "properties": {"invoice_total": {"type": "number"}},
            "required": ["invoice_total"],
            "additionalProperties": False,
        },
    ),
)
outcome = asyncio.run(run_to_completion(app, request))

assert outcome.ok
assert outcome.final_text == ""
assert outcome.structured_output is not None
assert outcome.structured_output.output == {"invoice_total": 42.5}
assert outcome.structured_output.attempt == 2
```

`scripted_structured_output` owns Cayu's reserved submission-tool name, argument
envelope, and model finish reason. Tests and evals should not reproduce that
wire protocol.

The full event stream remains available on `outcome.events`. A successful
validation emits `structured_output.validated` with `name`, `step`, `attempt`,
`max_retries`, `valid`, `errors`, and the redacted validated `output`. The typed
`StructuredOutputResult` wrapper distinguishes valid JSON `null` from a run
that produced no validated structured output.

## Add a check a schema can't express

Some rules don't fit a JSON Schema: every number in the summary must appear in the
cited table, or a public answer must not contain private text. Register a check under a
name and name it in the spec:

```python
def cited_numbers(output):
    missing = [n for n in output["summary_numbers"] if n not in output["cited_numbers"]]
    return f"These numbers aren't in the cited table: {missing}" if missing else None


app.register_structured_output_check("cited_numbers", cited_numbers)
spec = StructuredOutputSpec(json_schema=schema, check="cited_numbers", max_retries=2)
```

The check gets an output the schema accepts and returns why it refuses it, or `None`.
It may be `async`; do network or other slow work there, because a synchronous check
holds the event loop. A refusal is a failed validation like any other: the model gets the
text in a repair turn, the turn counts toward `max_retries`, and
`structured_output.failed` and `structured_output.retry` record it.

A check often needs to know what was asked. Put that in the spec as `check_argument`, any
JSON value, and register the check with `with_context=True`:

```python
def matches_figures(output, context):
    expected = context.argument["figures"]
    wrong = [n for n in output["summary_numbers"] if n not in expected]
    return f"These numbers aren't among the figures: {wrong}" if wrong else None


app.register_structured_output_check("matches_figures", matches_figures, with_context=True)
spec = StructuredOutputSpec(
    json_schema=schema, check="matches_figures", check_argument={"figures": [42.5, 7]}
)
```

The second argument is a `StructuredOutputCheckContext` with `session_id`, `labels` and
`argument`, all copies. The model never sees the argument: put what it needs in the
messages too. Without `with_context=True` a check gets the output alone, and a spec that
gives it an argument is refused before the run starts.

- **The stored argument.** It is stored with the session, so a repair turn, a resume, a
  recovery after a crash and a fork all check against the same one; a fork's context has
  the fork's own session id. It is part of the run's structured output like the schema is:
  a resume with a different argument is refused unless the application adopts the changed
  profile, and `run_once` refuses the same session id with a different one. It must be free
  of workload secrets and fit the size limits of the records that hold the run. The records
  of each model step repeat it, so for something large store an id and let the check load it.
- **Where it can be read.** Whoever can read the session's stored state can read it: its
  checkpoint, a session export (which contains the checkpoint) and the input of the task
  that holds a queued dispatch. Events, and so traces, logs, approvals and the inbox, leave
  it out, also while a run waits for an approval, an answer or a wake. A decision on such a
  run inherits the stored spec: leave `structured_output` out of the request instead of
  copying it from an event.
- **Who sets it.** Whoever starts the run. Over the HTTP API that is any caller the
  application lets start or resume a run, because `structured_output` is part of the
  request body. Such a caller can also send labels, or name another check or none. Treat
  the argument as the caller's input: check its shape, and don't take a permission from it.
- **Resume.** The spec is stored with the session, so it holds the check's name. Register
  the check in every process that runs, resumes or recovers the session. One that names an
  unregistered check is refused before it starts, and a background model call waiting to
  be recovered stays recoverable for a process that has the check. Interrupting a session
  doesn't need the check.
- **A crash after a refusal.** The verdict is stored with the model's answer. The session
  resumes with the recorded refusal and doesn't run the check again.
- **A crash while the check runs.** The answer isn't stored yet, so this is the same as a
  crash during the model call: a background call is fetched and checked again, and any
  other call needs `CayuApp.recover_model_completion_stage(...)`. Keep checks short, safe
  to run again and without effects of their own.
- **A broken check.** A check that raises, or returns something other than text or `None`,
  is recorded as a failed validation that names the check and the error's type, with no
  repair turn: the model can't fix it. The run fails, and the model call and its usage
  stay on record. The redacted traceback goes to the `cayu.context.structured_output_checks`
  logger. Recovery settles it as it settles any failed validation.
- **Strategy.** A check needs the default `tool` strategy. A `native` answer is recorded
  as plain text, with no place for a refusal a resumed session could read back.

`cayu session output SESSION_ID` prints a finished session's structured output
from its store, or from a Cayu Cloud Agent with `--application NAME`. It exits
`3` when the latest interaction validated none and `4` while the session hasn't
finished.

To read a finished session's validated output from Python without calling a
model or starting a session, load its events from `app.session_store`:

```python
from cayu.sessions import RunOutcome


async def stored_verdict(app, session_id):
    outcome = RunOutcome.from_events(await app.session_store.load_events(session_id))
    if not outcome.ok or outcome.structured_output is None:
        return None  # Not completed, or its latest turn gave no validated output.
    # If the schema accepts JSON null, return outcome.structured_output
    # instead to distinguish a validated null from missing output.
    return outcome.structured_output.output
```

This calls no model and starts nothing. A session that is running, paused,
failed or stopped gives `None` through `outcome.ok`. A session that was resumed
gives the output of its latest turn, or `None` when that turn validated none.
`load_events` raises `KeyError` for a deleted session, and one whose events were
pruned gives `None`, so the answer lasts as long as the session and its events.
See `cayu guide lost-worker#read-the-answer-again-later` for counting verdicts
over finished sessions by id.
