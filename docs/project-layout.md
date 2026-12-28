# Project Layout

This design/maintainer document covers the Cayu Python framework's repository and generated-project structure; it is not a complete end-user guide. The runtime is one execution subsystem within the framework.

The Cayu repository and user-created agent projects should use different structures.

## Cayu Repository

The Cayu repository is horizontal by subsystem:

```text
src/cayu/
  core/
  workflows/
  environments/
  runtime/
  providers/
  runners/
  workspaces/
  storage/
  mcp/
  vaults/
  proxies/
  cli/
  dashboard/
```

This keeps runtime package dependency direction clear and avoids circular imports.

## Example and Verification Surfaces

Runnable product examples and deterministic measurement fixtures are maintained
contributor surfaces, not miscellaneous snippets:

```text
examples/
  ADVANCED_RUNTIME_EXAMPLES.md
  _advanced_support/
  asynchronous_session_forks/
  cache_aware_research_council/
  counterfactual_approval/
  late_system_message_caching/
  prompt_cache_compaction/
  repo_maintainer_tournament/
  tainted_incident_response/
  tool_discovery_validation/
  tool_exposure_economics/
tests/advanced_examples/
scripts/nightly_verification.py
```

Agents and developers changing advanced runtime behavior should start with
[`examples/ADVANCED_RUNTIME_EXAMPLES.md`](../examples/ADVANCED_RUNTIME_EXAMPLES.md).
It routes to each scenario, the shared evidence envelope, deterministic
specifications, live-provider registrations, and the relevant runtime contracts.
The product narrative and measured proof boundaries live in
[`docs/advanced-runtime-examples.md`](advanced-runtime-examples.md).

Keep one provider-neutral `scenario.py` per advanced example. Deterministic and,
when supported, live modules construct backends around that scenario rather
than implementing separate behavior. Shared runtime-facing helpers belong under
`examples/_advanced_support/`; domain-specific code remains inside its example.

## Generated User Project

Default user projects should be Rails-like and easy to understand:

The package-shipped [application-anatomy guide](../src/cayu/guides/application-anatomy.md)
is the canonical contract for the generated factory, process-scoped app, shared
durable state, and explicit service ownership described by this layout.

```text
invoice-agent/
  pyproject.toml
  README.md
  AGENTS.md
  CLAUDE.md
  app.py
  run.py
  configuration/       # settings, providers, storage, runtime options
  agents/               # narrow AgentSpec declarations + explicit registration
  prompts/
  tools/                # native capabilities + ToolEffect declarations
  policies/             # exposure, authorization, execution, egress, budgets, retries
  environments/         # workspaces, runners, resources, lifecycle
  workflows/
  operations/           # tasks, workers, approvals, completion, recovery
  knowledge/
  memory/
  domain/
  integrations/
  evals/
  observability/
  tests/
  data/                 # ignored mutable local state
```

`app.py` is only the public composition root. Implement each concern in its
owning package and wire it through `agents/registration.py` and explicit imports.
Every optional concern has a tracked ownership docstring or insertion seam, but
the default activates only the model agent, selected provider, and durable
stores. `[tool.cayu.scaffold]` records the normalized preset, adapters,
capabilities, and convention version for compatible generators and read-only
drift checks; it is never runtime authority. Projects without that declaration
remain freeform. `AGENTS.md` is the compact authoring and proof contract, while
`CLAUDE.md` imports that same contract without duplicating it.

`policies/context.py` is the seam for what the model sees of a session. With the
artifacts capability, its `build_tool_result_projection_policy()` returns an
`ArtifactExternalizingToolResultPolicy`, so an oversized tool result is stored as a
session artifact and the model sees a preview it can page through with
`read_file(artifact_id=...)`. For an agent with no artifact store, such as a slice
registered without an environment, the policy declines, and results are published
as if no policy were configured. Return `None` to keep every result inline.
The coding preset builds its app in `operations/coding.py` and doesn't use this
projection.

Its `build_compaction_policy(app, agent)` gives every preset's primary agent
`AdaptiveCompactionContextPolicy` with a `ModelCompactor` on the agent's own model
and its default prompt (a custom prompt would keep a paused session from resuming
after a restart). It compacts when the next request would leave too little of the
model's context window, read from the model catalog, for the reply and the summary.
With the memory capability, `memory/context.py` wraps it in automatic recall. A model
the policy can't budget (one the catalog doesn't list, or one whose window can't hold
its output limit twice, for the reply and the summary, plus recent context) gets no
compaction: `build_compaction_policy` checks with `resolve_agent_budget` and returns
`None`, with a warning unless the provider is a `ScriptedModelProvider` (tests, or no
provider set up yet), and the agent sends its whole history. Pass `model_catalog=` with a
`ModelInfo` for an unlisted model, or cap the reply in the agent's provider options. The
configured model is checked when the app is built; a session that runs on another model
(one a model slot binds) is budgeted for and summarized by that model, and one the policy can't budget
fails before its first request.

With the tasks capability (every preset but coding), `operations/completion.py`
and `operations/tasks.py` start with one verified task. `cited_reply_contract()` is a
work contract whose deterministic verifier accepts the agent's reply only when it
quotes the reference in the task's input, read from the task record.
`register_verified_work(app)` in `app.py` registers that verifier, its result
resolver and the handler that runs the task, and `create_cited_reply_task` queues a
bound task. Any task worker (`run_task_worker`, such as one a `cayu worker` entry
starts) runs it with those parts. A rejected reply goes back to the agent with the
verifier's gaps, within the contract's default attempt and repeated-gap ceilings;
`tests/test_verified_task.py` walks through one rejection and the accepted retry.
The agent preset's `--without tasks` leaves all of it out. See
`cayu guide verified-work`.

Within a generated project, `configuration/settings.py` is the sole ambient
environment-variable reader. It validates deployment inputs such as provider,
model and storage; the other
configuration modules consume those typed or validated results.
`configuration/runtime.py` owns construction of the application's immutable
`CayuConfig` directly, and `app.py` passes that object to `CayuApp`. Per-run and
workflow-role overrides remain at the invocation boundary rather than becoming
more process-wide environment switches. Effective non-secret values and their
owners and sources are visible through `cayu inspect --json`.

`cayu new NAME --preset coding` is the maintained opt-in starter for a
repository-coding application. It populates `tools/coding.py`,
`policies/coding.py`, `environments/coding.py`, `operations/coding.py`,
`knowledge/coding.py`, `prompts/coding.py`, `agents/registration.py`, and
`configuration/application.py`, where the application declares its own settings; the
Docker product variant also populates `domain/coding_product.py` and
`workflows/coding_product.py`. Those modules register existing
public APIs for bounded file inspection and mutation, `rg` search, Git change
review, local artifacts, selected SQLite or Postgres knowledge with pending
writes, a bounded background reviewer plus result recovery, and human-input
pauses. The generator preflights
`git`, `rg`, and the POSIX descriptor-relative primitives required by secure
`LocalWorkspace` path operations, then creates a clean initial Git commit so
change review has a deterministic baseline. Unsupported hosts fail during
generation or application construction instead of a later tool call.

The Docker variant exposes `app.build_coding_product_application()` as the
maintained path to a durable `patch_ready_for_delivery` result. That state means
required checks, source publication, complete Git evidence, and configured
review gates settled under exact admitted authority. It does not mean Cayu
committed, pushed, opened a pull request, waited for CI, or merged. See
[Maintained coding product](coding-product.md).

Selecting `--with remote-git-delivery` additionally activates
`integrations/remote_git.py`. This is a separate application-host broker that
consumes only an immutable patch-ready publication, prepares an exact tree for
durable approval, and can push one exact commit to a new configured branch. It
does not expose Git remotes, credentials, or network authority to the coding
agent. See [Approved remote Git delivery](remote-git-delivery.md).

Selecting `--with github-delivery` implies remote Git delivery and activates
`integrations/github.py`. That separate host-only connector owns GitHub
repository/installation mapping, the connection slot, fixed PR metadata effects,
bounded exact-head checks and review observations, and follow-up evidence. It
never edits code, pushes Git, or merges. See [GitHub delivery](github-delivery.md).

The composition selects concrete implementations; selection is not authority.
The registered exposure policy separately decides which tools are model-visible,
and ordinary tool policy, approval policy, and runtime gates independently
authorize calls.

The coding workspace defaults to the generated project root. An explicit
`CAYU_WORKSPACE_ROOT` may be relative to that project or absolute, but it must
resolve to an existing Git repository root and never a filesystem root. The
generated `LocalWorkspace` and minimal-environment `LocalRunner` are trusted-host
development adapters, not a sandbox. With `inherit_env=False`, the runner still
forwards Cayu's operational allow-list for command resolution, home, locale, and
temporary-directory behavior; it does not inherit arbitrary host variables. The
composition is ordinary editable Python; do not collapse it into `app.py`
or replace it with an implicit agent kind, registry,
permission grant, or post-start mutation.

## Large User Project

Large projects should support vertical domain modules:

```text
support-agent/
  app.py
  domains/
    billing/
      agents.py
      tools.py
      workflows.py
      prompts/
      evals/
    onboarding/
      agents.py
      tools.py
      workflows.py
      prompts/
      evals/
  shared/
    tools/
    memory/
```

Cayu should care about explicit registration, not hardcoded folder names.

```python
from cayu import CayuApp
from domains.billing.agents import billing_agent, billing_tools
from domains.onboarding.agents import onboarding_agent, onboarding_tools

app = CayuApp()
app.register_agent(billing_agent, tools=billing_tools)
app.register_agent(onboarding_agent, tools=onboarding_tools)
```
