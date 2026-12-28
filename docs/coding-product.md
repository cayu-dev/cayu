# Maintained coding product

The maintained coding product is Cayu's GitHub-independent path from an
application-owned coding request to a durable `patch_ready_for_delivery` result.
Generate the complete editable application with:

```bash
cayu new mycoder --preset coding --execution docker \
  --coding-toolchain python --coding-command-authority structured
```

Docker execution is for repositories the application has already classified as
trusted. It is not hostile-code isolation. The runtime has no network (or, on
[a clone of any repository](#a-clone-of-any-repository), the package registries
only) and no workload credentials, and the core product never commits, pushes, opens a pull
request, waits for CI, or merges.

The same generated application runs the product in a Cayu Cloud brokered
sandbox when it is deployed there: `select_coding_backend` picks the backend
(Docker locally, the broker when the `CAYU_CLOUD_*` sandbox variables are set),
and the product admits one execution kind for each. See
[What each backend proves](#what-each-backend-proves).

## Generated ownership

The scaffold deliberately gives coding agents an architecture before they edit:

- `domain/coding_product.py` owns caller input, stable recovery IDs, required
  checks, and explicit review or human gates.
- `workflows/coding_product.py` owns product admission, execution, evidence
  compilation, verification, publication, and recovery.
- `operations/coding.py` owns the concrete Cayu app, source workspace, Docker
  environment factory, toolchain, stores, tools, policies, and agents.
- `agents/`, `prompts/`, `tools/`, `policies/`, `environments/`, and `knowledge/`
  own their named concerns. Root `app.py` only exposes construction functions.
- `tests/test_coding_composition.py` is the credential-free structural and
  deterministic execution seam. Application-specific tests belong beside it.

The generated required `test` check executes the complete `tests/` tree, so the
maintained composition proof and application-owned regressions participate in
the same patch-ready gate.

`build_app()` remains available for ordinary Cayu sessions.
`build_coding_product_application()` returns the maintained high-level front
door. Its async `run(CodingProductTask(...))` method returns a
`CodingProductPublication` whose candidate contains the terminal product state
and bounded evidence references.

When `CodingProductTask.settlement` is omitted, the generated workflow requires
the `format`, `lint` and `test` checks, with no reviewer and no human approval.
This differs from `CodingSettlementPolicy()`, whose `reviewer_required` defaults to
`True`: reviewer delegation is optional in a generated project, and a required
review passes only with explicit `review_settlement` evidence. Without that
evidence, a run whose checks pass ends as `review_required`. To require a reviewer
or human approval, pass a `CodingSettlementPolicy` as the task's `settlement`; it
replaces the fallback as a whole. To change the fallback for every task, edit
`workflows/coding_product.py`. The policy is part of the admitted request, so use
new IDs for a run whose policy changes.

The generated `build_app()` and `build_coding_product_application()` accept
`budget_policy` and `budget_ledger` and pass them to `CayuApp`. The ledger remains
caller-owned. For shared reservation enforcement, supply the same durable ledger,
session history and pinned app-level policy to every participating worker; the
default ledger is in-memory. Supplying these dependencies does not establish live
pricing or provider token bounds by itself.

For shutdown, stop top-level dispatch before observing background reviewers. A
registered `SubagentTool` exposes `background_task_registry`; its bounded `drain()`
waits for child streams without cancelling them. The generated composition uses a
separate registry per app. A false result leaves work owned and dependencies must
remain available. After streams settle, the app's other cleanup drains are still
required before closing provider transports or stores; registry settlement alone
does not establish remote-effect or environment cleanup.

`await application.inspect_execution_profile(task)` inspects the exact runtime
request shape used by `run()` without creating a session or product admission or
dispatching work. It delegates Cayu's read-only run preflights and reflects the
current runtime controls, including budget-policy identity. This fingerprint is
not source verification, authentication, or delivery approval. Execution still
reconstructs and validates current authority; retain and compare the expected
fingerprint when binding an application-owned accepted request.

Use stable, caller-owned `product_run_id`, `session_id`, and `task_id` values.
Reconstructing the application with the same IDs and the same admitted source
and runtime authority recovers an already published result instead of blindly
replaying work. Use new IDs for a new attempt. A run that already has a session is
recovered with that session's model, so binding the agent's
[model slot](cayu-cloud.md#model-slots) to another model changes new runs only.

## Authority fixed before execution

Admission observes a complete bounded source manifest and binds:

- source origin, workspace, destination, baseline revision, and clean committed
  Git `HEAD`, staged-index, and tracked-file-flag authority;
- the source projection that removes runtime/private directories, credentials,
  package stores, caches, build outputs, and the application-owned
  `docker-coding-image.json` authority receipt before copy-in or copy-back;
- task identity and the digest of the exact input messages;
- explicit parent-session and causal-budget IDs, when supplied; these are bound
  into admission and replay, not inferred from an enclosing Python workflow;
- the execution kind and its image authority (the exact Docker image, or for a
  brokered sandbox the trusted build context its broker must report), toolchain
  profile, dependency inputs, and no-network boundary;
- the exact Cayu execution-profile fingerprint for the requested run;
- tool-manifest, tool-policy, approval-policy, and redaction identities; and
- the finite required-check, reviewer, human-approval, and evidence bounds.

`CayuApp.inspect_run_execution_profile()` performs the same bounded read-only
initial preflights used by execution without creating a session or dispatching
provider, tool, hook, or environment-factory work. This lets the application
bind exact runtime authority before exposing the coding surface.

The product publishes a matching `WorkContract`, deterministic completion
verifier, and result resolver. Runtime events remain evidence, not authority:
model prose and tool output cannot waive a check, approve a review, change the
source destination, broaden the toolchain, or claim external delivery.

A new product run rejects a dirty source tree or non-default tracked-file index
flags before admission. Credential and generated-output patterns are outside the
source projection. Any other existing Git-ignored path fails admission, and a
newly created ignored path outside that policy blocks publication instead of
disappearing from final Git evidence. The bounded index observer supports the
complete admitted source-path envelope; Git submodules are rejected because the
flat source projection cannot preserve gitlink semantics.
The source workspace must itself be the root of that Git checkout on every
backend. An Agent's source as Cayu Cloud deploys it has no `.git`, so on Cloud
the application clones the repository the product should change at runtime and
passes that checkout as the workspace; a plain directory, or a directory inside
some other checkout, fails admission before a sandbox is allocated.
The checkout must also hold the toolchain profile's dependency inputs as the
image was built from them, on either backend, so the generated profile fits a
clone of the application's own repository. For any other repository, use
[the mode that installs from the clone's locks](#a-clone-of-any-repository).
After copy-in, the coding binding (Docker's or the brokered sandbox's)
re-observes the projected guest tree against the admitted source revision,
including each regular file's Git executable mode.
The transfer preserves `100644` and `100755` in both directions, and
revision-checked copy-back rejects concurrent host content or mode drift. A
source change between admission and copy-in therefore fails before provider or
tool execution can use a stale workspace.
Unsettled recovery reuses but freshly validates the previously admitted Git
control authority before dispatch. The application validates it again after
execution and immediately before patch-ready publication, while permitting the
expected copied-back working-tree changes. A changed host `HEAD`, staged index,
or tracked-file flag settles as a source conflict. Already settled historical
results remain recoverable after the run has intentionally changed the working
tree. Host Git observation and revalidation run outside the application event
loop, so bounded subprocess timeouts cannot stall unrelated async work.

## A clone of any repository

`build_coding_product_application(workspace_root=clone, repository=True)` works
on a repository the application has never seen, with no image and no setup for
it. It needs the `cayu-cloud` backend.

An application that reaches GitHub only through a connection slot, and so has no token to
clone with, makes the clone with
[`checkout_commit`](connector-toolkits.md#a-checkout-of-a-commit).
[Remote Git delivery through the same slot](remote-git-delivery.md#github-through-a-connection-slot)
takes its result, with GitHub's commit as the base.

`inspect_coding_repository(clone)` (in `cayu.environments`) reads the clone's
`HEAD` commit and returns its toolchain profile, whose `dependency_mode` is
`repository_locks`:

- **Projects.** Every directory up to two levels down whose commit has a
  `uv.lock` or a `package.json`, except samples and test fixtures. A
  `package.json` with dependencies counts only with a `package-lock.json`.
- **Installs.** `uv sync --locked` with the `dev`, `lint`, `test`, `testing` and
  `tests` extras and groups the project has, and `npm ci --ignore-scripts` where
  there is a `package-lock.json`. Package install scripts don't run: they could
  write into the repository, or fetch from hosts the sandbox can't reach.
- **Checks.** Fixed commands the locks and manifests ask for: `pytest`,
  `ruff-check` and `ruff-format` when `uv.lock` has the tool, `cayu-check` and
  `cayu-check-deploy` for a Cayu application (whose checks get a throwaway
  `CAYU_MEMORY_EVIDENCE_KEY`), and the `package.json` scripts named
  `build`, `lint`, `test`, `typecheck`, `format:check`, `check`, `check:*` and
  their usual variants, also those of an npm workspace's members, as `npm-lint` or `web-npm-check.build`. Every repository
  has `git-diff-check`. A task names the ones it requires from the application's
  `check_names`; there is no default.
- **Selectors.** `focused-pytest` runs chosen test files. `uv-lock` and
  `npm-lock` update a lock after its manifest changed.

A session installs after copy-in, before the first model call. Before each check,
and each command that needs the dependencies, it compares every lock and manifest
with what was installed, and the installed files with what the install left, and
installs again when either changed. No check runs
against another lock than the workspace holds: each records
`dependency_inputs_sha256`, the digest of what it ran with, and a check that
changes a lock itself doesn't pass. An install that fails is refused with its
output, and `patch_ready_for_delivery` needs every check to have run with
installed dependencies.

What installs and checks generate (`.venv`, `node_modules`, caches, `*.egg-info`,
and `build`, `dist` or `target` unless the repository tracks one) is outside the
source projection and the sandbox's Git status, so it can't reach the patch. An
install that changes any other file fails. Nothing runs, and nothing is copied
back to the clone however the session ends, until each such file is exactly as it
was before the install: its content, its executable mode, its kind, or its
absence. Editing the file further doesn't count as that, and the run then ends as
`dependency_install_failed` with the file named in the check's result. What the committed `.gitignore` files
ignore, such as a local database a check writes, is outside it too, except by a rule
that a later `!` rule makes an exception to. `.env`,
`.netrc` and `.pypirc` are left out even when tracked, and so is an `.npmrc` that
holds a secret rather than a `${VARIABLE}`; `*.pem`, `*.key`, `credentials.*` and
the like only when the repository tracks none.

A patch can't choose what an npm check runs: no check runs once an `.npmrc`, or a
`package.json` script the run was admitted with, changed, or a script gained a
`pre` or `post` one. That covers the members of a workspace. A new script is fine.
npm scripts run offline, so `npx` can't fetch a tool the lock doesn't have.

The sandbox reaches PyPI, npm and GitHub's npm registry
(`PACKAGE_REGISTRY_HOSTS`) for the whole session, over the broker's `allowlist`
egress, and nothing else. It holds no credential, so a private package installs
only where the broker authenticates the fetch. For an npm package, bind a token to
it in Cayu Cloud and name it in
`BrokeredCodingBackendOptions(npm_packages=["npm.pkg.github.com/@example/ui"])`, or in
`CAYU_CLOUD_SANDBOX_NPM_PACKAGES`
([how it works](environment-factories.md#coding-in-a-sandbox-brokered-by-cayu-cloud)).
GitHub's registry wants a token for public packages too, so name every package a lock
takes from it; an install that fails for one that isn't named says which. The
repository's `.npmrc` can name the registry and refer to a token as
`${NODE_AUTH_TOKEN}`, which stays unset. A repository whose locks name
another host, such as a private index or a Git dependency, fails its install.

The sandbox image is generic. It needs `/usr/bin/git`, `/usr/local/bin/uv` with a
Python the repository accepts, and `/usr/local/bin/node` and `npm` for a
repository with a `package.json`; what is missing fails admission before anything
is copied in. `CAYU_CODING_REPOSITORY_IMAGE` names it. The default,
`coding-python`, has no Node.

The task's required checks are added to the agent's instruction. An application
belongs to the commit it was built at: once the clone is at another one, a new
run is refused until the application is built again.

The profile comes from the commit, not the working tree, so an application
rebuilt over the same clone after a run published its change recovers that run.

Limits: a repository with very many projects offers the first of its checks, about
100. A repository without a `uv.lock` or a `package-lock.json` gets nothing
installed. A project the patch itself adds isn't installed or checked in that
run. A path only Git ignores blocks publication, as in every mode: one a patch
adds to `.gitignore`, or a rule that also covers a tracked file.

### A clone with a merge conflict in a manifest or lock

A `uv.lock`, `pyproject.toml`, `package.json` or `package-lock.json` that can't be
parsed, usually because it holds merge conflict markers, can't say what to install
or check. `inspect_coding_repository` raises a `ValueError` that names the file.

To have a run resolve the conflict, name a commit to read such a file from:

```python
product = build_coding_product_application(
    workspace_root=clone, repository=True, fallback_revision=base_commit
)
```

`fallback_revision` is the full ID of a commit in the clone. Name one you trust to
define checks, such as the head of the base branch: for a file that can't be
parsed, its version decides the check names, the extras and groups to install, and
the `package.json` scripts the run is admitted with. Every other file is still read
from `HEAD`. Without a readable version there, inspection fails as before.

A nested manifest with conflict markers counts too, such as a workspace member's,
when the fallback revision has a readable version of it. One that is malformed
without them, such as a test fixture, is left alone.

The profile lists these files in `unreadable_dependency_paths`, and the task's
instruction tells the agent to resolve them. The session starts without
installing anything. Until every one can be parsed, each check,
and each command that needs the dependencies, is refused as
`dependency_install_failed` with the file named. The first check after that
installs every project, and only then runs. Cayu parses the files itself,
because `npm ci` accepts a lock with markers in it.

The scripts stay the admitted ones: if the resolved `package.json` keeps another
version of one than the fallback revision has, no check runs. To recover a run,
build the application with the same `fallback_revision`.

## `patch_ready_for_delivery`

This state is accepted only when all of the following are true:

1. Every application-required named check has one settled passing receipt from
   the admitted execution profile, including a measured duration and bound to
   the exact final workspace revision.
2. Every retained structured command has a complete collected and published
   result, an admitted exit code, bounded output identity, measured duration,
   and settled workspace effect. A complete admitted nonzero diagnostic may be
   retained; partial, ambiguous, or cancelled command evidence does not pass. A
   timed-out command, or one with an unadmitted exit code, passes only as one of
   the [calls that changed nothing](#calls-that-changed-nothing).
3. All retained mutations are settled; partial, stale, or ambiguous effects do
   not pass. A call that certainly changed nothing is not a mutation.
4. Revision-aware source publication completed or proved the source unchanged,
   a complete final source revision is known, and the runtime-owned receipt
   authenticates the destination/workload identities, conflict policy,
   copy/delete counts, and secret-free settlement snapshot digest.
5. Complete bounded final Git status, summary, and diff evidence was retained.
   The backend's coding binding captures this evidence at finalization, verifies
   that its ephemeral Git `HEAD`, index entries, tracked-file flags, and
   effective configuration were not changed,
   proves that the retained Git entries and counts cover every byte-level path
   change in the copied workspace, and seals the result into the runtime
   finalization receipt only for the exact Docker coding binding or the exact
   brokered-sandbox coding binding, which share this code. Model-invoked
   Git output is not settlement authority. The diff includes untracked-file
   contents and preserves exact textual whitespace. The binding compares raw and
   Git-filtered object identities at the baseline and final state; any actual
   text, encoding, ident, or clean-filter transformation on a changed path makes
   the diff incomplete. Includes and effective clean, smudge, or process
   filter commands are rejected before filtered hashing. Pagination, runner
   truncation, unresolved projection truncation, redaction, or omitted binary
   evidence does not pass.
6. Configured reviewer and human gates have explicit application-owned
   settlement. A successful delegated tool call is not itself review approval.
7. The admitted source, task, session, agent, toolchain, execution profile, and
   application identities still match.
8. No external delivery effect was performed by the core product.

Any artifact used to settle these gates is read back in full and checked against
its content digest, size, session, agent, environment, media type, and operation
metadata. Missing, substituted, redacted, or truncated artifacts fail closed.

The result says the patch is ready for an optional delivery layer. It does not
say that delivery happened.

### Calls that changed nothing

A model often gets a call wrong and then corrects it: an edit against a stale
revision, a missing argument, an unknown command. Such a call is in the result's
`no_effect_calls`, with its event, and doesn't decide the state. It counts as one
only when the record proves that it left the workspace unchanged, which its
`basis` names:

- `refused_before_run`: a `tool.call.blocked` event whose recorded source refuses
  a call before its tool runs. The sources are the tool policy (invalid
  arguments, or a rule of the application), a `before_tool_call` hook, a tool the
  request didn't expose, and a policy evaluation that never finished. A command
  policy's refusal counts for `run_check`, `run_command` and `exec_command`,
  which run one command each.
- `refused_by_tool`: a failed `edit_file`, `write_file`, `delete_file` or
  `apply_patch` whose result records `mutated: false`, or one of these,
  `run_check` or `run_command` that refused its arguments as
  `invalid_arguments`.
- `workspace_unchanged`: a failed `run_command` that settled, with the same
  complete workspace manifest before and after it.

Everything else fails closed as before: a mutation or command that failed without
that record, a partial or ambiguous outcome, a blocked call from another source,
and a call after which the runtime observed another workspace revision than before
it. A person's denial always ends the run as `denied`. What the model says about a
call is never read. The other conditions above still apply, so the required checks
must pass on the final revision.

## What each backend proves

`runtime.execution_kind` in the admitted request and in every result names the
backend, and each kind has its own warning and work-contract constraint.

| | Docker (`trusted_repository_docker`) | Cayu Cloud brokered sandbox (`trusted_repository_brokered_sandbox`) |
| --- | --- | --- |
| Image authority | `runtime.image_fingerprint`: the exact local image, which this process verifies on the Docker daemon before a container starts. | `runtime.sandbox_trusted_build_context_sha256`: the reviewed image build inputs. The broker reports them for the image each sandbox starts from, and a sandbox that reports anything else fails toolchain admission. No process of the application inspects the image. |
| No network, no credentials | Observed live on the container. | The broker's reported guarantees for a sandbox created with egress `none`. |
| Toolchain executables and admission probes | Probed live in the container. | Probed live in the sandbox. |
| Files outside the workspace, including the image's `git` and toolchain | A read-only root filesystem, checked on the container. | As the sandbox provides them: the profile's support paths are checked to exist, not to be read-only, so a trusted workload could change them during a session. |
| Copied tree is the admitted source revision | Re-observed by the binding after copy-in. | The same. |
| Final Git status, summary and diff | Captured and sealed by the binding. | The same, by the same code. |
| Source copy-back | Always, revision-checked (`sync_back: always`). | On a completed session, revision-checked (`sync_back: on_success`); the result records which. |
| Constraint | `trusted_docker_boundary` | `trusted_brokered_sandbox_boundary` |

A [clone of any repository](#a-clone-of-any-repository) has its own kind,
`trusted_repository_registry_sandbox`. It proves what the brokered sandbox does,
with these differences:

| | `trusted_repository_registry_sandbox` |
| --- | --- |
| Image authority | `runtime.sandbox_image`: the catalog name the broker reports for the sandbox. It is a name, not a digest: what the image contains is the broker's. |
| Network | `runtime.network` is `package_registries` and `runtime.network_hosts` lists the hosts. The broker reports the allowlist and that everything else is denied; a sandbox that reports another list fails before anything is copied in. |
| Dependencies | `runtime.dependency_locks`: the digest of each admitted lock and manifest. Each check's `dependency_inputs_sha256` covers what it ran with, after the patch. |
| Constraint | `trusted_registry_sandbox_boundary` |

Docker refuses this kind: a container's network can't be limited to those hosts
there, and the result would claim a boundary nothing enforces.

Neither kind is hostile-code isolation as far as the product is concerned: it
admits repositories the application classified as trusted. A brokered sandbox
is destroyed when its session's binding finalizes and cannot be reattached, so
an invocation that died before finalization is not finished there; a settled
one is recovered with `recover_settled(task)` as on Docker. A broker bounds the
output of one command (2 MiB as encoded in its answer), and the binding reads
its ephemeral Git index in one command, so a checkout whose index listing is
larger fails the run instead of passing with partial evidence.

## Non-success and recovery states

The lifecycle distinguishes `checks_not_run`, `checks_failed`,
`source_conflict`, `toolchain_rebuild_required`, `dependency_install_failed`
(a clone's locked dependencies could not be installed, at the start or after a
change to a lock), `review_required`,
`human_input_required`, `blocked`, `denied`, `cancelled`, `failed`, `partial`,
`ambiguous`, and `reconstruction_required`. These are product results or
fail-closed recovery signals, not alternate spellings of success.

A session that stops on `ask_user` ends as `human_input_required`; any other
interruption ends as `cancelled`. `blocked` means a call was blocked and the record
doesn't prove that nothing of it ran.

Lifecycle receipts and product artifacts are append-only and content-addressed.
Before publishing any terminal candidate, including a non-success result, the
runner records ready-to-publish and publishing receipts bound to the exact
candidate digest. If the result artifact becomes durable before its final
lifecycle receipt, retry reconstructs and returns that exact result without
dispatching the session again. An active or ambiguous prior attempt is not
silently replayed: the runner requires evidence reconstruction. Before initial
execution lifecycle mutation or session dispatch, the runner atomically creates one
deterministic execution-claim artifact. This is a compare-and-swap boundary:
among concurrent callers for the same product run, one wins and every loser
fails without modifying the winner's lifecycle. If the source baseline changed
before execution, admission fails with a source conflict. If Docker or
dependency authority drifted, the toolchain must be rebuilt and explicitly
readopted. Dependency-sensitive checks verify the exact inputs both before
dispatch and after the runner is quiescent, so a repository check cannot modify
its own toolchain authority and retain a passing result.

`CodingProductRunner.recover_settled_execution(request)` reconstructs product
publication for the exact original invocation after that invocation has settled.
It checks the retained initial source observation, original session incarnation
and invocation anchor, a consistent durable event snapshot, and Runtime's
invocation-release evidence. It does not dispatch a provider or remove the
execution claim. Cleanup may advance the run epoch: retained Runtime rebind
receipts must prove the unchanged invocation identity and profile across those
advances. Missing lineage remains reconstruction-required; identical values in a
new admission do not substitute for that proof.
A missing result after `ready_to_publish` or `publishing` is
recompiled with the original lifecycle prefix and must match the already-selected
candidate digest; changed evidence cannot select a replacement candidate. An
ordinary retry's `result_publication_unsettled` diagnostic does not discard that
selection. Malformed published evidence is rejected rather than overwritten.
A published result keeps its state, whatever rule it was compiled under. If a
release that had no `no_effect_calls` selected a result and stopped before it
published it, recovery compiles that result again under that release's rule.

This entrance does not resume unfinished work or accept a later resumed or
recreated invocation as the original execution. It can reconstruct a non-success
result and does not manufacture publication or check evidence. A recovered
result is historical evidence, not permission to execute or deliver; delivery
retains its separate current-source and destination checks.

Generated `CodingProductApplication` exposes this as `recover_settled(task)`.
Reconstruct the application with the same persistent stores and pass the original
`CodingProductTask`. Missing admission and changed task/runtime authority fail
instead of starting a new run. The workflow delegates reconstruction to Runtime;
it does not parse checkpoints or create its own recovery owner.

`CodingProductRunner.inspect_settled_execution(request)` performs the original
invocation, source-authority, lineage, and release checks without publishing a
product or executing the source-publication validator. It returns a
`CodingProductExecutionInspection` containing the request fingerprint, the exact
release-evidence fingerprint, and bounded, defensively projected events,
including for interrupted invocations. Its `tool_call_ordinals` tuple aligns
with those events and correlates the full original private model-step, attempt,
tool-round and call identity without exposing those identifiers. Non-tool or
unresolvable records have `None`; consumers must not infer a call identity from
that absence. Ordinals are local to this exact transcript, not execution or
cleanup authority. They permit consumers to distinguish batched starts from
missing or duplicate terminal evidence without comparing presentation aliases.
These
events are not a successful result, nor proof that an enclosing application
worker or an ambiguous external effect has stopped. Application-owned task
reconciliation must establish those facts separately. Resumed or recreated
invocations are rejected even when a product publication already exists.

## Extending the product

Keep product policy in the generated domain and workflow files. Custom language
profiles remain public Cayu `CodingToolchainProfile` values (or
`DockerCodingToolchainProfile` for an application that only runs on Docker) with
finite named checks and structured command authorities; pass the selected
profile into `CodingProductApplication`, with the `execution_kind` of the
backend it runs on. A brokered-sandbox product needs a profile with
`trusted_build_context_sha256`. Preserve the exact-profile inspection and all
evidence gates when replacing the generated Python composition.

Application-owned environment adapters must preserve the request-bound source
copy authority through
`DockerCodingEnvironmentFactory.create_workspace_binding(...)`;
`BrokeredSandboxCodingEnvironmentFactory` passes it to its own binding.
Generated projects must not parse Cayu's private authority metadata or import
private `cayu._*` modules.

External delivery is a separate optional composition. It should consume only an
accepted immutable coding-product artifact, establish its own credentials,
idempotency, provider authority, and receipts, and retain commit/push/PR/CI/merge
state independently. Cayu's maintained first layer is the
[approved remote Git delivery](remote-git-delivery.md) broker, selected in a
generated Docker coding application with `--with remote-git-delivery`.
Applications that also need a pull request, exact-head checks, and bounded
review feedback can select the subsequent [GitHub delivery](github-delivery.md)
layer with `--with github-delivery`.
