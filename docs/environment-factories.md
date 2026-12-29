# Environment Factories and Workspace Bindings

This is a how-to guide for provisioning an execution **environment** per session and
attaching a **workspace binding** that moves files between durable storage and the runner.
Use it when a single static environment isn't enough — when each session needs its own
sandbox, its own checked-out repo, a restored snapshot, or files copied into a remote
runner and copied back out afterwards.

Three nouns underpin everything below:

- **Workspace** — a session's durable file storage (what the agent's file tools read/write).
- **Runner** — where tool commands actually execute (a local process, a container, a cloud sandbox).
- **Binding** — connects the two: it makes workspace files available to the runner before the
  run and persists them after. When the runner already shares the workspace's filesystem the
  binding is a no-op; when it doesn't, the binding copies, restores, or mounts.

Cayu deliberately does **not** encode every vendor/filesystem combination (E2B + S3, ECS +
EFS, Modal + object store, Kubernetes + PVC, …) in core. Instead it gives you two small
contracts — `EnvironmentFactory` and `WorkspaceBinding` — plus a handful of built-in
bindings, and you compose the rest as example-level recipes. This guide covers both
contracts, the built-in bindings, and where to find worked examples.

Two runnable, API-key-free examples accompany this guide:

- [`examples/environments/local_native.py`](../examples/environments/local_native.py) — the
  simplest factory: a fresh local workspace + local runner per session, joined by
  `NativeBinding`.
- [`examples/environments/snapshot_restore.py`](../examples/environments/snapshot_restore.py) —
  a custom binding that restores a workspace from a snapshot before the run and saves a new
  one after, for reproducibility / fork workflows.

## The lifecycle

For each session the runtime walks a fixed order (owned by
`src/cayu/runtime/_environment_lifecycle.py`):

```
factory admission        ->  verifies side-effect-free pre-create evidence
factory.create(request)  ->  produces a concrete Environment (workspace + runner + binding)
runner admission         ->  verifies a runner returned directly by the factory
binding.bind(...)        ->  makes the workspace available to the runner (copy-in / restore / checkout)
final runner admission   ->  verifies the exact runner exposed by the binding
   ... the agent runs, tools read/write/exec against the bound workspace ...
binding.finalize(...)     ->  persist / sync-back / snapshot, using the session outcome
   ... cleanup runs regardless of outcome (completed / failed / interrupted) ...
```

The direct-runner admission happens before reconnect identity is checkpointed. The final
admission always runs after binding because a binding may supply or replace the runner.
`bind` runs before the first tool call; `finalize` runs when the session ends (completed,
failed, or interrupted) and receives the `outcome` so it can decide what to persist.

### Bounded lifecycle progress

Set `EnvironmentSpec.lifecycle_policy` when operators need a content-free view of slow
factory, binding, and finalization work:

```python
from cayu.environments import EnvironmentLifecyclePhase, EnvironmentLifecyclePolicy, EnvironmentSpec

spec = EnvironmentSpec(
    name="hosted",
    lifecycle_policy=EnvironmentLifecyclePolicy(
        lifecycle_timeout_seconds=1800.0,
        phase_timeout_seconds={EnvironmentLifecyclePhase.TRANSFER: 300.0},
        progress_min_interval_seconds=1.0,
        max_progress_events=128,
    ),
)
```

A partial `phase_timeout_seconds` mapping overrides the named phases and retains finite
defaults for every other phase. The complete policy is part of the execution-environment
profile and application manifest, so a resume fails before work when the configured bounds
drift.

Configured environments emit bounded `environment.lifecycle.progress` events for factory,
binding, finalization, release, and retained-cleanup operations. The public
`EnvironmentLifecycleProgress` projection reports only the operation and phase, status,
aggregate item/byte or active/queued counts, elapsed time, deadline, event index, and opaque
operation/binding-generation authority. It never accepts paths, file names, contents,
commands, credentials, or adapter messages. Aggregate counters are limited to exact portable
JSON integers, operation identities are deterministic for the same session, environment,
invocation, operation, and binding generation, and the configured event cap always reserves
room for one terminal observation.

Incomplete-session recovery also inspects the latest progress record for the fenced
interaction. If process loss left a nonterminal operation with no live owner, recovery
appends one deterministic terminal `retained` record with
`recovery_disposition="orphaned_stale"`; acknowledgement-loss retries reconcile that exact
record. Recovery never replays the ambiguous filesystem operation. A successor recovery run
uses its new run epoch in the opaque operation identity, so its progress cannot be confused
with the retained predecessor.

The shared phases cover ownership admission, factory provisioning/reconnect, source and
target observations, staging admission, archive preparation, transfer/materialization,
execution-ready publication, copy-back conflict preflight/publication, release, and retained
cleanup. `SyncBinding` publishes aggregate progress for its built-in phases. Custom factories
and bindings can obtain the runtime-owned reporter with
`current_environment_lifecycle_progress_reporter()` while their lifecycle callback is active.
Whether or not a policy is set, the runtime also times `SyncBinding`'s built-in phases and
Cayu's sandbox steps and records them on the operation's terminal event as `phase_timings`
(see [Environment step timings](runtime-contracts.md#environment-step-timings)).
Release callbacks run under the release reporter as well. When delegated cleanup remains
owned after a release bound, the release operation terminates as `retained` and Cayu publishes
an explicit terminal retained-cleanup owner rather than claiming a clean release.

The current deadline mode is reported explicitly as `cooperative_progress_boundary`.
Cayu records whether the lifecycle or phase bound expired and rejects the overrun when the
runtime or adapter crosses a reporting boundary; it does not claim that a
cancellation-resistant opaque provider call has been stopped. Existing mutation fencing and
retained cleanup remain authoritative for deciding whether resources are safe to release. Do
not treat a deadline event by itself as proof that an external allocation or filesystem
mutation is quiescent.

## Writing an `EnvironmentFactory`

`register_environment` attaches **one** pre-built environment shared by every session;
`register_environment_factory` registers a **builder** the runtime calls once per session via
`create(request)`. Prefer a factory whenever sessions need isolation — their own sandbox, their
own per-session directory or git checkout, or a restored snapshot.

A factory subclasses `cayu.environments.EnvironmentFactory` and implements one async method, `create`,
returning an `EnvironmentFactoryResult` that wraps a concrete `Environment`:

```python
from cayu.environments import Environment, EnvironmentFactory, EnvironmentFactoryRequest, EnvironmentFactoryResult, EnvironmentSpec, NativeBinding
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace


class LocalNativeFactory(EnvironmentFactory):
    def __init__(self, base_root):
        self._base_root = base_root

    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        root = self._base_root / request.session_id     # one directory per session
        root.mkdir(parents=True, exist_ok=True)
        return EnvironmentFactoryResult(
            environment=Environment(
                EnvironmentSpec(name=request.environment_name),
                workspace=LocalWorkspace(root),
                runner=LocalRunner(root),
                binding=NativeBinding(),
            )
        )
```

Register it as the default (or under a name) instead of a static `register_environment`:

```python
app.register_environment_factory(EnvironmentSpec(name="local"), LocalNativeFactory(base), default=True)
```

### Secret scope and workspace-mutating tools

A factory's `secret_resolution_scope` is `"dynamic"` unless it overrides the property
to return `"static"`. A dynamic environment can resolve secrets after a tool call
starts, so Cayu can't prove its workspace, observer and artifact-store names are
secret-free when a workspace-mutating tool (`WriteFileTool`, `EditFileTool`,
`DeleteFileTool`, `ApplyPatchTool`, `ExecCommandTool`, `RunCommandTool`,
`RunCheckTool`, `MaterializeSharedArtifactTool`) records its observation intent. It stores them only as keyed aliases,
which needs the session store's public authority alias keyring.

A factory that never returns a vault or credential proxy should say so. Cayu enforces
the declaration and rejects a result that breaks it:

```python
class LocalNativeFactory(EnvironmentFactory):
    @property
    def secret_resolution_scope(self):
        return "static"
```

A factory that does return a vault or proxy stays dynamic, and the application then
needs a persistent keyring on its store, generated once and kept with the database:

```python
from cayu.runtime import public_authority_alias_codec_from_environment

codec = public_authority_alias_codec_from_environment()  # CAYU_PUBLIC_AUTHORITY_ALIAS_* variables
app = CayuApp(
    session_store=SQLiteSessionStore(path, public_authority_alias_codec=codec),
    public_authority_alias_keyring=codec.keyring,
)
```

When the store has no keyring, Cayu checks this as early as it can. For a concrete
environment with a workspace and a vault or credential proxy, registering it next to
an agent with a workspace-mutating tool raises `RuntimeError`. For a dynamic factory,
registration can't know whether `create()` returns a workspace (one that doesn't never
needs the keyring), so the check runs when the factory creates a fresh
environment: if the result has a workspace and the agent has a workspace-mutating
tool that the session's tool ceiling allows, the session fails before its first
model call. Reconnecting an existing allocation (resume, recovery, finalization
cleanup) isn't refused; a mutating tool call there fails on its own as
`tool.call.failed`. Either error names the tool,
the environment and the fixes. Tests built on `CayuApp()` with no `session_store`
don't catch the problem: the default in-memory store makes its own random key. Test
with the store and keyring setup you deploy.

### Per-request local workspaces

`LocalWorkspaceEnvironmentFactory` attaches a prepared directory whose ownership
the application has already established. It resolves symlinks, rejects missing
directories and roots outside `allowed_roots`, and forwards runner admission
proof. A parent-directory allowlist does not authorize access to another
session's or tenant's directory.

```python
from pathlib import Path
from cayu.environments import LocalWorkspaceEnvironmentFactory

# Populate this trusted mapping when the application admits and prepares a job.
prepared_roots = {"review-42": Path("/srv/reviews/review-42").resolve()}
factory = LocalWorkspaceEnvironmentFactory(
    allowed_roots=["/srv/reviews"],
    root_from_request=lambda request: prepared_roots[request.session_id],
)
app.register_environment_factory(EnvironmentSpec(name="checkout"), factory, default=True)
request = RunRequest(
    session_id="review-42", agent_name="reviewer",
    messages=[Message.text("user", "Review this checkout")],
)
```

Metadata selection is also supported, but requires an explicit
`authorize_root(request, resolved_root)` callback returning exactly `True` for
an owned session/path pair. Metadata can be authored by users or subagents:
never treat the path itself as authorization. For the same trusted mapping:

```python
factory = LocalWorkspaceEnvironmentFactory(
    allowed_roots=["/srv/reviews"],
    metadata_key="checkout",
    authorize_root=lambda request, root: prepared_roots.get(request.session_id) == root,
)
```

`workspace_root_from_metadata` only parses a path and
`require_allowed_workspace_root` only checks containment; custom integrations
must separately enforce ownership. All callbacks are synchronous and
side-effect free. Prepare directories before `app.run`.

For Docker, retain the actual `DockerRunner` returned by preparation. A bare
`DockerRunner(name)` lacks the exact container identity needed by final
executable admission. Prepare the container before admission, using an image
with the tools your agent requires:

```python
root = prepared_roots["review-42"]
prepared_runners = {"review-42": await DockerRunner.create(
    "review-42", image="your-review-image:tag", mount_path=str(root),
    close_action="none",
)}
factory = LocalWorkspaceEnvironmentFactory(
    allowed_roots=["/srv/reviews"],
    root_from_request=lambda request: prepared_roots[request.session_id],
    runner_factory=lambda root, request: prepared_runners[request.session_id],
    binding_factory=lambda root, request: NativeBinding(default_path=str(root)),
)
```

`mount_path` mounts the host root at the same absolute guest path. The
application owns allocation, mapping, and disposal, and the callback must return
the same prepared runner at admission and creation. Use
`DockerCodingEnvironmentFactory` when Cayu should allocate and own the container.
A `binding_factory` can also select `GitRepositoryBinding` for a queued commit.

Give each concurrent run a different root. Local execution and path checks do
not sandbox hostile code or prevent a hostile filesystem owner from replacing
paths. Supply `execution_profile_identity` when declaring stable callback
behavior for recovery.

#### Dropping finished sessions from a shared app

One `CayuApp` with this factory can serve every request. Sessions stay in the
session store until something deletes them, so a long-running app should delete
each session once it has the answer. `CayuApp.delete_session` does that:

```python
async def handle(session_id: str, root: Path, prompt: str) -> list[Event]:
    prepared_roots[session_id] = root
    events = [event async for event in app.run(RunRequest(
        session_id=session_id, agent_name="reviewer",
        messages=[Message.text("user", prompt)],
    ))]
    if events[-1].type in {EventType.SESSION_COMPLETED, EventType.SESSION_FAILED}:
        await app.delete_session(session_id)
        prepared_roots.pop(session_id, None)
    return events
```

An interrupted session, for example one waiting for an approval, can still
resume, so keep it and its root until it finishes.

`delete_session` runs the same closure as `DELETE /api/sessions/{id}`. It
removes the session's events, transcript, checkpoint and grants, its settled
tasks and its session-scoped artifacts, and keeps budget records. It does not
touch the workspace directory, which the application owns. It raises
`ValueError` and keeps the session when the session is still pending, running
or interrupted, has active tasks or child sessions, or has anything the closure
cannot fully list or erase. `finished_only=False` also deletes pending and
interrupted sessions. It returns `None` for a session that does not exist.
A registered artifact store must be able to claim a session's artifacts
(`supports_session_closure_claims`); otherwise deletion raises
`ValueError("Artifact store cannot fence session closure.")` and the HTTP route
answers 409, before anything is claimed or erased. A deletion that stopped part
way keeps a claim on the session, so other deletions refuse it until the same
deletion is retried. If you won't retry it, `await
app.release_session_closure(session_id)` gives that claim up.

With `InMemorySessionStore`, deletion keeps memory bounded. The store keeps a
closure receipt of a few kilobytes per deleted session, so the id stays retired
and a repeated erase returns the same report, but only for the newest
`closure_receipt_limit` deletions (10,000 by default). Once a receipt is
evicted, the standalone session store frees its identity reservation and its
erase cannot be replayed. This does not free dependent-store deletion fences:
application run and fork admission refuse IDs still retired by the task store.
Use fresh session IDs when combining stores. SQLite and Postgres keep every receipt. To drop old sessions on a schedule
instead, use storage retention with a durable store
([Storage retention](storage-retention.md)).

When a factory attaches an already-configured durable artifact store to every
concrete environment, register that same store with the factory registration:

```python
app.register_environment_factory(
    EnvironmentSpec(name="hosted"),
    hosted_factory,
    artifact_store=durable_artifact_store,
    default=True,
)
```

This does not create a session environment or transfer artifact ownership to
Cayu. It gives control-plane endpoints such as `/api/artifacts` a stable handle
for inventory and reads even after the per-session runner has been finalized.
`CayuApp.attach_file(...)` also uses the handle for prompt-attachment writes
without materializing the factory. Stores that exist only after
`create(request)` cannot be listed outside that session or receive prompt
attachments before the session environment exists unless the application
exposes a stable store this way.

`default=True` is an explicit application-wide choice: a `RunRequest` without
`environment_name` selects this factory. Omit it (or pass `default=False`) when
the factory should be available only by name, then set
`RunRequest.environment_name="local"` for runs that should provision it. The
first registered environment is not made the default automatically.

Notes:

- `EnvironmentFactoryRequest` carries the durable session context: `session_id`,
  `agent_name`, `environment_name`, `interaction_id`, `operation`,
  `parent_session_id`, `causal_budget_id`, `labels`, `metadata`, and
  `reconnect_metadata`. `operation` is `CREATE` for new sessions and a fork's
  first child allocation, and `RECONNECT` for resume/recovery. A reconnect
  operation must fail closed when its durable metadata is missing; it must never
  silently allocate a replacement.
  The request also carries the agent's copied `execution_requirements`; those
  requirements come from application-controlled agent registration, not from a
  per-run request. Factories should key per-session resources off `session_id`.
  They normally also include a clause for each requirement declared by a tool the
  session may use. When Cayu can't build those clauses, `reap_allocation` and
  `release_deferred_materialization` receive only the agent's own requirements.
  That happens when a tool the session used is no longer registered, or when tool
  declarations conflict with the agent's requirements or exceed the clause bound.
  The clauses of tools that are still registered are then left out too. A factory
  must not need per-tool clauses to find or remove what it allocated.
- `EnvironmentFactoryResult.reconnect_metadata` is checkpointed automatically.
  It must be versioned, JSON-safe, non-secret identity only. A fresh factory must
  either attach the exact resource named by that metadata or return a typed
  unsupported/invalid result; silently creating a replacement is not reconnect.
  A reconnectable fresh-path virtual-egress adapter must also preserve Cayu's
  backend allocation fingerprint in that metadata; a reconnect without that
  positive identity proof fails closed before adapter preparation.
- `EnvironmentFactoryResult.allocation_fingerprint` is the content-free identity
  of the backend allocation, a lowercase SHA-256 digest. Cayu checkpoints it
  next to `reconnect_metadata` and uses it to match a disposed allocation to the
  bindings that used it, so a session whose container was already disposed can
  still be settled and resumed. Cayu's Docker coding and virtual-egress
  factories set it. A factory that wraps another factory passes the inner
  result's `allocation_fingerprint` through, even when it nests the inner
  `reconnect_metadata` under its own keys. A reconnect must publish the
  identity its allocation was checkpointed with. A top-level `reconnect_metadata["allocation_fingerprint"]`
  is still read when the field is unset, and must equal the field when both
  are set.
- A result that owns live resources represented by `reconnect_metadata` should
  provide `EnvironmentFactoryResult.release`. The runtime calls it with
  `DISCARD` when a new allocation fails before the durable checkpoint and
  `PRESERVE` for a reconnect or when a new allocation was checkpointed but its
  completion event or later setup failed before successful workspace binding.
  `PRESERVE` must detach/release
  host-side handles without deleting
  the reconnectable resource; the callback should be idempotent. Cayu's virtual
  egress factory supplies this callback automatically. Release callbacks are
  cancellation-safe and bounded to 15 seconds by default; set
  `release_timeout_s` on the result when the provider needs a different bound.
  If binding fails for a newly created recoverable allocation, Cayu then
  fences its exact published receipt into `REAPING` and calls the factory's
  `reap_allocation` hook. Cleanup completes only after the provider records
  `REAPED`; errors and timeouts remain owned by `drain_environment_cleanups`.
  Reconnected allocations remain preserved. Wrappers around recoverable
  factories must forward `reap_allocation` as well as `create_recoverable`.
  Code that calls a factory directly, outside `CayuApp`, assumes the same
  obligation and must release a result whose binding never succeeds.
- `EnvironmentFactoryResult.environment` must be **exactly** an `Environment` (not a
  subclass) — build one and set `workspace`, `runner`, and `binding` on it.
- The `binding` is attached to the `Environment`. If you omit it, the binding step is
  skipped entirely — no `bind`/`finalize` runs and no binding events are emitted (the
  runtime does **not** substitute a default binding). Pass one (e.g. `NativeBinding()`)
  whenever you want the bind/finalize/snapshot lifecycle.
- `VirtualEgressEnvironmentFactory` adds a `workspace_factory` convenience for
  provider-native workspaces. It receives the public lifecycle-managed runner;
  when supplied without `inner_binding`, the virtual-egress factory attaches
  the workspace with `NativeBinding`. For example,
  `workspace_factory=E2BWorkspace` produces a first-party workspace
  in the enforced sandbox without exposing the raw `E2BRunner`.

### Coding in a cloud sandbox

`SandboxCodingEnvironmentFactory` (in `cayu.egress`) is the cloud counterpart of
`DockerCodingEnvironmentFactory`: each session gets its own sandbox, a durable
`source_workspace` (a `LocalWorkspace` outside the sandbox) is copied in before
the first tool call, file, search, check and command tools run inside the
sandbox, and changes are copied back according to `sync_back` (`on_success` by
default). The sandbox filesystem is reconstructible execution state; the source
stays canonical.

- `.git`, `.cayu` and `.runtime` never cross in either direction. The sandbox
  gets the working tree, not the host's repository, so it can't write git
  config or hooks into the host checkout. Git commands inside the sandbox see
  no repository unless the workload creates one.
- The sandbox copy also excludes whatever the source workspace excludes (for
  example `excluded_directory_names=("__pycache__",)`) and
  `sandbox_excluded_directory_names`.
- Copy-back is revision-aware: if a source file changes outside the sandbox
  after copy-in, the session's finalization fails with a
  `SyncBindingSourceConflictError` instead of overwriting that change.

The provider is chosen only by the adapter, so callers don't change when a
different cloud's sandbox is used. AWS Lambda MicroVM is the first
implementation:

```python
from cayu.egress import (
    ApprovedEgressDestination,
    HttpEgressPolicy,
    SandboxCodingEnvironmentFactory,
    SandboxWorkspaceTransferLimits,
)
from cayu.egress.aws_lambda_microvm_adapter import LambdaMicroVMEgressAdapter
from cayu.egress.proxy_exposure import VpcTaskProxyExposure
from cayu.workspaces import LocalWorkspace

factory = SandboxCodingEnvironmentFactory(
    adapter=LambdaMicroVMEgressAdapter(
        region_name="us-east-1",
        egress_network_connector_arn=egress_connector_arn,
        exposure=VpcTaskProxyExposure(task_private_ip),
        runner_options={"default_cwd": "/workspace/project"},
    ),
    image=microvm_image_arn,
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    policies={
        "pypi": HttpEgressPolicy(
            name="pypi",
            allowed_hosts=["pypi.org", "files.pythonhosted.org"],
            allowed_path_prefixes=[("GET", "/simple"), ("GET", "/packages")],
        )
    },
    approved_destinations=[
        ApprovedEgressDestination(destination=host, policy_name="pypi")
        for host in ("pypi.org", "files.pythonhosted.org")
    ],
    transfer_limits=SandboxWorkspaceTransferLimits(max_total_bytes=256 * 1024 * 1024),
)
```

Provider timeouts belong to the adapter. On `LambdaMicroVMEgressAdapter`,
`request_timeout_s` (default 120 s) bounds each call to the MicroVM's sidecar,
including each stdin chunk written while the workspace is copied in;
`ready_timeout_s` (default 180 s) is how long a new or resumed MicroVM has to
answer; and `lifecycle_timeout_s` (default 120 s) is how long a suspend or
terminate waits for the control plane to report it done. Each can also be set in
`runner_options`, but not in both places.

The factory is a preset over `VirtualEgressEnvironmentFactory`, `SyncBinding`
and `RunnerWorkspace`, and each stays usable on its own. Tools are admitted
through the adapter's live executable evidence, so a tool whose executables are
missing from the image is refused before the model sees it. Commands and checks
run in the runner's default working directory, which is where the source is
copied. One source workspace belongs to one active session at a time.

#### Network access

All sandbox traffic goes through the adapter's egress proxy, which terminates
TLS and, with `event_emitter` wired, records an `egress.request.authorized` or
`egress.request.denied` event for every request. Pick one explicit mode; there
is no default and no network-free mode:

- **Allowlist**, shown above: `approved_destinations` (credentialless) and
  `credentials` (virtual credentials) name the hosts the work may reach, each
  under its policy. Everything else is denied.
- **Open internet**: name an `OpenInternetEgressPolicy` with
  `open_internet_policy`. Any public HTTPS host is reachable, with every method
  and the sandbox's own headers and body forwarded unchanged, so package
  installs from public registries and `git clone`/`fetch` over HTTPS work
  without listing hosts.
- **Public research** (`public_web_policy`): bodyless GET/HEAD to any public
  host with fixed headers; see
  [Virtual egress](virtual-egress.md#credentialless-public-web-research).

```python
from cayu.egress import (
    VIRTUAL_EGRESS_EVENT_TYPES,
    OpenInternetEgressPolicy,
    SandboxCodingEnvironmentFactory,
)

factory = SandboxCodingEnvironmentFactory(
    adapter=adapter,  # the same LambdaMicroVMEgressAdapter as above
    image=microvm_image_arn,
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    policies={"internet": OpenInternetEgressPolicy(name="internet")},
    open_internet_policy="internet",
    event_emitter=app.scoped_event_emitter(event_types=VIRTUAL_EGRESS_EVENT_TYPES),
)
```

Open internet is for sandboxes that hold nothing worth stealing. The factory
refuses it together with credentials, a secret resolver, approved destinations
or any other policy, so the sandbox never receives a credential and the broker
never resolves one. It also requires `event_emitter`, so every request is on
the session's event stream. The proxy still refuses IP literals, ports other than 443,
plain HTTP, and any hostname that resolves to a private, loopback, link-local or
metadata address (each connection is pinned to the checked public address).
Each response is buffered under the broker's response-size limit (256 MiB by
default). Tools must use the proxy and CA the adapter sets (`HTTPS_PROXY`,
`SSL_CERT_FILE`, `REQUESTS_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`); git over SSH and
other non-HTTPS protocols are not available. See
[Virtual egress](virtual-egress.md#credentialless-open-internet-for-isolated-sandboxes).

Not yet available on this factory: toolchain profiles (it has no
network-free mode, which every profile requires; the brokered factory below
takes one), immutable inputs, a guest git baseline (Docker's `git_baseline`),
and a network-free sandbox.

### Coding in a sandbox brokered by Cayu Cloud

On Cayu Cloud an Agent holds no cloud-provider permission. It doesn't call
Lambda MicroVM itself. Cloud allocates the sandbox, runs its egress proxy,
leases it, audits it and destroys it (Cloud's `cayu.cloud.sandbox` v1
contract). `BrokeredSandboxCodingEnvironmentFactory` (in `cayu.sandbox_broker`)
is the sibling of `SandboxCodingEnvironmentFactory` for that setup. It takes
the same workspace options: `source_workspace`, `transfer_limits`, `sync_back`,
`sandbox_excluded_directory_names` and `staging_capacity`. It also keeps the
same protected directories and revision-aware copy-back. In place of Runtime
egress policies it takes one of Cloud's egress modes:

```python
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory, SandboxBrokerClient
from cayu.workspaces import LocalWorkspace

factory = BrokeredSandboxCodingEnvironmentFactory(
    broker=SandboxBrokerClient.from_env(),
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    egress="public_web",  # or "none", or "allowlist" with egress_hosts
)
# Only the hosts the work needs, through Cloud's logging proxy:
factory = BrokeredSandboxCodingEnvironmentFactory(
    broker=SandboxBrokerClient.from_env(),
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    egress="allowlist",
    egress_hosts=["pypi.org", "files.pythonhosted.org"],
)
# Or configure everything from the environment:
factory = BrokeredSandboxCodingEnvironmentFactory.from_env(
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
)
```

What comes back, and what happens when the source changed meanwhile, are `SyncBinding`'s
own options (see "Workspace bindings" below), given to the factory under the same names and
checked when it is built:

| Option | Default | Other values |
|---|---|---|
| `source_conflict_policy` | `"require_revision"`: a source file changed outside the sandbox after copy-in fails finalization, even one the session left alone. | `"overwrite"`: the session's version of a file it changed or deleted wins, whatever the source holds by then. A file that copy-back skips as unchanged keeps the source's change. `"writes_win"`: the session's writes replace what is there, and its deletions give way to someone else's write (see "Workspace bindings" below). A failure partway can leave some files published, with any policy. |
| `copy_back_scope` | `"changed"`: only the files the session changed. When the sandbox's files can't be hashed, at copy-in or at copy-back, every file that may come back does, so with `"overwrite"` the source's own changes to files the session left alone are undone too; `"writes_win"` fails instead. | `"all"`: every file. With `"overwrite"` that also undoes the source's own changes. `"writes_win"` refuses it. |
| `delete_missing` | `True`: a file the session deleted is deleted in the source. | `False`: the source keeps it. |
| `pattern` | `"**/*"`: every file. | Limits copy-in, and copy-back too unless `copy_back_pattern` is set: the sandbox gets only the files it matches, and a file written outside it is lost with the sandbox. With a `toolchain_profile` it must match each of the profile's dependency inputs, and each `package.json` and `.npmrc` of its npm projects. |
| `copy_back_pattern` | `None`: what `pattern` matches. | Selects what comes back on its own, whatever went in. `"reports/**"` gives the sandbox the whole project and brings back only its reports. |

With `reuse`, `"overwrite"` and `"writes_win"` still keep the sandbox for the next session but
copy the whole source in again. A coding-product run needs the defaults, except for
`copy_back_scope`, and a `sync_back` other than `"never"`: its evidence rests on a
revision-checked, published copy of the whole tree. Otherwise it is refused before a sandbox is
asked for. A value other than the default is part of the factory's execution
profile identity.

Whoever makes the broker client closes it. One you pass as `broker` stays yours: close
it with `await client.aclose()`. The one `from_env` makes closes with the factory's
`close_idle_resources()`, which an app's `aclose()` calls for every registered factory;
call it yourself for a factory no app registered. Sessions still running then, or
started later, go on working: the client just keeps no connection between requests.

| Variable | Meaning |
|---|---|
| `CAYU_CLOUD_API_URL` | Cloud API base URL. Must be HTTPS; plain HTTP works only for a loopback host. Cloud sets it. |
| `CAYU_CLOUD_APPLICATION_ID` | The Agent whose `/sandboxes` routes to use. Cloud sets it. |
| `CAYU_CLOUD_SANDBOX_TOKEN` | The Agent's sandbox credential (Cloud sets it), or an Organization API key with the `sandboxes` scope. |
| `CAYU_CLOUD_SANDBOX_EGRESS` | `none` (no outbound network), `public_web` (the open internet through Cloud's logging proxy) or `allowlist` (only the hosts in `CAYU_CLOUD_SANDBOX_EGRESS_HOSTS`, through the same proxy). Required by `from_env`. |
| `CAYU_CLOUD_SANDBOX_EGRESS_HOSTS` | With `allowlist`, and only with it: the hosts the sandbox may reach, separated by commas or spaces, for example `pypi.org,files.pythonhosted.org,*.githubusercontent.com`. |
| `CAYU_CLOUD_SANDBOX_GIT_REPOSITORIES` | Optional: repositories the sandbox's git fetches with the Agent's brokered git credentials, `host/path` separated by commas or spaces, for example `github.com/example/app.git`. Needs `public_web`, or `allowlist` naming each host. |
| `CAYU_CLOUD_SANDBOX_NPM_PACKAGES` | Optional: private npm packages the sandbox installs with the Agent's brokered npm credentials, `host/@scope/name` separated by commas or spaces, for example `npm.pkg.github.com/@example/ui`. Needs the same egress. The `cayu-cloud` coding backend reads it too, for a `repository_locks` profile, and ignores it for an image-bound one. |
| `CAYU_CLOUD_SANDBOX_IMAGE` | Catalog image, default `coding-python`. `SandboxBrokerClient.list_images()` lists what the install offers. |
| `CAYU_CLOUD_SANDBOX_LEASE_SECONDS` | Lease length, 60 to 3600, default 900. |
| `CAYU_CLOUD_SANDBOX_REQUEST_TIMEOUT_SECONDS` | Timeout for one broker request, default 45. A read that waits (`wait_seconds`) gets its wait on top. |

Each sandbox the factory creates names its provenance, which Cloud records on
the sandbox (`provenance` on its record and its `requested` event): the
session it was created for, the managed task whose handler created it when
there is one, and the Release the process runs (`CAYU_RELEASE_ID`, which Cloud
sets and `SandboxBrokerSettings.from_env` reads as `release_id`). That is how
`cayu cloud sandboxes list` traces a sandbox left behind, for example by a
redeploy, to the Release, session and task it came from. A direct
`SandboxBrokerClient.create` names it when asked:
`provenance=SandboxProvenance(session_id=..., task_id=...)` adds the Release
too, and `SandboxProvenance()` names only the Release. Provenance is part of
the request, so a caller whose idempotency key outlives one Release (a key
derived from a task that may be retried after a redeploy) should pass none, or
the replay won't match. Without it the client sends the body older Runtimes
did. An id Cloud wouldn't take is left out rather than failing the create, and
a Cloud that predates provenance gets the create without it.

Every install's catalog has `coding-python` (Python with `uv`, `git` and
ripgrep); an install may also offer `coding-agents`, which adds the Claude Code
and Codex CLIs. Catalog images don't contain your project's dependencies.

Like `DockerCodingEnvironmentFactory`, it takes `knowledge_store=` and
`knowledge_access_scope=` and gives both to every session's environment, which
is where `search_knowledge`, `read_knowledge`, `list_knowledge` and
`remember_knowledge` get them. The scope defaults to the one bound to the
store. Without a store those tools fail every call with
`missing_knowledge_store`. The store never enters the sandbox; the knowledge
tools run in the Agent process.

| Egress | What the sandbox reaches | `deny_by_default_network` |
|---|---|---|
| `none` | Nothing: no path out. | Yes, when the record carries the guarantee items behind it. |
| `allowlist` | Port 443 of the listed hosts only, through Cloud's logging proxy, with no credential added. | Yes, when the record carries `egress_deny_by_default` (guarantees version 2). |
| `public_web` | Any public HTTPS host, through Cloud's logging proxy, with no credential added. | Never. |

An allowlist names 1 to 50 DNS hosts, each exact (`pypi.org`) or a wildcard
for every name below one (`*.githubusercontent.com` covers
`objects.githubusercontent.com`, not `githubusercontent.com`). The client
checks them as Cloud does before sending anything: IP addresses, ports,
schemes, paths, single-label names, special-use names (`.internal`, `.local`,
`.invalid` and the like) and `*.` over a single label are refused, and the
request carries them lowercased, deduplicated and sorted
(`{"mode": "allowlist", "hosts": [...]}`). Cloud's proxy refuses any other
host and any IP address, requires the TLS server name to be the host the
tunnel was opened for, refuses encrypted ClientHellos and hosts that resolve
to private addresses. It never decrypts, so it can't stop a listed host that
serves several sites from serving another one, and anything the sandbox sends
to a listed host is up to the hosts you list. List the fewest hosts that work,
exact names where you can. An install that doesn't offer `allowlist` yet
refuses it with `egress_mode_unsupported`.

`setup_commands` run in the fresh sandbox before the workspace is copied in,
so they can't see the project. `workspace_setup_commands` run in `/workspace`
after copy-in and the Git baseline, for example `uv sync --frozen` to install
the project's locked dependencies. That needs egress to the package index:
`egress="allowlist"` naming it (for PyPI, `pypi.org` and
`files.pythonhosted.org`), or `public_web`. Anything they write under `/workspace` is copied back like
any other change, so put environments elsewhere
(`UV_PROJECT_ENVIRONMENT=/tmp/venv`). Each setup command may run for
`setup_command_timeout_s` (default 600 seconds). A failure names the exit
code or the timeout and ends with the last lines of the command's stderr and
stdout, masked like other setup diagnostics.

`DockerCodingEnvironmentFactory` takes the same `workspace_setup_commands`
and `setup_command_timeout_s`, next to its `git_baseline`; its container has
no network, so there they suit Git and file changes rather than installs.

On Cayu Cloud a broker request passes the portal (which waits 35 seconds), API
Gateway (30 seconds) and the broker's own wait for a command or a copy (up to 20
seconds, inside the gateway's bound). The 45-second default outlasts all of them,
so the client gets that hop's answer instead of timing out first. A lost or
retryable answer is retried three times, 0.5, 1 and 2 seconds apart.
Calls that mustn't be replayed blindly, such as starting a command,
are still sent once and recovered by the runner.

Each session creates one sandbox. Its lease starts when the sandbox is ready,
and the factory renews it at a third of the lease length. One renewal call that
fails outright takes up to about three minutes with the default timeout (four
attempts and their pauses), so a lease of five minutes or more rides out one
failed call; the keeper marks the lease lost when it runs out with a renewal
still unanswered, and the runner stops instead of working past it. When a
command is abandoned (cancelled, or its start never confirmed), the runner waits
for a start still in flight, then has 30 seconds to confirm the stop; a cancel
answered later than that is still read once to confirm it. The factory waits up
to 330 seconds for the sandbox (`ready_timeout_s`), since Cloud fails one still
provisioning after five minutes, plus `queue_seconds` when it may queue (see
below).

Files move one way, as staged copies, so the install has to offer them (the
sandbox record's `staged_copies`); a sandbox that offers none is refused at setup
and destroyed. Copy-in checks every member, uploads the tree as one gzip tar (or
plain, when compressing doesn't make it smaller) straight to a signed URL for one
object in the install's storage, and the broker
extracts it after checking its size and SHA-256. The tree is compressed as it is
uploaded, so no compressed copy is kept on the host. A tree whose upload is larger than
`staged_copies.max_bytes` fails before anything is uploaded, naming that limit and
the size it would have sent. The files a session changed come back uncompressed.
Copy-back reads the changed files by name, up to 1,000 to a copy, and halves a
batch that is larger than one staged copy carries. The storage URL gets only the
archive and the headers the broker signed, never the sandbox credential, and
nothing in the sandbox sees it. An unchanged tree makes the same archive byte for
byte, so a broker that kept the last one can skip the upload.

Without `transfer_limits`, the largest file follows each sandbox: what one staged
copy carries (its `max_bytes` less 64 KiB of tar framing). With an explicit
`transfer_limits.max_file_bytes`, a sandbox whose staged copies can't carry a file
that large is refused at setup. A file that outgrew the sandbox's staged copies
fails copy-back naming that limit, not `max_file_bytes`.

A copy the broker ends with `copy_transient` changed nothing that a second one
wouldn't write again, so it is started again under a new id until the copy's own
deadline (ten minutes plus a second per MiB). A sandbox runs a few copies at a
time; one that finds no free slot waits for it up to two minutes, as a command
does. The tree goes up straight from the
binding's staged archive, which `staging_capacity` already accounts for, so no
second host copy is made; only a caller of
`BrokeredSandboxWorkspace.write_tar_stream` whose source can't seek gets its
archive spooled to a host temporary file first. While a staged copy is handed
in and runs, a broker outage is retried until that same deadline, as for
commands; a copy in still unconfirmed then closes the runner for good, and so
does one whose start was sent and never answered. File tools and commands run as broker
commands.

A sandbox can also fetch private repositories itself without holding their
token, where the Cayu Cloud install brokers git credentials. Bind the Agent's
token (one of its Cloud secrets, such as `GITHUB_TOKEN`) to the repositories
in Cloud (`PUT /v1/applications/{id}/sandbox-git-credentials/{host}`, see
Cloud's sandbox broker contract), then pass
`git_repositories=["github.com/<owner>/<name>.git"]` with
`egress="allowlist", egress_hosts=["github.com"]` (or set
`CAYU_CLOUD_SANDBOX_GIT_REPOSITORIES`). `git clone` and `git fetch` of those
URLs then work in the sandbox: Cloud's broker adds the credential to those
fetches on the way to the host, and refuses pushes, other repositories and
other requests there. Name each repository the way its clone URL spells it;
the path is compared exactly, case and `.git` included. The sandbox record's
`git` reports them, and they are part of the factory's and the runner's
identity. A Cloud that doesn't broker git credentials refuses the create with
`git_credentials_unsupported`, and a repository no binding covers with
`git_repositories_unbound`.

Private npm packages work the same way, where the install brokers npm packages.
Bind the token to the packages (`PUT
/v1/applications/{id}/sandbox-git-credentials/npm.pkg.github.com` with
`{"secret": "NPM_READ_TOKEN", "packages": ["@example/ui"]}`), then pass
`npm_packages=["npm.pkg.github.com/@example/ui"]` (or set
`CAYU_CLOUD_SANDBOX_NPM_PACKAGES`) and allow the registry's host and the one it
serves files from: `npm.pkg.github.com` and `pkg-npm.githubusercontent.com` for
GitHub Packages. `npm ci` then works in the sandbox with no token there: Cloud
adds it to reads of those packages, and refuses publishes, every other package
and every other request to that registry. So don't name a package of a registry
the sandbox also needs public packages from, such as `registry.npmjs.org`,
without naming those too. The project's `.npmrc` stays as it is. A token it refers
to, as `${NODE_AUTH_TOKEN}`, can stay unset. The record's `npm` reports the
packages, and they are part of both identities. A package no binding covers is
refused with `npm_packages_unbound`, and a Cloud that doesn't broker npm packages
refuses the create with `npm_packages_unsupported`, or as an unknown field `npm`
if it predates them.

The parts work on their own too. An Agent that clones a private repository
itself can hand the sandbox the checkout, `.git` included, without the
repository credential: `BrokeredSandboxRunner.copy_in(source, path="repo")` (or
`SandboxBrokerClient.copy_in`) moves a tar of any size the install allows, given
as `bytes` or a binary stream, plain or gzip-compressed, and
`copy_out(sink, paths=[...])` reads one back
and checks its digest. A stream that can't seek needs its `size` and `sha256`
too, and is sent only once. `max_bytes` refuses a larger copy out; without it the
sandbox's own limit applies. A failed copy raises
`SandboxCopyFailedError` with the broker's error code, and its message adds the broker's
own words for where and why it failed. The sandbox is destroyed when the session's
binding finalizes, or when setup fails. If copy-back fails, the factory keeps
the sandbox for a retry but stops renewing it. The same happens when a final
workspace observation or a mutating tool call never settles, since copy-back
can't run until it does. While the sandbox lives, the source workspace stays
reserved for that retry, so another session on it is refused. Once Cloud
reports the sandbox destroyed (normally when its lease lapses), the retry can
never succeed: the reservation and the environment's mutation fence are
released, a warning names the session and the reason, and whatever the
sandbox never published is lost. If the Agent process dies,
nothing renews the lease, and Cloud destroys the sandbox once the lease lapses.
Each turn of a session gets a new sandbox, copied in from the source
workspace. Completion recovery after a crash is refused, because it would run
against an empty replacement and copy that emptiness back as deletions. The
source keeps its last published state.

Like Docker's coding factory, the sandbox commits each copy-in to an ephemeral
local Git repository (`git_baseline=True`, the default), with Docker's inert
configuration: no hooks, filters, pager, credentials, signing or transport.
So `git_changes` and the guest's own `git` see what the turn changed since its
sandbox was filled. `.git` is protected, so the repository never reaches the
source; `BrokeredSandboxCodingBinding` used on its own refuses, before copying
anything, a source or target that doesn't exclude `.git` or a target on another
runner, and makes the repository in its target's directory. The baseline reads
back no output that grows with the workspace, so the broker's 2 MiB cap on a
command's output doesn't limit the tree. `git add` and `git commit` get a
minute plus a quarter second per MiB and ten seconds per thousand files copied
in, at most 30 minutes each, so a large staged tree has time to commit. The
image needs `git` (`coding-python` has it); a sandbox whose baseline fails isn't
bound. `git_baseline=False` drops
the baseline, for an image without `git`.

Each command starts under a fresh command id and is polled until it finishes:

- Its timeout is bounded only by the sandbox's remaining lifetime (eight hours
  from ready). A command with no timeout runs until a minute before the end of
  that lifetime by the Agent's clock, because the broker checks the timeout
  against its own clock. If the broker still refuses a timeout past the
  remaining lifetime it names, the runner asks once more with that number.
- If the connection drops while a command starts or runs, the runner replays
  the same id, and the broker never runs it twice.
- If the caller cancels a command, the runner cancels it in the sandbox and
  waits for the broker to confirm it stopped. Only when that confirmation
  never comes does the runner close its exec path for good.
- A sandbox runs a limited number of commands at once (`max_running_commands`
  on its record). When the broker answers that it is busy, the runner's starts
  line up in order and only the first one asks again. It waits as long as a
  command of this runner is running, because that one gives its place back.
  When only interactive processes or another process's commands hold the
  places, a start fails with `SandboxBusyError` after two minutes.
- Output is captured up to 2 MiB per stream. The broker measures that limit
  on the JSON it returns, where a control character takes six bytes, so the
  runner asks for up to six times the caller's limit and cuts the result back
  to the raw bytes the caller asked for.
- stdin over 1 MiB, any argv argument over 131,071 bytes (Linux's per-argument
  limit), argv over 256 KiB in all, and env over 1,000 variables, 256 KiB in
  all or 131,071 bytes for one `NAME=value` are refused before anything is
  sent. Like the broker, the client counts each variable as the UTF-8 bytes of
  `NAME=value`.
- `RunnerWorkspace.write_bytes` isn't held to that stdin limit: it sends a larger
  file in several commands and makes it visible once, when all of it has arrived.

A broker answer without a contract code (from authentication, a proxy or the
ingress) is retried only for 408, 429 and 5xx. Any other 4xx, such as a 401
for a revoked credential, is final.

Each sandbox holds a place under the Agent's limit, its Organization's and,
where the install sets one, the install's. A create over any of them is
refused with `SandboxQuotaExceededError`, whose `scope` names the limit. To
see what is free before asking, call `await broker.capacity()` on the client
(the factory's `broker`, or `BrokeredSandboxRunner.broker`). It returns a
frozen `SandboxCapacity`: `agent`, `organization` and `install` (`None` when
the install sets no install-wide limit) each report `limit`, `in_use`,
`queued` and `available`; the top-level `available` is the fewest free places
under any of them and `limited_by` names that limit; `queue` says how many
more creates the Agent may queue and the longest wait. A hosting Agent passes
`organization="org_…"` for an Organization it works for. It is a snapshot,
not a reservation, so a create can still be refused. The client refuses an
answer that doesn't hold together (a missing field, a count that isn't a
non-negative integer, an `available` that isn't the tightest limit's) with
`SandboxBrokerError`, and maps errors and retries as for every other call.

`create(..., queue_seconds=600)` (up to `MAX_QUEUE_SECONDS`, 3,600) asks Cloud
to queue a create over a limit for up to that long instead of refusing it. The
record comes back `provisioning` with `queued_until` set; wait for it with
`wait_until_ready` and a timeout of `queue_seconds` plus 330. While it waits,
`await broker.queue_position(sandbox_id)` says where it stands: a
`SandboxQueuedRequest` whose `waiting_for` names the limit that holds it back
and whose `position` is how many places have to free up under that limit, if
nothing else changes, before it is admitted (1 is the next). It returns `None`
once the sandbox isn't waiting. Cloud admits queued creates by fair share, so
the position is an estimate and can move back as well as forward. It is `None`
whenever Cloud can't work it out exactly (another limit would hold the create
back too, other creates could take the free places first, the queue is too long
to work through in one read, or another Agent's creates are being admitted),
and a position Cloud reports is always worked out in full. `waiting_for` and
`position` are both `None` only when a free place is certainly the create's, so
the next admission pass takes it. `capacity().queue.requests`
lists every queued create of the Agent the same way (`None` from a Cloud that
doesn't report positions, where `queue_position` raises `SandboxBrokerError`).

The factory takes the same option. With
`BrokeredSandboxCodingEnvironmentFactory(..., queue_seconds=600)` a session
whose create finds a limit full waits in Cloud's queue for up to ten minutes
instead of failing at once. The default, 0, keeps the old behavior: such a
create is refused. `ready_timeout_s` still bounds provisioning once Cloud
admits the sandbox, so the factory waits `queue_seconds + ready_timeout_s` in
all (930 seconds here with the default 330). A sandbox still queued when its
`queue_seconds` run out fails with `capacity_unavailable`, and the factory
destroys anything a failed wait leaves. `BrokeredCodingBackendOptions` takes
`queue_seconds` too, for the `cayu-cloud` coding backend.

`create(..., keep_free=1)` (up to `MAX_KEEP_FREE`, 100) asks Cloud to admit
the create only if at least that many places stay free beside it under every
limit, for work the caller keeps them for (a scorer beside its builders, say).
Cloud decides it atomically with every other create, so two processes of one
Agent can't both take the last place, which reading `capacity()` first can't
promise. Otherwise the create raises `SandboxPlacesKeptFreeError` and nothing
is created: its `keep_free` echoes the request, `available` is the fewest
places free under any limit before the create and `limited_by` names that
limit. Ask again once a sandbox ends. A create over a limit still raises
`SandboxQuotaExceededError`. It can't be combined with `queue_seconds` (the
client refuses that with `ValueError`), and like `queue_seconds` it is part of
the request: a replay under the same key needs the same value, and returns its
sandbox whatever is free now. It is sent only when not 0, so other creates
send the body older Runtimes did. A Cloud that predates it refuses the create
with `SandboxKeepFreeUnsupportedError` (a `SandboxBrokerRefusedError`, nothing
created); the client doesn't drop the field and send it again, since that
would give up the places it keeps, so a caller that can do without them
creates again with `keep_free=0`.
`BrokeredSandboxCodingEnvironmentFactory(..., keep_free=1)` asks it for each
session's create.

`create(..., memory_mib=8192)` asks Cloud for a sandbox that may use that much
memory in all, in MiB, for work such as building a whole project. Without it
the sandbox gets Cloud's default. It needs a Cayu Cloud that supports sandbox
memory: `capacity().max_memory_mib` is the most a create may ask for there, and
the record's `memory_mib` is what the sandbox has (both `None` from a Cloud that
doesn't report them). Asking for more raises `SandboxMemoryTooLargeError`, with
the `memory_mib` asked for and the `max_memory_mib`, and nothing is created.
The client itself refuses only a value that isn't a positive integer
(`ValueError`); less than Cloud's least is a `SandboxBrokerRefusedError` with
code `sandbox_invalid`. It is part of the request, so a replay under the same
key needs the same value, and it is sent only when given. A Cloud that predates
it refuses the create with `SandboxMemoryUnsupportedError` (nothing created);
the client doesn't drop the field and send it again, since the sandbox would
have less memory than was asked for.
`BrokeredSandboxCodingEnvironmentFactory(..., memory_mib=8192)`,
`open_brokered_sandbox(..., memory_mib=8192)` and
`BrokeredCodingBackendOptions(memory_mib=8192)` take it too. In a factory it is
part of the environment's identity when given, and a shared `reuse_pool` hands
a kept sandbox only to factories that ask for the same memory.

While a session's sandbox waits in the queue, and its environment has a
`lifecycle_policy` (see [bounded lifecycle progress](#bounded-lifecycle-progress)),
the factory reports where it stands as `environment.lifecycle.progress` events:
`advanced` observations of the phase the runtime runs the create under
(`factory_provisioning`, or `factory_reconnect` for a follow-up turn's fresh
sandbox) whose `queued_count` is the queue position (0 when the next admission pass takes it,
left out when Cloud can't work it out or doesn't report positions). A report
goes out when the position changes and at least once a minute otherwise, the
queue is read every 10 seconds, and these reports use at most half of the
policy's `max_progress_events`. So a session that keeps reporting is queued,
and one that goes quiet in that phase is stuck. The limit it waits
for (`waiting_for`) goes to the `cayu.sandbox_broker.queue` log, since progress
events carry only counts. The policy's deadlines still apply: each of those
phases allows 900 seconds unless the policy says otherwise, and a queue report past it ends the session with
`EnvironmentLifecycleDeadlineExceeded` and destroys the sandbox. Give both
phases at least `queue_seconds + ready_timeout_s` plus the setup commands' time
when sessions may queue longer. Without a lifecycle policy the factory still
waits but reports nothing and doesn't read the queue.

By default every session, and every turn of a session, gets a new sandbox.
`BrokeredSandboxCodingEnvironmentFactory(..., reuse=BrokeredSandboxReuse())`
keeps a sandbox instead once its session finalizes successfully: it waits with
its lease still renewed, and the factory's next session or turn of the same
Agent and environment, with the same execution requirements, takes it rather
than allocating one and running `setup_commands` again (environments report
`sandbox_reused` in their factory metadata, and the `sandbox_reuse` step in
place of `sandbox_allocation`). The next session resets `/workspace` to the
source: it binds with `copy_in_scope="changed"`, and its clean (`sandbox_reset`)
is one command that removes everything but the files the sandbox already holds
as the source does, protected and excluded directories included. A kept file
stays only as a regular file with one link, with the permissions copy-in gives
it. Copy-in then sends only the rest, so a session sees only the source, never
what an earlier session wrote there, and a source whose last session's changes
were copied back sends almost nothing. When the kept paths don't fit in one
command's 1 MiB of stdin, the workspace is emptied and everything is copied.
Everything outside `/workspace` stays, which is the point for what
`setup_commands` installed, but also keeps anything a session wrote elsewhere,
and a process a session left running in the background, which can still write
into the workspace after the reset. Reuse suits trusted sessions of one Agent
that may see each other's leftovers, and isn't a boundary between them: a
session whose execution requirements say `code_trust="untrusted"` or
`cleanup="confirmed"` always gets a fresh sandbox and leaves none behind. A
sandbox serves one session at a time, so concurrent sessions each get their own.
At most `max_idle` (default 1) wait at once, one unused for `idle_seconds`
(default 600) is destroyed, and one with less than `min_lifetime_seconds`
(default 1800, at least 300) left before the broker's maximum lifetime isn't
kept. A failed setup or finalization still destroys the sandbox, a waiting one
that is no longer `ready` is replaced, and with a toolchain profile a reused
sandbox is admitted again. `release_idle_resources()` destroys the waiting
sandboxes, and `close_idle_resources()` (which
`CayuApp.close_idle_environment_resources` calls at shutdown) also stops keeping
new ones. `BrokeredCodingBackendOptions` takes `reuse` too.

Each factory keeps its own waiting sandboxes, for its own environments. To
share them, give several factories one `reuse_pool=BrokeredSandboxPool()`
(with `reuse` set): a sandbox one of them kept then serves the next session of
the same Agent and execution requirements on any of them whose sandboxes are
built alike, meaning the same broker and broker credential, image, egress, git repositories, lease,
`setup_commands` and toolchain profile, whatever its environment name or
source workspace. That suits an Agent that registers a new environment over a
new source directory for each session of one workspace slot, since a
factory's own pool never matches a new environment. The reset still makes
`/workspace` the new session's source, `max_idle` counts across the pool, a
kept sandbox keeps the labels it was allocated with, and
`release_idle_resources()` on any of the factories destroys every sandbox
waiting in the pool. `with_source_workspace` keeps the factory's shared pool.

A shared pool still keeps each Agent's sandboxes for that Agent.
`BrokeredSandboxPool(share_across_agents=True)` lets a kept sandbox serve the
next session of any Agent with the same execution requirements on a factory of
the pool whose sandboxes are built alike. That suits one application whose
Agents take turns on one workspace slot, such as a hunter, then a verifier,
then a fixer, where a per-Agent pool would reuse a sandbox only between two
sessions of the same role. Sandboxes built alike share their broker,
application and broker credential, so a sandbox never passes from one
application to another, and everything above still holds: the reset of
`/workspace`, the requirements match, loop affinity, `max_idle`,
`idle_seconds` and `min_lifetime_seconds`. What it changes is who sees the
leftovers: whatever one Agent's session left outside `/workspace`, such as
files under `/tmp`, packages it installed or a background process, is there
for the next Agent's session. Share across Agents only within one trusted
application whose Agents may see each other's leftovers.

On its own,
`BrokeredSandboxRunner.detach()` closes a runner without destroying its sandbox
and returns the lease keeper, for a new runner over the same sandbox, and
`BrokeredSandboxCodingBinding(release_sandbox=...)` takes the runner in place of
destroying it once finalization succeeds, and its `reset_sandbox_workspace=True`
is the one-command clean above.

Final admission uses the sandbox record's versioned `guarantees`. A capability
such as `untrusted_code_isolation`, `real_credential_non_possession`,
`guest_privilege_containment` or `deny_by_default_network` is available only
when the guarantee item behind it is present. `host_filesystem_isolation` is
backed by `own_kernel` (guarantees version 3, carried by virtual machine and
gVisor sandboxes, whose commands never run on the host's kernel) or by
`untrusted_code_isolation`, which only a virtual machine carries; so a gVisor
sandbox admits a trusted coding agent that needs `host_filesystem="isolated"`
but never `ExecutionRequirements.untrusted()`. A version 3 record also names its
`boundary` (`virtual_machine` or `user_space_kernel`), which admission doesn't
read. From guarantees version 2,
`deny_by_default_network` needs the `egress_deny_by_default` item, which Cloud
sets on `none` and `allowlist` sandboxes; a version 1 record backs it only for
`egress="none"`, so an allowlist on an older Cloud fails closed. `public_web`
never backs it, whatever the record says: it reaches the open internet through
a proxy that logs but denies nothing. So a workload built with
`ExecutionRequirements.untrusted()` (`network_access="deny_by_default"`) is
admitted on a `none` or `allowlist` sandbox that carries every item, and never
on `public_web`. `network_access="brokered_egress"` needs Runtime's own
egress broker in the network path, which none of this factory's egress modes
has (an allowlist is enforced by Cloud's proxy instead). A Cloud sandbox with
`agent_broker` egress has it: `CloudAgentBrokerEgressAdapter` with
`VirtualEgressEnvironmentFactory` runs the broker in the Agent's process behind
Cloud's sandbox proxy and claims `brokered_egress` from its own evidence (see
"Cayu Cloud sandboxes with agent broker egress" in
[virtual-egress.md](virtual-egress.md)).
Required executables are probed live in the sandbox.

When the Cloud broker serving a sandbox restarts, another broker takes the
sandbox over and it stays `ready`. Calls made meanwhile get a retryable 503
`sandbox_handover` (`SandboxHandoverError`, which says nothing was done); the
client waits out the pause it names, for up to two and a half minutes, and a
command start asks again under the same id. Taking a sandbox over stops every
command the earlier broker started: such a command ends `failed` with
`interrupted: "broker_handover"`, and the runner returns it as cancelled, with
stderr saying it may have run, and keeps going. Only a sandbox that isn't
`ready` any more (409 `sandbox_not_ready`, for example destroyed with
`worker_lost` when no broker took it over in time) loses the runner for good;
a command the broker never started there reads `interrupted: "never_started"`.

Each part also works alone:

- `SandboxBrokerClient` is the wire client. `list_sandboxes(session=..., task=...,
  labels={...}, since=...)` returns only the sandboxes that match all of them, and
  raises against a Cayu Cloud that doesn't filter;
- `SandboxLeaseKeeper` renews one lease;
- `report_sandbox_queue_position(broker, sandbox_id)` reports a queued
  sandbox's position through the current lifecycle reporter until it leaves
  the queue; run it beside `wait_until_ready` and cancel it when that returns;
- `BrokeredSandboxRunner.exec(command, timeout_s=..., command_id="build-1")` names a
  command, so that a task handler whose worker was replaced finds it again: the same
  call from a new runner over the same sandbox waits for the first run and returns its
  result. A named command goes on when its caller is cancelled;
- `BrokeredSandboxRunner.copy_out(sink, paths=[...])` downloads a finished copy again
  when a download fails, for as long as Cloud keeps it, without copying the tree again;
- `BrokeredSandboxRunner` is a `Runner` over one sandbox and destroys it when
  closed. Where the broker runs interactive commands (the sandbox record's
  `interactive_commands`), its `interactive_process_capability()` opens them
  through the broker, each stopped with its whole process tree, so
  `runner_agent_launch` can run Claude Code or Codex in the sandbox. That needs
  a Cayu Cloud whose broker supports interactive commands; against one that
  doesn't, the capability is `None` and the launch is refused before anything
  starts. Port forwarding isn't available in brokered sandboxes
  (`port_forward_capability()` is `None`), so `runner_port_forward` can't reach
  a gateway on the Agent's host from one;
- `BrokeredSandboxWorkspace` is a `RunnerWorkspace` whose bulk copies use the
  sandbox's staged copies.

None of them imports a provider SDK or reads a cloud credential.

#### Toolchain profiles in a brokered sandbox

`toolchain_profile=` binds every sandbox to one neutral
`CodingToolchainProfile` (see
[Docker coding toolchains](docker-coding-toolchains.md#one-profile-on-docker-and-cayu-cloud)),
so `run_check` and `run_command` built from that same profile work in the
sandbox as they do on Docker:

```python
factory = BrokeredSandboxCodingEnvironmentFactory(
    broker=SandboxBrokerClient.from_env(),
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    egress="none",
    image="release",
    toolchain_profile=profile,  # a CodingToolchainProfile
)
```

A profile with `dependency_mode="repository_locks"`, which
`inspect_coding_repository(clone)` makes for a clone of any repository, needs
`egress="allowlist"` with `egress_hosts=profile.registry_hosts` instead. The
session then installs the clone's locked dependencies after copy-in, and the
command tools install again when a lock changed; see
[A clone of any repository](coding-product.md#a-clone-of-any-repository). The
`cayu-cloud` backend sets that egress by itself, and takes `npm_packages` in its
`BrokeredCodingBackendOptions` for locks that name private npm packages. The rest
of this section is about the default, an image-bound profile.

An image-bound profile prohibits the network and installing packages at run time, so the
factory requires `egress="none"` (an allowlist is still network) and refuses `setup_commands` and
`workspace_setup_commands`. It refuses a `DockerCodingToolchainProfile`; pass
`profile.coding_toolchain()`. Before allocating, it checks the profile's
dependency inputs in the source workspace. After allocating, and before
anything is copied in, it:

- requires the sandbox image to report the profile's
  `trusted_build_context_sha256`, when the profile sets one (the sandbox
  record's `image_identity`; older brokers report none, and such a profile is
  then refused with `toolchain_image_unverified`);
- checks that the read-only support paths exist (it can't prove they are
  read-only, so it doesn't claim it);
- runs the profile's admission probes and probes its executables live.

The runner's evidence then carries the profile's fingerprint, which the
command tools require. Binding by build inputs rather than image digest lets
one profile describe the image built locally and the one Cloud builds from the
same `Dockerfile.coding`. Until the install builds that image for the Agent,
a catalog image without the project's dependencies fails
admission with a code naming what is missing.

Pass `artifact_store=store`, and register the factory with the same store, to
keep what doesn't fit a tool result: the whole output of a check or command that
was cut, a patch's full manifest, large workspace receipts. The tools write it in
the Agent process; the sandbox never holds the store or its credentials.
`register_coding_environment(..., artifact_store=store)` does both. A coding
product needs it to count a check with a cut output as passed.

### Hold a brokered sandbox yourself

`open_brokered_sandbox` gives code outside a session one sandbox of its own: it creates
the sandbox, waits until it is ready, keeps its lease, and destroys it when the block
ends, also when the wait fails or the block raises. A sandbox over a limit is refused
with the client's own errors, unless `queue_seconds` lets it wait.

To let runs work in it, register an environment over its runner and remove it after the
last run. Every run that names it shares the sandbox and its files, and none of them
closes it.

```python
from cayu import Message, RunRequest, run_to_completion
from cayu.environments import Environment, EnvironmentSpec
from cayu.sandbox_broker import SandboxBrokerClient, open_brokered_sandbox
from cayu.workspaces import RunnerWorkspace


async def review(app, name: str) -> None:
    async with (
        SandboxBrokerClient.from_env() as client,
        open_brokered_sandbox(client, egress_mode="none") as runner,
    ):
        app.register_environment(
            Environment(EnvironmentSpec(name=name), workspace=RunnerWorkspace(runner), runner=runner)
        )
        for question in ("What does it do?", "What is missing?"):
            request = RunRequest(
                agent_name="reviewer",
                environment_name=name,
                messages=[Message.text("user", question)],
            )
            outcome = await run_to_completion(app, request)
            if outcome.status == "interrupted":  # for example, it waits for an approval
                await app.close_session(outcome.session_id, reason="The sandbox goes away.")
        await app.unregister_environment(name)
```

`name` is one no other environment of the application has. `unregister_environment`
refuses while a session could still run in it, and the sandbox ends with the block, so
the example closes a session that stopped before its end.

### Choosing a coding backend

`cayu.environments.coding_backends` picks where one toolchain profile runs,
so the same app uses Docker on a laptop and Cayu Cloud's broker when deployed,
with the same agents, tools and prompts:

```python
from cayu.environments import (
    DockerCodingBackendOptions,
    register_coding_environment,
    select_coding_backend,
)

backend = select_coding_backend(
    toolchain_profile=profile,
    options={
        "docker": DockerCodingBackendOptions(image_identity=image, platform_architecture="arm64"),
    },
)
register_coding_environment(
    app, name="coding", backend=backend, source_workspace=workspace, default=True
)
agent_requirements = backend.execution_requirements(real_secret_visibility="non_possession")
```

Selection, in order:

1. `required=` or `CAYU_CODING_BACKEND` names the backend a deployment
   requires. It must be registered and usable, so a missing Cloud credential
   fails at startup instead of falling back to Docker.
2. Otherwise `cayu-cloud` when `CAYU_CLOUD_API_URL`,
   `CAYU_CLOUD_APPLICATION_ID` and `CAYU_CLOUD_SANDBOX_TOKEN` are all set,
   `docker` otherwise. A sandbox token without the other two is an error
   naming what's missing; the API URL and application id alone are not, since
   Cloud's agent registry and the `cayu cloud` CLI use them too.
3. Any other backend is selected by name only.

Each backend supplies the execution requirements its agents need: Docker's
evidence is `live_verified`, the broker's capability claims are `available`.
So agents should take their `ExecutionRequirements` from
`backend.execution_requirements(...)` rather than hard-coding Docker's bar.
`options` are keyed by backend name: `DockerCodingBackendOptions` (image
identity, architecture, restrictions, transfer limits, `cancel_timeout_s`) and
`BrokeredCodingBackendOptions` (image, lease, transfer limits; built from the
`CAYU_CLOUD_*` variables when omitted). The broker client a
`BrokeredCodingBackendOptions(broker=...)` passes in stays open for its owner
to close. Without one the backend makes a client, shares it between the
workspaces it serves, and closes it once all their factories have closed their
idle resources, which `app.aclose()` does for the factories registered with the
app; a factory dropped without closing doesn't keep it open. Brokered
sandboxes always run with `egress="none"`, since the toolchain profile
prohibits the network; the backend refuses `CAYU_CLOUD_SANDBOX_EGRESS` set to
anything else and `CAYU_CLOUD_SANDBOX_EGRESS_HOSTS`.

`register_coding_environment` can be called once per workspace, for example
for each clone a parallel worker edits; `RunRequest.environment_name` then
picks the workspace.

A session binds its source workspace for its whole run, so two sessions of
one coding environment can't run at once: the second fails with "SyncBinding
source workspace ... is already bound by an active session".
That holds across processes too ([one session per synced
workspace](#one-session-per-synced-workspace)).
`EnvironmentFactory.source_workspace` names that shared source (it is `None`
for factories whose sessions don't share one), and
`factory.with_source_workspace(other)` returns a factory with the same
configuration and `execution_profile_identity` over another `LocalWorkspace`
that excludes the same paths. `DockerCodingEnvironmentFactory` (without warm
spares) and `BrokeredSandboxCodingEnvironmentFactory` implement it; the default,
and a subclass that doesn't override it, returns `None`. The eval runner uses it
to give each trial of a case with a
[workspace fixture](evals.md#workspace-fixtures) its own checkout.

`workspace_repository="name"` on `DockerCodingEnvironmentFactory` or
`BrokeredSandboxCodingEnvironmentFactory` says that `source_workspace` is a Git
checkout of the workspace source registered as `name`
(`CayuApp.register_workspace_source`). Each session then records the commit at
the checkout's HEAD when it binds, and whether the checkout had uncommitted
changes, so `cayu eval add-session` can start a case from that commit
([a session's workspace as a fixture](evals.md#a-sessions-workspace-as-a-fixture)).
It is evidence, not configuration: it stays out of the execution profile, and a
factory re-sourced with `with_source_workspace` doesn't carry it.

A tool call gets its knowledge store and access scope from the environment it
runs in, not from the app. A coding workspace has no knowledge unless you give
it some, because the app's scope often spans every tenant and a workspace
usually serves one. Pass `knowledge_store=` (and `knowledge_access_scope=`
for a scope narrower than the one bound to the store) to choose what one
workspace sees. `inherit_app_knowledge=True` uses the app's `knowledge_store`
with exactly its `knowledge_access_scope`; use it when that scope is what
every agent in the workspace should see. A scope without a store is refused,
and so is a store together with `inherit_app_knowledge=True`.
`CodingBackend.factory_for(...)`, `DockerCodingEnvironmentFactory` and
`BrokeredSandboxCodingEnvironmentFactory` take the same two parameters and
never look at the app; without them their environments have no knowledge. A
backend you register passes them through: its builder gets them only when a
store is given, and a factory that reports `configured_knowledge_store` must
report that store.

```python
register_coding_environment(
    app,
    name="docs-worker",
    backend=backend,
    source_workspace=docs_checkout,
    knowledge_store=app.knowledge_store,
    knowledge_access_scope=KnowledgeAccessScope.for_namespace("project:docs"),
)
```

`cayu check` reports `TOOL_KNOWLEDGE_STORE_UNAVAILABLE`, and `register_agent`
logs a warning, when an agent has a knowledge tool but its default environment
has no knowledge store. `named_checks_from_toolchain(profile)` and
`ExactNamedCheckCommandPolicy(checks)` build `RunCheckTool`'s checks and its
defense-in-depth policy from the profile.

`CodingBackendRegistry` holds the builders. `default_coding_backends()` returns
a new registry with `docker` and `cayu-cloud`; another provider registers its
own builder on that registry and passes `registry=` to `select_coding_backend`.
No registry is global. The individual factories stay public, so an app that
always runs on one backend can construct it directly.

A session started on one backend isn't resumed on another: the factories have
different execution-profile identities, so the runtime refuses the resume.

### One session per synced workspace

`SyncBinding` clears its target and copies files back over its source, so only
one session may have either of them at a time. When a session binds, the session
store records its claim on both, and every process that uses the store respects
it. A folder inside a claimed one is claimed as well. A bind that meets another
session's claim raises `WorkspaceInUse` (from `cayu.environments`, a
`ValueError`) before it changes any file, and that session's run fails.

What was already open doesn't get that far. Before a turn goes on from an ended
one, Cayu asks whether another session has the workspace. If so, the same
`WorkspaceInUse` is raised, the session doesn't change, and a pending approval,
question or wake stays open: send the same call again later. A queued dispatch
returns to its queue, and a due wake gets its next attempt. A stored decision or
a subagent's result waits for the server's next pass. The run still fails for a
new session, for a workspace that is first known when the turn binds it (one that
a factory makes), and for one that a shared sandbox has.

The claim ends when the copy-back is finished or its files are given up. It never
expires. If the worker that held it is lost:

- `app.recover_incomplete_session(...)` saves what can be saved and ends the
  claim. It stays as long as files are still owed.
  `cayu serve` and `cayu worker` look for lost sessions on a schedule. An
  application that runs neither has to call this, or
  `app.reconcile_orphaned_sessions(...)`, itself.
- A session whose worker ran on another host may have files that no other host can
  reach. Its claim then stays until you give them up, as below.
- `app.discard_session_sandbox(...)` gives those files up and ends the claim.
- Deleting the session ends it too.
- A sandbox that a workflow run shares isn't recovered by itself while the run can
  be resumed. If its process is known to be dead, it keeps only its target, where
  its unsaved work is, and the next run may use the source. If the process ran on
  another host, nobody can tell, and both stay claimed until you resume the run or
  call `app.release_shared_allocation(...)`.
- While `app.release_shared_allocation(...)` copies such a sandbox back, its source
  stays claimed, also against the run itself, which may have a new sandbox by then.
  If the process that releases it is lost, that lasts five minutes at most.
  The run can't be deleted meanwhile, since its claims would go with it:
  `delete_session` raises `ValueError`, the HTTP route answers 409, `cayu session
  delete` lists it under `refused`, and storage retention keeps it until a later
  pass. Delete it again when the release is done.
- Resuming a run here while its old worker is alive on another host and in the middle
  of copying files back isn't noticed, so make sure that worker has stopped.

A resume claims the source again, so it is refused while another run has it. If
another run has had the source since the loss, copying the sandbox's files back
could write older files over newer ones. The resume is then refused with
`WorkspaceChangedSinceLoss` before any file changes. To keep the sandbox's work,
release the allocation with `mode="copy_back"`, which copies it over the source.
To give it up, use `mode="discard"`. Then resume the run, which starts a new
sandbox. With `source_conflict_policy="require_revision"` the resume goes on, and
that policy compares the files at the copy-back.

The refused session's history doesn't name the session that has the workspace,
since the two can belong to different people. The application's log does, and so
does `WorkspaceInUse.holder_session_id`.

Only sessions inside one process are kept apart when:

- the session store isn't one of Cayu's own;
- a binding is used directly, without an application;
- a workspace can't be told apart from others, for example on a host without an
  identity (set `CAYU_LOCAL_EXECUTION_NODE_ID` to give it one). The bind goes on,
  and its metadata says why in `unclaimed_workspace`.

A native workspace, which sessions edit in place, is only claimed if its binding asks for it, as
below.

### One writer for a workspace that is edited in place

With `NativeBinding(exclusive_writes=True)`, one session at a time writes to a local folder, across
every process on the same session store:

```python
Environment(
    EnvironmentSpec(name="checkout"),
    workspace=LocalWorkspace(root),
    runner=LocalRunner(root),
    binding=NativeBinding(exclusive_writes=True),
)
```

The first tool call of a turn that may change the workspace claims the folder until the turn ends.
Reading needs no claim, and a turn that waits for a person has none. Another session's call that
may change the folder isn't run. It ends as `tool.call.blocked` with
`blocked_by="workspace_in_use"`, and the model is told why. Sessions of one task share the
workspace: a parent and its subagents write side by side, as without the option. A fork is a task
of its own. A call that a person approved is refused in the same way if another
session is writing just then, and its approval is used up.

A call made without a model turn, with `propose_tool_call` or `run_tool_call_once`, needs the claim
as well. If it is refused, its outcome is `blocked` and stays so for its session id: make the call
again under a new one.

A later turn of a session doesn't share with an earlier one: while a command that the earlier turn
started may still run, for example after its worker was lost, the session's own calls are refused
too. That settles itself as for any other session, once the command has provably ended. A parent
and its subagents do share then, since they write side by side anyway.

An environment without a `LocalWorkspace`, or with a runner that isn't a `LocalRunner`, is refused
when you register it, and one that a factory makes when a turn binds it.

Nothing runs without the claim. A call is also refused, with the reason, if the claim can't be
had: the option needs Linux (on macOS every such call is refused), a `LocalWorkspace`, a `LocalRunner` if there is a runner, and one of
Cayu's own session stores.

A command must have ended before another session may write, and so must everything that it
started. So with the option each command runs under a small supervisor process, which costs about
a tenth of a second per command. **When a command ends, times out or is cancelled, whatever it
left running in the background is ended too**, also a process that left its session. A dev server
must be started some other way.

If the worker is lost, its commands are ended, and the next session that wants the folder gets it.
Cayu needs proof that they have ended. Where there is none, the folder stays claimed until a
person frees it, also if the session itself went on and finished since:

- The container was restarted. This is the usual case: its worker's processes can't be looked up
  any more. The same goes for a restarted machine, and for a worker on another host.
- A command's supervisor was killed, or its notes are gone. They are in
  `$XDG_STATE_HOME/cayu/workspace-writes` (`~/.local/state` if that isn't set).

Make sure that nothing of the lost session still runs, then free it. Cayu doesn't check that: if
something does run, two sessions write to the folder at once, and one can overwrite the other's
work. Freeing doesn't touch the files:

```console
cayu session free-workspace SESSION_ID --reason "The container was restarted."
```

`app.free_session_workspace(session_id, reason=...)` does the same. The refusal in the log names the
session. Until then the session can't be deleted, since its claim would go with it.

The claim covers what Cayu runs. It doesn't stop, or notice, a writer that Cayu doesn't start as a
command of that session:

- a custom tool that doesn't declare `workspace_mutation`, or that starts a process by itself
  instead of with the environment's runner;
- an MCP server;
- work that a command hands to a service, such as the Docker daemon, systemd or cron, or a process
  that gets away from the supervisor on purpose;
- a session on another host that has the same folder over the network: a claim is for one host;
- anything else that uses the folder, such as your editor.

### Per-agent default environment

An agent can name its own default with `register_agent(..., environment_name=...)`.
A new run picks its environment in this order: the request's
`environment_name`, then the agent's registered default, then the application
default. Pass `NO_ENVIRONMENT` to run the agent without any environment even
when the application registers a default, for example a tool-only agent in a
coding app whose default is a Docker sandbox:

```python
from cayu.environments import NO_ENVIRONMENT

app.register_agent(ISSUE_FILER_AGENT, tools=[FileIssueTool()], environment_name=NO_ENVIRONMENT)
app.register_agent(REVIEWER_AGENT, environment_name="review-checkout")
```

A stored session keeps the environment it started with, so resume, recovery
and queued dispatches never re-resolve it, and a fork keeps its source's
environment unless the fork request names one. A subagent child runs in its
parent's environment unless `SubagentSpec.environment_name` names another one;
the child agent's registered default does not override that inheritance, and a
parent that ran without an environment has children that run without one.
`cayu inspect --json` reports an agent's own default as `default_environment`
or `runs_without_environment`, and `cayu check` reports
`AGENT_ENVIRONMENT_NOT_FOUND` when the named environment is not registered.

### Per-child workspaces for subagents

A `SubagentTool` child runs in its parent's environment by default. Set
`SubagentSpec.environment_name` to a registered factory to give every child of
that alias its own allocation, for example one checkout per builder:

```python
app.register_environment_factory(EnvironmentSpec(name="builder-checkout"), LocalNativeFactory(base))

delegate = SubagentTool(
    app,
    agents={
        "builder": SubagentSpec(
            agent_name="builder",
            description="Edits its own copy of the repository.",
            environment_name="builder-checkout",
        )
    },
)
```

The factory's `create(request)` receives the child's `session_id` and the
parent's id in `parent_session_id`, so it can key the copy off the child. The
child environment is part of the spawn fingerprint: recovery reconnects the same
allocation, and a spec whose `environment_name` changed since the spawn fails
with an identity conflict instead of moving the child.

### Sharing one allocation across workflow steps and subagents

Every session normally gets its own allocation from a factory: its own Docker
container, its own brokered sandbox. A workflow whose steps hand work over
through files (a planner's `plan.md` for the solver, a solver's `solution.py`
for a repair step) can ask for one allocation for the whole run instead. The
allocation scope says which sessions share one:

| `allocation_scope` | Sessions that share one allocation |
| --- | --- |
| `session` (default) | None: each session has its own, as before. |
| `parent` | A session and its direct children: the steps of one workflow run, or an agent and its subagents. A subagent of a session that is itself attached (a workflow step's subagent) joins that session's allocation. |
| `causal_budget` | Every session in one causal budget tree, however deep. |

Set it on the registration, or per step through `StepRunOptions`:

```python
from cayu.workflows import StepRunOptions, step

app.register_environment_factory(
    EnvironmentSpec(name="sandbox"), factory, default=True, allocation_scope="parent"
)

# Or leave the registration per session and opt in one step at a time:
shared = StepRunOptions(allocation_scope="parent")
await step(ctx, agent="planner", step_id="plan", prompt=task, run_options=shared)
await step(ctx, agent="solver", step_id="solve", prompt=task, run_options=shared)
yield await ctx.completed()
```

A step's value overrides the registration for that step's session. Only the
application chooses the scope: run, session and subagent metadata can't set
it, so a model can't opt a session into a shared sandbox or out of one.

A workflow `command()` step runs in the same allocation, so the run's test
command sees what the steps wrote and installed. It takes the registered scope,
or its own `allocation_scope=` like a step:

```python
tests = await command(
    ctx, step_id="tests", argv=["python", "solution.py"], allocation_scope="parent"
)
```

The command attaches to the allocation an earlier step created. If it is the
run's first step, it creates the allocation itself, through the same path a
step uses: the same request identity, owner and refusals, with the workflow's
name as `agent_name` and default (trusted) execution requirements. Either way it
only attaches while it runs. Releasing stays with the workflow run, and a
release asked for while a command runs waits for it to finish. Under the
`session` scope a factory-backed command is refused, since no session would own
its allocation. "Command steps" in `docs/runtime-contracts.md` has the details.

How it works:

- The runtime resolves the scope once, before it calls the factory, so every
  factory gets it without changes. The first session of a scope gets the
  allocation from the factory, under a request whose `session_id` is the
  scope's owner (the workflow run id for `parent` steps) plus a `.shared-<hex>`
  suffix: through `create_recoverable` when the factory declares an
  `allocation_scope` (Docker coding does), otherwise through its ordinary
  `create()`. Docker coding and the brokered sandbox key their allocation off
  that `session_id`, so it is one container or one sandbox per scope. The
  owner records that identity durably before the factory is called (see
  "Crashes and resumed runs" below), so a resumed run asks for the same one; a
  retry after a failed create does too, so it adopts or cleans up what the
  failed attempt left. The factory's own binding then copies the source in
  once.
- Every session of the scope, the first one included, attaches to that live
  allocation: its tools run on the same runner and see the same workspace,
  including files the previous step left and anything it installed. A
  session ending only detaches; it never copies back or tears the sandbox
  down.
- The scope's owner releases the allocation through the factory's binding
  (copy-back with the owner's outcome, then disposal). A workflow run
  releases it in `ctx.completed()`, before journaling completion, so the
  steps' work is in the source workspace when the run reports completion;
  `WorkflowBase.execute` releases it with `failed` or `interrupted` when the
  run raises, but only as the attempt it ran: once a newer attempt of the
  same run has started, an older one ending (however it ends) leaves the
  newer one's sandbox alone. `ctx.release_environments()` does it by hand.
  An agent session
  that owns a scope releases it when its run reaches its terminal event. If
  sessions are still attached, the release waits for the last to detach.
  An agent session publishes its success before that release, so a failed
  copy-back couldn't fail it: an environment whose binding must copy work
  back for a completed session to count (the brokered sandbox, or a
  `SyncBinding` that syncs back, as Docker coding's does) shares only under a
  workflow run. An agent-owned scope of one fails the session's setup with an
  error and discards the allocation.
- A failed release (a copy-back conflict, say) raises and keeps the
  allocation for another try. So does a failed discard, including one after a
  creation whose copy-in failed: the allocation stays owned until a discard
  succeeds, and the owner's end or the next close retries it. `close_idle_environment_resources()`, which
  application shutdown calls, releases whatever is left within its
  `timeout_s` and discards an allocation whose release fails. The exception
  is a workflow run's allocation that another process can reconnect to, when
  the session store outlives the process: shutdown leaves it, and its record,
  for the run to resume. A release or discard still running at the timeout isn't
  cancelled; the call returns `False` and a later call waits for that same
  task.
- Later sessions of a scope never reach the factory's `create()`, so no
  session may get authority from the first session's call that its own call
  wouldn't have given it. "What each session gets as its own" below says what
  can still be per session and what refuses to share.
- Each attaching session is still admitted against the live runner's
  evidence with its own execution requirements. The first session's request
  shapes the allocation (its network and image, for example); a later
  session whose requirements the runner can't meet is refused, not given a
  new sandbox.

#### What each session gets as its own

Every session of a scope runs on the shared runner and workspace. What it
doesn't share is what lives in this process, outside the sandbox: its
artifact store, its knowledge store and knowledge scope, and its MCP servers
(an MCP server runs as a host subprocess or is reached over HTTP from the
host, never inside the runner). A factory whose result gives those per
request can share by setting `attaches_session_parts` and implementing
`attach_session_parts(request, shared)`:

```python
from cayu.environments import SharedSessionParts


class TenantFactory(EnvironmentFactory):
    @property
    def attaches_session_parts(self) -> bool:
        return True

    async def attach_session_parts(self, request, shared) -> SharedSessionParts:
        tenant = tenant_for(request)  # whatever create() would use
        return SharedSessionParts(
            artifact_store=artifact_store_for(tenant),
            knowledge_store=knowledge,
            knowledge_access_scope=KnowledgeAccessScope.for_namespace(f"tenant:{tenant}"),
            mcp_servers=mcp_servers_for(tenant),
        )
```

The runtime calls it once for every session that attaches, the one that
created the allocation included, with that session's own request (its
`session_id`, lineage, labels and execution requirements). The session's
environment gets the shared runner and workspace with those parts, and the
parts of the shared result, which `create()` built for the scope's own
`<owner>.shared-<hex>` request, reach no session. The hook must not put
request-dependent authority into the runner or workspace, since every session
uses them, and must not allocate anything that needs releasing. The default
refuses. `VirtualEgressEnvironmentFactory` implements it, so a
`knowledge_access_scope_factory` is asked once per session, as `create()`
would ask it. (It is also asked once with the scope's own request when the
allocation is created; that scope reaches nobody.)

Without the hook, the shared result's parts must be the factory's fixed
configuration, and sharing is refused for a result with MCP servers, or an
artifact store, knowledge store or knowledge scope other than the factory's
configured one. Docker coding and the brokered sandbox qualify as they are.

These still refuse to share, and say why in the error:

- **Secrets.** A factory with a dynamic secret scope, or a result with a vault
  or credential proxy. Whatever a session resolves can reach the shared
  sandbox (a command's environment, a file it writes), and every other
  session's commands run as the same user in the same sandbox, so they could
  read it. Runners offer no per-command or per-session process boundary to
  scope a secret to, so per-session secrets can't be made safe by attaching
  them to the session's view. Give such an environment
  `allocation_scope="session"`, or move the credentialed call into a host-side
  tool. The exception is a virtual-egress factory whose authority follows the
  allocation (next item): it declares a dynamic scope only because its runner
  holds the grants' virtual credentials, which are the same for every session.
- **Egress authority that belongs to each session.** One sandbox has one
  network path to one egress broker, and the broker can't tell which session
  sent a request, so per-session grants on one sandbox can't be kept apart. A
  factory with an egress authority shares only when it declares
  `egress_authority_follows_allocation`: every grant comes from its fixed
  configuration, one broker serves the allocation, and nothing in the
  authority depends on the request. Then every session of the scope holds
  exactly what its own `create()` would have minted.
  `VirtualEgressEnvironmentFactory` (Docker, Lambda MicroVM and the other
  adapters) declares it: its grants come from its `credentials`,
  `approved_destinations` and policies, and its resolver is asked by grant,
  never by session. Its audit and grant events go to the scope's owner (the
  workflow run), named by the request's `event_session_id`, because the
  allocation's identity isn't a session and the broker can't attribute a
  request to one step. Grants are minted once, when the allocation is created,
  and revoked when the owner releases it, not when a step ends; a grant with a
  `ttl_seconds` that expires mid-run fails closed, since no step can renew
  another session's grants.

A factory whose resources live outside the process (Lambda MicroVM, the
virtual-egress one included) refuses a plain `create()`, because only a
durable allocation intent makes it crash-safe. It shares anyway: a shared
allocation of such a factory is created through `create_recoverable`, with its
intent kept in the owner's shared record (see "Crashes and resumed runs"), so
the virtual-egress Lambda factory's egress authority shares like any other that
follows the allocation.

A deferred-materialization factory (Docker coding with `deferred=True`) shares
too. Its runner is created and bound once, when the scope's allocation is
created, instead of on some session's first tool call: every session of the
scope uses it, so deferring it to one of them would only move the cost. A
resumed run that reconnects to a recorded deferred allocation adopts the
existing container through the binding's recovery path, as completion
recovery does.

#### Copying back after each step

By default the source workspace gets the shared work once, when the run
releases the allocation. `StepRunOptions(copy_back="after_step")` also copies
it back when that step's session ends, and keeps the allocation live for the
next step:

```python
each = StepRunOptions(allocation_scope="parent", copy_back="after_step")
await step(ctx, agent="planner", step_id="plan", prompt=task, run_options=each)
# plan.md is in the source workspace now, and the sandbox is still up.
await step(ctx, agent="solver", step_id="solve", prompt=task, run_options=each)
yield await ctx.completed()
```

- The copy-back is the factory binding's own, the same one the release runs,
  minus the disposal. For a `SyncBinding` (Docker coding and the brokered
  sandbox use one) it advances the binding's baseline, so the release later
  publishes only what changed after the last step's copy-back. A binding that
  can't copy back and stay bound refuses the option when the step attaches; a
  `NativeBinding`, whose runner already works in the source, has nothing to
  copy.
- It copies everything in the allocation, and nothing writes in it while it
  does: the copy-back waits until no other session or command is attached
  (parallel steps finish their sessions, a running command finishes), and a
  session or command that wants to attach meanwhile waits for it. So it
  publishes what parallel steps finished, never a half-written file, and a
  check such as Docker coding's ignored-paths check sees the same tree that
  is copied. A subagent of a session the copy-back is still waiting for gets
  in, since the copy-back waits for it too; one whose parent has already
  ended (a background subagent left behind by the finished step) waits like
  anything else.
- It runs after the step's child session ended and before
  `workflow.step.completed` is journaled. A step whose completion is journaled
  has had its copy-back.
- A conflict (the source changed under the allocation) behaves like a
  conflict at the release: it raises, and the allocation keeps the work. The
  step fails with a `StepError` whose cause is the binding's error, and
  nothing is journaled for it, though its child session stays completed. The
  workflow can catch that and go on (later steps still see the work, and the
  release tries the copy-back again), or let the run fail. Resolve the
  conflict and resume the run: the step's child is already done, so the
  resumed step only retries the copy-back, then journals the step.
- Until a copy-back succeeds, the allocation (and its record) is marked as
  holding work the source hasn't got. A release whose outcome wouldn't copy
  back, such as `WorkflowBase.execute`'s `failed` release on a binding with
  `sync_back="on_success"` (the brokered sandbox's default), refuses and
  keeps the allocation instead of disposing of the only copy of that work;
  one that does copy back (`sync_back="always"`, Docker coding's) tries and,
  while the conflict lasts, keeps it too. With a durable store, shutdown
  leaves such an allocation and its record for the run to resume. A resumed
  run in the same process takes the kept allocation back for the step's
  retry; one in another process reconnects to it through the record. To
  publish it without resuming, fix the source and call
  `ctx.release_environments(outcome="completed")`, which retries the kept
  release with that outcome. To give the work up, discard it with
  `cayu environment allocations release ... --discard` once the run has
  stopped; with the in-memory store, shutdown discards it.
- For a recorded allocation, each copy-back rewrites the record's binding
  recovery state and remembers the step session it copied back for, in the
  same compare-and-set. A run that reconnects after a crash rebuilds the bound
  workspace from that state, so its next copy-back doesn't mistake the earlier
  copy-back's writes to the source for conflicts. A step replayed after a
  crash that came between its copy-back and its journaling sees from the
  record that the copy-back happened and doesn't run it again; one whose
  copy-back hadn't finished copies back then.
- A newer attempt of the run can take a recorded allocation over while an
  older one is still copying back, for example in a worker that was only slow.
  The older one reads the record again when its copy-back is admitted to
  staging and, under `source_conflict_policy="overwrite"` or `"writes_win"`,
  once more right before the first write or deletion. If the allocation isn't its own any
  more, it writes nothing and lets go of it; a step's copy-back then fails
  with `SharedAllocationClaimLost`. A pause after that last check isn't
  noticed under either; `"require_revision"` checks each file.
- The same holds when the newer attempt couldn't reconnect and started a
  sandbox of its own. The older one still disposes of the sandbox it has, and
  what only that one held is lost. A release by hand
  (`mode="copy_back"`) asks the same question: if a resumed run replaced the
  allocation meanwhile, it fails with `SharedAllocationClaimLost`, and the
  files stay in the sandbox until you or recovery discard it.

#### Parallel steps and commands in one allocation

Steps that run at the same time in one scope (under `parallel`, say), and a
command running beside them, work in the same sandbox at the same time. By
default nothing serializes them and their bindings report no writer
isolation, so **two of them writing the same files race**. Keep them on
separate paths, run them in sequence, give them `allocation_scope="session"`,
or let them take turns:

```python
turns = StepRunOptions(allocation_scope="parent", serialize_writers=True)
await parallel([
    step(ctx, agent="frontend", step_id="ui", prompt=task, run_options=turns),
    step(ctx, agent="backend", step_id="api", prompt=task, run_options=turns),
])
await command(ctx, step_id="tests", argv=["pytest"], serialize_writers=True)
```

A step with `serialize_writers=True` waits for its workflow run's writer turn,
then holds it for its whole child session and its copy-back. A command with
`serialize_writers=True` holds it while it attaches and runs. Only the steps
and commands that set it take turns; anything else in the run still runs
alongside them. Cancelling or interrupting a step gives its turn up (or takes
it out of the queue if it was waiting), and its subagents never wait for it.

The turn is process-local: it lives in this process's memory, keyed by the
workflow run id. A crash drops it with the process, and a run resumed in
another process starts with a free turn there. That is safe for the crashed
process's steps, which are gone, but a superseded attempt still running in a
live process isn't held back by a newer attempt's turn. Serializing writers
across processes needs a writer authority on the resource itself, which Cayu
doesn't have yet.

#### Crashes and resumed runs

The scope's owner records each allocation its sessions share in the owner's
own checkpoint, under one record per scope and environment. The owner is the
workflow run (the workflow journal anchor) for workflow steps, or the agent
session whose subagents share its sandbox. An agent session records it only
when the session store outlives the process, or when the factory creates only
recoverably (below); otherwise its scope stays process-local, since nothing
could resume it elsewhere. The record is written before the factory is called
and names the allocation's identity, so it exists before the allocation does.
Once the factory returns, the record gets the result's reconnect metadata and
its non-secret metadata, and once the binding has copied the source in, the
binding's private recovery state: the same bounded state completion recovery
uses to retry a copy-back without copying in again.

When the owner resumes in another process (a new attempt of the same workflow
run id, or a new run of the same agent session, after a crash or a deploy),
its first session that shares the scope finds the record:

- If the factory published reconnect metadata and any binding gave its
  recovery state (Docker coding does both; an unbound environment needs no binding state), the session reconnects through the
  factory's RECONNECT path, under the recorded identity, and the binding
  rebuilds its bound workspace from the recorded state. Nothing is copied in
  again: the earlier steps' files (or the subagents' files), and anything
  they installed, are still there. Copy-back and disposal still happen once,
  when the owner releases the allocation. If the factory proves the
  allocation gone (`is_allocation_disposed`), the session starts a fresh one;
  any other reconnect failure fails the session and keeps the record, since
  the allocation may hold the only copy of the work.
- If not (the brokered sandbox: it can't be reattached), the resumed owner
  gets a fresh allocation, and **work that existed only in the old sandbox is
  lost**. The old one is kept as an orphan record. Its lease lapses on its own;
  `recover_incomplete_sessions` destroys it sooner, through the factory's
  `discard_unreachable_allocation(request, metadata)` hook, which the brokered
  sandbox implements by destroying the sandbox ID its creation reported.
- A run whose remaining steps don't attach to the scope (they were all
  journaled before the crash) still releases the recorded allocation when it
  completes: `ctx.completed()` reconnects it and copies back. A transient
  reconnect failure retains the claimant so completion can retry.
- Docker finalization checkpoints its disposal handoff before container removal.
  A resumed run finishes that disposal directly, including immutable-input
  cleanup, instead of trying to reconnect to a container already removed.

A crash can also come while the factory is still creating the allocation. A
factory that declares an `allocation_scope` (Docker coding, or an egress
adapter whose allocation is process-external) creates a shared allocation
through `create_recoverable`, the same crash-safe path an ordinary session's
allocation takes. Its allocation intent (prepared, dispatched, acknowledged,
reaping, reaped) is kept in the shared record instead of a session's own
checkpoint, and every transition is a compare-and-set that also checks the
record's claim. The intent names the allocation's `.shared-<hex>` identity, so
the factory sees its request and intent agree as it does for a session. Such a
factory never gets a plain CREATE, so one that refuses it (a recoverable-only,
process-external allocation) can still share. After a crash mid-create:

- The owner's next attempt passes the recorded intent back to
  `create_recoverable`, which recovers the allocation the crashed attempt
  dispatched (Docker coding finds its container by the intent's name).
- If the factory can't recover it, nothing has been bound to it yet, so the
  attempt hands the intent to `reap_allocation`, which removes it, and starts
  a fresh allocation under a new identity. If that reap fails too, the session
  fails and the record keeps the intent for a retry.
- `recover_incomplete_sessions` reaps an interrupted creation, and any orphan
  whose creation left an intent but no reconnect metadata, through the same
  `reap_allocation` once nothing will resume it.

Every recorded create and reconnect, and the reconnect recovery makes to
dispose of a recorded allocation, carries the record's claim generation as
`EnvironmentFactoryRequest.ownership_epoch`; `VirtualEgressEnvironmentFactory`
passes it on to its adapter as `VirtualEgressRunnerRequest.ownership_epoch`. It goes up with every change of
owner, so a factory whose provider fences attaches by epoch (Lambda MicroVM's
sidecar does) refuses an attach from an attempt that has since lost the
allocation, even one that arrives after the newer attempt reconnected.
Without it, such a late attach would take the MicroVM's owner claim back, and
the newer attempt's own commands and teardown would be refused.

A factory that doesn't declare an `allocation_scope` still creates through
`create()`. A crash mid-create then leaves a record with only its identity: a
resumed owner asks for the same identity, which adopts what the crashed
creation made only if the factory finds resources by that name; otherwise
what it made is left to lapse.

Ownership is fenced by the owner's attempt fence. For a workflow run that is
the workflow attempt. For an agent session it is one run epoch of the session
incarnation, and the fence checks that the session hasn't started a newer run
since. Each record names the attempt that holds it, its order (a workflow
attempt's journal sequence, or the session's run epoch), and a claim
generation. The checkpoint transaction refuses a claim older than the
recorded attempt, so a stale claimant cannot temporarily displace a newer
owner. Every change is a compare-and-set inside one checkpoint transform. An
attempt claims the record only between two checks that it is still the
owner's newest attempt, and puts the previous claim back if the second check
fails. Before it finalizes or discards, a process checks that one of its
attempts still holds the record; if a newer attempt in another process took
it over, the older one lets go of its handles without copying back or
disposing of anything. When a still newer attempt then runs back in that
older process, it claims the record and reconnects under its own claim
generation rather than reusing the process's old handle, since the other
process's reconnect may have taken provider-side ownership from it (a Lambda
MicroVM's owner claim) and its steps moved the binding state on. Two processes resuming the same owner therefore never
both own the allocation, though an older attempt's session that is still
running when a newer attempt takes over keeps running in the sandbox until
its next fence check, as workflow steps already do. A custom `WorkflowJournal`
that keeps its attempt markers outside the session store gives the store no
journal sequence, so its claims rely on the attempt fence alone.

The requests of a recorded allocation carry `process_local_owner` only when
the session store ends with the process (the in-memory store), as an ordinary
session's do. With a durable store, Docker coding never labels the container,
so `reap_orphaned_docker_coding_containers` never lists it and can't remove a
container that a resumed owner adopted after the crashed process exited. The
durable record is what cleans it up instead:

- `recover_incomplete_sessions` checks each session it inspects (workflow
  runs are stored as `completed` sessions, so include `completed` in
  `statuses`). It disposes of every orphan, and of every record once the owner
  has ended, and reports `reaped_allocation`.
  - A workflow run has ended once its newest attempt has journaled
    `workflow.completed`. For a run with a custom journal, recovery also asks
    the journal factories that `WorkflowBase` objects of that workflow name
    were built with in this process. A journal that implements the optional
    `WorkflowJournalRunEnd` capability (`async def run_ended() -> bool`)
    answers; one without it is treated as resumable, as before, so nothing
    is reaped for it.
  - An agent session has ended once it is `completed` or `failed`. A close
    through `close_session` (or the abandonment sweep finishing one) fails the
    session and runs this recovery pass, so the close reaps the sandbox. An
    `interrupted` or `pending` session can still continue, so it keeps its
    sandbox for its next run.

  A reconnectable allocation is reconnected and discarded without copy-back;
  an interrupted creation goes through `reap_allocation`; anything else goes
  through `discard_unreachable_allocation`. Unconfirmed disposal retains the
  record for another recovery and is not counted as reaped. A record is fenced
  as `reaping` before disposal, so a resume that races the reaper starts a
  fresh allocation instead of reattaching one being removed. The fence is the
  same renewed disposal lease a hand release takes, and it raises the record's
  claim generation, so while recovery disposes of an allocation neither a hand
  release nor another recovery can take it. Recovery gives the lease up when
  the disposal fails or can't be confirmed, so the next recovery or a release
  can try again. It leaves alone the allocation of an owner that can still
  resume, and anything this process holds.
- An agent session's run that ends in its own process releases its scope at
  its terminal event, whatever the outcome, as before; only a crash leaves a
  record behind. If the session runs again before recovery reaps that record,
  the new run reconnects to the recorded sandbox.
- An interrupted owner (a workflow run whose `execute` was cancelled, or an
  agent run that was interrupted) finalizes its allocation with `interrupted`.
  The owner can resume, so with a durable store the release keeps an
  allocation the binding left in place (Lambda MicroVM suspends the MicroVM)
  and its record, and it leaves other recorded allocations of the run alone.
  The kept record takes the binding state that finalize left, so the resumed
  run reconnects to the allocation and its copy-back compares against what
  the interrupted one published. The release forgets the record instead when
  the factory proves the allocation gone (`is_allocation_disposed`), or when
  the binding can no longer describe it after finalize (Docker coding removes
  its container); then, unless the factory proves it gone, it reconnects to
  the allocation and discards it, as recovery does, and keeps the record as
  an orphan if that disposal fails or can't be confirmed. If reconnecting to a
  kept allocation fails transiently (a retryable provider, network or timeout
  failure, or what the factory's `is_reconnect_error_retryable(request, error)`
  hook classifies as retryable), the resume fails and keeps the record so a
  later retry can reconnect to the same allocation. A lasting reconnect failure
  (such as a binding that disposed of the allocation without disposal proof)
  starts a fresh one, and work that existed only in the old one is lost; the
  old one stays owned as an orphan, so recovery or a hand release can dispose
  of it. A resumed owner never claims an orphan. With a store that ends with
  the process, nothing could resume the run, so the release disposes of
  everything as for any other outcome.
- An owner that crashed and is never resumed keeps its allocation, since
  nothing ends it. Resume a workflow run and let it finish, or release the
  allocation by hand (see "Releasing a crashed run's allocation by hand"
  below). Close an agent session that nobody will continue; the close reaps
  its sandbox.

What is still process-local:

- An agent session's scope with a session store that ends with the process,
  unless its factory creates only recoverably. Its requests carry the
  process-local owner, so the reaper removes a Docker container after a
  crash, and a brokered sandbox's lease lapses.
- Recovery can ask a custom journal only through a `WorkflowBase` of that
  workflow built in the recovering process with that `journal_factory`.

Limits of this version:

- A session shares only while its scope owner is open in the same process:
  the steps must run in the process that runs the workflow (or the owning
  agent session). An agent session counts as a running owner while its own
  environment is set up in this process, so a parent without an environment
  can't own a scope for its subagents. A session whose scope owner isn't
  running in this process, or has already ended, fails with a clear error
  instead of creating an allocation nothing would release.
- Steps that run at the same time in one scope (for example under
  `parallel`) work in the same sandbox at the same time and race on the same
  files, unless they set `serialize_writers=True` (see "Parallel steps and
  commands in one allocation" above). Their bindings report no writer
  isolation either way.
- Forked sessions don't share. A fork keeps its source's causal budget, but
  its own subagents' `causal_budget` scope stops at the fork, so they never
  join the source's allocation.
- A factory that allocates a process-external resource, and so declares an
  `allocation_scope` (both Lambda MicroVM factories, the virtual-egress one
  included), shares through `create_recoverable` with the allocation intent
  kept in the shared record (see "Crashes and resumed runs" above). Every
  request for a recorded allocation carries the record's claim generation as
  `ownership_epoch`, so a provider that fences attaches by epoch refuses an
  owner that lost the allocation.
- `unregister_environment` refuses an environment while a shared allocation
  of it is live or being released.

#### Releasing a crashed run's allocation by hand

An operator can see every recorded allocation and release one without a
workflow, a database query or the dashboard:

```bash
cayu environment allocations list --application my-agent
cayu environment allocations release RUN_ID.shared-0123456789abcdef --discard --application my-agent
cayu environment allocations release RUN_ID.shared-0123456789abcdef --copy-back --server-url http://127.0.0.1:8000
cayu environment allocations list --target myapp.app:build_app --json
```

With `--application NAME` the commands reach a Cayu Cloud Agent, and with
`--server-url` a running server; both need full access (developer or admin).
Without either they open the project's application in this process (or the
`--target` factory), because a release reaches the sandbox through the
environment factory that application registers. In code, the same operations
are `CayuApp.list_shared_allocations()` and
`CayuApp.release_shared_allocation(allocation_id, mode=...)`.

The listing reads the records of up to `--limit` workflow runs per page,
newest run first (`--all` follows the cursor; `--workflow-run` and
`--environment` narrow it). Each allocation shows its ID (the `<run
id>.shared-<hex>` identity the factory was asked for), its workflow run, scope,
environment and step agent, the attempt and claim generation that hold it,
when it was first recorded, and its state: `creating` (the factory hadn't
returned), `live`, `orphan` or `reaping`. It also says whether the run looks
`running`, `stopped` or `ended`, and why, and includes the factory result's
non-secret metadata with the application's secrets redacted, which the run's
`environment.factory.completed` event already shows. Reconnect metadata and the
binding's recovery state are never returned.

A release either discards the allocation (`--discard`, mode `discard`) or
copies its work back first (`--copy-back`, mode `copy_back`). For a crashed
run, discard is the usual choice. These rules keep it from racing the run:

- It is refused while the process doing the release runs the workflow run or
  holds any of its allocations. The run releases those itself, so stop it
  first. `--force` doesn't change this.
- It is refused while the run looks like it is running somewhere else: one of
  its step sessions is running or interrupting under an owner that isn't
  known to be lost (every one is checked; with more than 1,000 running the run
  counts as running), or the newest event in the run's journal is within the
  last `--inactive-for` seconds (900 by default). Writes to the allocation
  records themselves, by a release or by recovery, don't count as activity. A run whose newest attempt has
  completed counts as ended and is never refused for this. `--force` skips
  the check, for when you know the process is gone. It can't see a long
  `command()` step that started before the inactivity window, so don't force
  a release while such a step might still be running.
- Before anything is disposed of, the release claims the record: a
  compare-and-set against the record that was read fences it as `reaping`,
  raises its claim generation, and holds it under a five-minute lease that the
  release renews while it runs. A release that finds the record changed since
  it was read, or held by another release or by recovery's reaping (which
  takes the same lease) whose lease hasn't expired, is refused, and
  recovery's reaping leaves a held record alone. Only one of them holds the
  allocation at a time, so a copy-back can't race a discard. A run resumed after the fence never reattaches: its
  claim moves the record to the orphans and starts a fresh allocation, and a
  process that still holds the allocation lets go of it without copying back
  or disposing of anything. A release whose process dies stops blocking
  others once its lease expires. If renewal reports lost ownership, or the
  last confirmed lease expires while renewal fails or stalls, the runtime
  cancels the guarded cleanup and preserves its record for retry. An expired
  holder cannot renew its old lease. During guarded cleanup, interrupted runner
  commands stop only their own command; they cannot fall back to destroying
  the sandbox and its unpublished work. Docker requires verified command-tree
  termination before allowing runner reuse; otherwise it fences the runner.
  This guard also covers recovery
  reaping, which skips a lost lease and continues with the other allocations.
- A discard goes through the same path as recovery's reaping: a
  reconnectable allocation is reconnected and discarded without copy-back,
  an interrupted recoverable creation goes through `reap_allocation` with its
  recorded intent (a Lambda MicroVM's client token finds and terminates what
  it made), and anything else goes through `discard_unreachable_allocation`
  (the brokered sandbox destroys its sandbox). A record written before the
  factory returned, with no intent, has nothing to reach the allocation by,
  so its release is refused.
- A copy-back reconnects through the factory's RECONNECT path, rebuilds the
  binding from its recorded state without copying in again, and finalizes it
  as a completed run would: the work goes to the source workspace, then the
  allocation is disposed of. It is refused for an orphan, for an allocation
  the factory can't reconnect to (the brokered sandbox), and for one that was
  never bound.
- A release that fails (a copy-back conflict, say) gives its lease up and
  leaves the allocation and its record, still fenced as `reaping`. Release it
  again, or discard it. Once the record is an orphan or the run has ended,
  recovery discards it too. If the failed finalize left the binding holding its
  finalization state (Docker coding, when the copy-back succeeded but removing
  the container failed), the process keeps that binding, and the next release
  of the allocation from the same process finishes that finalization, which
  also frees the source workspace for new binds.
- After a release the record is gone, and releasing it again answers "not
  found". A run resumed later starts a fresh allocation from the source
  workspace, which after a copy-back includes the released work.

### Per-job environments

Some applications register an environment for each job, for example a factory
over that job's clone registered as `<job_id>-slot-0` in a long-lived worker.
Two parts keep that working: unregistering the environment when the job is
done, and letting another process of the application recreate it for a fork.
Each part works on its own.

#### Unregistering an environment

```python
await app.unregister_environment(f"{job_id}-slot-0")
```

It raises `cayu.exceptions.EnvironmentInUse` and changes nothing while
something may still need the registration. Its `reason` names which rule
applied:

- `default_environment` or `agent_default`: it is the application's default or
  a registered agent's default.
- `in_process_work`: this process still owns environment setup or cleanup for
  a session in it (a run in progress, a retained cleanup, a deferred factory
  release), or an idle-resource release for its factory is still running. Let
  the runs finish, or call `drain_environment_cleanups()`, and retry.
- `unfinished_session`: a stored session in it is pending, running,
  interrupting or interrupted. Such a session can still run, resume or be
  recovered here, and that needs the factory to reconnect to or dispose of its
  allocation. This applies to sessions running in other processes too.
- `pending_cleanup`: a completed or failed session in it still has unfinished
  environment cleanup in its checkpoint (a pending completion finalization, a
  pending allocation disposal or an allocation intent that was never reaped).
  Run `recover_incomplete_session` for it first.

Completed and failed sessions with nothing pending don't block. Resuming or
forking one of them later in this process fails with `Environment not
registered` before any work, as it would in a process that never registered
the name, unless a rebuilder recreates it (below). Registering the same name
again later is allowed; those sessions then resume into the new registration,
just as they would after a restart with a different registration, and the
execution-profile check still applies.

The environment's artifact store stays in the app's deletion inventory, so
deleting a session still erases the artifacts it wrote there. The factory's
idle resources (such as warm spares) are no longer reached by
`close_idle_environment_resources()`; close them yourself with
`await factory.close_idle_resources()` when the factory isn't shared. Stop
starting new runs in an environment before unregistering it: a run that
already resolved the environment when the call began keeps the registration it
resolved.

#### Rebuilding an environment in another process

A fork runs in the process that serves it, which never registered the worker's
per-job names. A factory that can be recreated from a small description opts
in by declaring `rebuild_record`:

```python
from cayu.environments.rebuild import EnvironmentRebuild, EnvironmentRebuildRecord


class CloneFactory(BrokeredSandboxCodingEnvironmentFactory):
    def __init__(self, source: str, revision: str, **options) -> None:
        super().__init__(**options)
        self.source, self.revision = source, revision

    @property
    def rebuild_record(self) -> EnvironmentRebuildRecord:
        payload = {"source": self.source, "revision": self.revision}
        return EnvironmentRebuildRecord("repo.clone", payload)
```

Registration reads the record and refuses a payload that contains a secret the
app's redactor knows; it is stored in session events that operators and fork
controllers can read, and it must stay under 16 KiB. Cayu records it in the
`environment_rebuild` field of each `environment.factory.completed` event the
factory produces.

The process that should recreate such environments registers a rebuilder for
the kind:

```python
ALLOWED_SOURCES = {"https://example.com/org/repo"}


def slot_spec(name: str) -> EnvironmentSpec:  # The spec the worker registers, too.
    return EnvironmentSpec(name=name, execution_profile_identity=SLOT_IDENTITY)


async def rebuild_clone(request):
    source = request.record.payload["source"]
    if source not in ALLOWED_SOURCES:  # The payload is data, not authority.
        raise ValueError("Unknown clone source.")
    factory = CloneFactory(source, request.record.payload["revision"])
    return EnvironmentRebuild(spec=slot_spec(request.environment_name), factory=factory)


app.register_environment_rebuilder("repo.clone", rebuild_clone)
```

When that process forks a session (after the fork's controller and source
checks), resumes one, answers a paused interaction, or recovers an incomplete one (on every recovery path,
batch sweeps included), and the session's environment is not registered, it
reads the record of the latest factory event for that environment (started,
completed or failed, so a worker that crashed during allocation still left
one) from the session's events, or from the session it was forked or spawned
from when it never invoked the factory itself. New forks store the selected
record in their own `session.forked` event, so deleting the source does not
lose the unrun fork's rebuild identity. It calls the rebuilder for the
record's kind once per name and registers the result under the session's
environment name. The rebuilt spec must have that name and the rebuilt factory
must declare the same record, so a fork of the fork rebuilds the same way. A
session without a record, or with a kind no rebuilder handles, fails as
before. Rebuilt registrations are ordinary ones; drop them with
`unregister_environment` when they are no longer needed. If a rebuild returns
an artifact store whose stable ID is already registered, Cayu reuses that
registered store; the rebuilder need not retain the same Python object.

A session only ever runs in an environment built from its own record. Per-job
names get reused, so when the name is already registered by a factory that
declares a record, and the session's environment was built from a different
one, the fork, resume or paused continuation raises
`cayu.environments.rebuild.EnvironmentRebuildMismatch` before any work. This
holds in the worker too: after it registers a slot name for the next job, a
resume of the previous job's session in that slot is refused instead of
running in the new clone. Run the session where the name matches, or
unregister the name once nothing uses it so it can be rebuilt from this
session's record. A factory or session without a record makes no claim and is
not checked.

Recovery is never stranded by that refusal. When a crashed session's slot now
holds another job's registration, recovery of the crashed session rebuilds its
own environment from its record, separately: the rebuilt factory is visible
only to that recovery and the cleanup it starts, so it settles the session and
releases what the session allocated while the slot's registration and its
sessions stay untouched. The next `drain_environment_cleanups()` or shutdown
closes that factory's idle resources. Without a rebuilder for the record's
kind, or when the rebuilder fails, the name
resolves during that recovery to a stand-in that refuses every factory call.
Recovery still settles the session when that needs no environment (the
execution-profile check still applies), and the registered factory never sees
the crashed session's allocation; cleanup that needs the factory stays
recorded for a process that can rebuild it. The stand-in carries the session's
own record, so factory events from a refused call never erase which
environment the session belongs to. If the session's record can't be read
while the name is registered from a record, recovery raises
`EnvironmentRebuildMismatch` with `verified=False` instead of trusting the
registration; retry once the store answers. `unregister_environment` doesn't
count sessions built from another record than the registered one, since they
can never run under it, so the slot can still be freed.

Recovery planning and its preflight (`plan_recovery`, startup recovery
checks) never call a rebuilder or a factory and register nothing. A plan item
whose recovery would rebuild reports
`registration.reason_code == "environment_rebuild_required:<kind>"` with a
`ready` registration, and planning skips the environment preflight for it:
the slot's current registration may belong to another job, so environment
compatibility is checked by the recovery that rebuilds, not by planning.

Keep the rebuilder cheap: like registration, it should construct the factory
without allocating anything, since the factory allocates on `create`. Declare
`execution_profile_identity` on both the spec and the factory, with the same
values in every process, so forks and resumes keep their execution profile
across processes.

Fork controllers see this up front: `ForkControllerEnrollment.agent_availability`
says, per enrolled agent, whether this process can fork its sessions, and
`rebuildable_environment_kinds` lists the kinds it can rebuild. See
[Session fork overlays](fork-overlays.md#forking-with-an-overlay).

### Process-external allocation

A factory whose `CREATE` path mutates a remote provider must not use ordinary
`create(...)` unless an application-owned transaction already makes that
mutation crash-safe. Override `allocation_scope(...)` with a stable provider
and adapter-generation identity, then implement `create_recoverable(...)`
against the supplied `EnvironmentAllocationContext`. Prepare deterministic,
non-secret exact-resource metadata before dispatch; mark the intent dispatched
before the provider call; and acknowledge the exact reconnect identity before
returning the result.

Recovery receives the same allocation intent and its durable state. It may
look up or adopt only the resource owned by that intent, replay a true provider
idempotency key, or perform bounded race-safe cleanup. Cleanup must first call
`mark_reaping()`: `True` means the durable cleanup fence was acquired, while
`False` means another worker already published the allocation and the resource
must be preserved. After acquiring the fence, cleanup is idempotently retried
from `REAPING` and calls `mark_reaped()` only after exact deletion is positively
complete. It must not create a new incarnation under a reusable name and
describe that as recovery. Cayu acquires the same fence before invoking a
result's `DISCARD` release path, so a losing validation worker cannot delete an
allocation concurrently published by another worker.

Tell the context what the provider calls the resource, so the session's lasting
record of it can name it: `allocation.name_resource(resource_name=...)` before
`prepare(...)` when the adapter chooses the name, and
`allocation.name_resource(resource_id=...)` before `acknowledge(...)` once the
provider has given an id. Pass as `resource_id` only an id the provider never
gives to another resource. Cayu records a completed session's resource as
disposed only when the binding's disposal state names that same id; without one
the record stays open until the factory attests the disposal. See
[what became of a session's allocations](runtime-contracts.md#what-became-of-a-sessions-allocations).

Once Cayu publishes an allocation receipt, reconnect must return the same
non-secret reconnect identity. A provider whose attach identity changes needs
an explicit durable transition of its own; ordinary reconnect cannot overwrite
the immutable allocation receipt. A fork that inherits such a receipt cannot
downgrade to an ordinary factory create; the factory must retain its recoverable
scope and atomically replace only the fork's copied ownership state.
The immutable fork relationship records the actual owner of copied state whenever
it differs from immediate lineage; exact forks always bind it as part of their
source evidence. The owner may be an earlier ancestor when several forks are
created before any intermediate child runs. Each descendant still receives its
immediate source as `parent_session_id`, while allocation replacement remains
bound to the recorded owner after either source row is deleted.

Every custom `SandboxEgressAdapter` must explicitly set
`process_external_allocation` to `True` or `False`. Leaving it undeclared fails
`CREATE` before adapter preparation. This is intentional: Cayu cannot safely
infer whether third-party runner creation mutates a process-external provider.

The bundled Lambda MicroVM virtual-egress adapter and
`LambdaMicroVMEnvironmentFactory` (below) implement this protocol through
`RunMicrovm` client-token replay. Docker needs none of it because its
allocation is process-local. See [Runtime contracts](runtime-contracts.md) for
the complete state and atomic publication contract.

#### Lambda MicroVM without mediated egress

`cayu.environments.LambdaMicroVMEnvironmentFactory` gives each allocation one
AWS Lambda MicroVM whose disk is the workspace. It composes
`LambdaMicroVMRunner`, `RunnerWorkspace` and `LambdaMicroVMLifecycleBinding`,
and each of those stays usable on its own. Use it when the workload needs no
network, or only the network its connectors give it. For proxied, audited
egress with virtual credentials, use `SandboxCodingEnvironmentFactory` with
`LambdaMicroVMEgressAdapter` (see "Coding in a cloud sandbox"). Both share the
same allocation protocol in `cayu.runners._lambda_microvm_allocation`.

```python
from cayu.environments import EnvironmentSpec, LambdaMicroVMEnvironmentFactory

factory = LambdaMicroVMEnvironmentFactory(
    image_identifier=microvm_image_arn,
    region_name="us-east-1",
    create_options={"maximum_duration_in_seconds": 3600},
    runner_options={"default_cwd": "/workspace"},
)
app.register_environment_factory(EnvironmentSpec(name="sandbox"), factory, default=True)
```

[`examples/aws/environments/lambda_microvm.py`](../examples/aws/environments/lambda_microvm.py)
wraps this in a small registration helper.

How it recovers and fences:

- The factory declares an allocation scope for CREATE, so Cayu always calls
  `create_recoverable`, and `create()` refuses a CREATE outright. Before any
  provider call the intent pins the exact image version (`image_version`, or
  the image's latest active version), the lifetime bound
  (`maximum_duration_in_seconds`, AWS's 8-hour maximum by default) and a
  client-token replay window (`client_token_replay_window_s`, 15 minutes by
  default, at most an hour).
- `RunMicrovm` runs under a client token derived from the intent's allocation
  id. A create whose acknowledgement was lost, or one two recovery workers
  repeat, resolves to the one MicroVM AWS created for that token. The token is
  never stored, and the durable reconnect metadata is only the MicroVM's
  identity (id, endpoint, region, image, version) and the owning session and
  environment. No endpoint token or AWS credential is ever written down.
- If the factory fails after dispatch, it lets go of its handle without
  terminating anything: the intent owns the MicroVM, a retry adopts it by
  replaying the token, and `recover_incomplete_sessions` reaps it. Reaping
  replays the token within the window and terminates with positive readback;
  after the window it waits for AWS's own clock to pass the pinned lifetime
  bound. It never creates a replacement.
- RECONNECT attaches to the same MicroVM with a freshly minted endpoint token
  and claims the sidecar's owner fence. That rejects every later command and
  suspend or terminate call from the runner that owned it before. When the
  request carries `EnvironmentFactoryRequest.ownership_epoch`, the claim is
  epoch-fenced too, so an owner that lost the allocation can't take it back
  with a late attach. A shared allocation's requests carry its record's
  claim generation; ordinary per-session requests carry no epoch today and
  rely on the owner fence alone. Set `fence_owner_epochs=False` only for an
  image whose sidecar doesn't advertise `owner_epoch`.
- The steps of a workflow run, and its `command()` steps, can share one
  MicroVM (`allocation_scope="parent"` or `"causal_budget"`): a crashed run
  reconnects to it when it resumes, and recovery reaps it once the run has
  ended. An interrupted run's shared MicroVM is suspended and kept, with its
  record, for the run to resume; a transient control-plane or sidecar failure
  during reconnect refuses the resume and keeps the record for a retry, while
  a lasting failure starts a fresh one and leaves the old one as an orphan
  for cleanup. Only a workflow run can own a shared MicroVM, because
  termination goes through durable finalization and an agent session publishes
  its success before its scope is released.
- The binding suspends the MicroVM when a session is interrupted and
  terminates it for any other outcome, returning only after the control plane
  reports `SUSPENDED` or `TERMINATED`. `is_allocation_disposed` is True only
  for `TERMINATED` or an identifier AWS no longer knows.
- Termination is durable. The binding uses the runtime's durable finalization
  path, so a completed session's obligation to terminate is recorded before
  finalize runs, and the binding records the exact MicroVM to terminate before
  the terminate call. If the worker dies anywhere in teardown,
  `recover_incomplete_sessions` finishes it through
  `recover_finalization_disposal`, which only terminates that MicroVM with
  readback (a no-op if AWS already terminated it) and never reattaches.
  The factory builds its binding with `durable_disposal=True`; a
  `LambdaMicroVMLifecycleBinding` in an environment registered directly,
  with no factory to recover through, keeps the default and terminates in
  finalize only.
- A replacement (`WorkspaceCheckpointPolicy(allocation_replacement="restore")`
  after the old MicroVM was proven disposed) keeps its predecessor's exact
  image version, even if a newer version has become active since, and is
  refused before dispatch if the predecessor names another image or region.

Live verification against AWS is
`examples/aws/lambda_microvm_recoverable_allocation_live.py` (client-token
adoption, concurrent recovery, stale-owner fencing, reaping) and
`examples/aws/lambda_microvm_runner_live.py`.

## Deferred materialization

A factory can defer creating its runner until a session first uses it. Session
start then binds nothing, and a run whose tools never touch the runner never
creates it. Build the result from one `DeferredMaterialization`:

```python
from cayu.environments import DeferredMaterialization, Environment, EnvironmentFactoryResult


async def create(self, request):
    async def materialize(mode):  # "use" creates fresh; "recover" must adopt
        runner = await self._create_runner(request)
        return runner, self._binding_for(runner)

    materialization = DeferredMaterialization(
        materialize,
        default_cwd="/workspace",
        configured_candidate=self._configured_candidate,  # admission without a runner
        environment_authority=self.execution_environment_authority(),
        dispose_unmaterialized=self._remove_leftover,  # crash leftovers
    )
    return EnvironmentFactoryResult(
        environment=Environment(
            spec,
            workspace=self.source,
            runner=materialization.runner,
            binding=materialization.binding,
        ),
        reconnect_metadata=self._reserved_identity(request),
    )
```

Declare `deferred_materialization = True` on the factory. Manifests, `cayu
inspect` and crash-leftover release read that declaration, because they run
without a factory result to inspect, so the runtime rejects a deferred
environment from a factory that does not declare it.

The contract:

- **Fresh resources only.** A clean run end, completed or paused, finalizes the
  binding, which disposes the resource. So `materialize("use")` must never adopt
  a resource it finds under the session's reserved identity: that is a crash
  leftover (or a failed disposal) whose temporary files and processes would
  carry over. Remove it and create a fresh one. Only `materialize("recover")`
  adopts.
- **First use materializes once.** The first command or workspace operation on
  `materialization.runner` calls `materialize("use")` under a single-flight
  lock. Parallel tool calls share one materialization. The runtime admits the new
  runner, the real binding then runs against it (copy-in), and only then does
  the original call proceed. A live admission check only creates the runner:
  it is bound on the first use after that admission passed, never before. Use the factory's ordinary creation path, so admission
  and isolation evidence match an eager start.
- **Admission timing.** Session start keeps the side-effect-free checks: the
  factory's pre-create candidate and the deferred runner's `configured_candidate`.
  Requirements that need live evidence, such as declared executables, materialize
  at session start exactly like an eager environment: `pre_exposure` admission
  requires `live_verified` executable evidence, which configuration cannot
  provide. Built-in tools such as `git_changes`, search, named checks, structured
  commands and the browser declare executables, so exposing them gives up the
  deferral (a warm spare still shortens that start). In that case the runner is created at
  session start only to collect live evidence; the session-start admission check
  evaluates it once, and nothing is copied in until the first use after that
  admission passed. A refused runner is removed without ever receiving the
  workspace. When a runner materializes,
  the runtime runs its bind-time live admission against it before copy-in and
  before the triggering call: final evidence collection, the environment authority
  check and `pre_exposure` evaluation, recorded as `environment.lifecycle.transition`
  `final_evidence` and `admission` events. A refusal, like any creation failure,
  raises `EnvironmentMaterializationError` (a `RunnerUnavailableError`, reason
  `admission_refused`). That fails the triggering tool call; the session stays
  usable, and a later use retries.
- **Finalization.** Finalize, abandonment and completion recovery delegate to the
  real binding once materialized. Without materialization, finalization only calls
  `dispose_unmaterialized` so a resource created by a crashed process cannot leak.
- **Recovery.** `_recover_completion_finalization` calls `materialize("recover")`,
  which must reach the exact resource holding unpublished output and fail closed
  if it is gone. Give that resource a name derived from the allocation identity
  your factory records at session start (for example the allocation ID); then
  recovery reaches the container a crashed process left, the next use removes it,
  and `is_allocation_disposed` can prove absence by that name.
- **Crash leftovers.** `recover_incomplete_session` calls
  `EnvironmentFactory.release_deferred_materialization(request)` with the
  session's allocation reconnect metadata, unless completion finalization is
  pending (that resource still holds output to publish), which it also is after a
  crash of a run whose binding copies back. The factory removes a
  resource a crashed run created for that allocation, and the recovery result
  reports `reaped_allocation`. The session keeps its allocation and materializes a
  fresh resource on its next use. Validate only the metadata's shape and the
  reserved name here, not the current configuration, so an image re-pin since the
  crash cannot strand the leftover. The cleanup is best effort: if it raises (for
  example while the container daemon is down), recovery logs it and completes.
  The leftover is still never adopted: the next `materialize("use")` removes it
  before creating a fresh resource, and finalization of a run that never
  materializes removes it through `dispose_unmaterialized`.
- **Events.** The runtime records `environment.deferred` after binding, and
  `environment.materialization.started` / `.completed` / `.failed` with the
  triggering `trigger_tool_call_id` and `trigger_tool_name`. They are persisted
  and yielded in the live run stream before the triggering tool call's terminal
  event. Each runner has exactly one `started` followed by one `completed` or
  `failed`. When live evidence creates the runner at session start, `started`
  is recorded then, and the same record completes when the first use after
  admission binds it; if it is never bound (for example admission refused it),
  finalization records `failed` with reason `not_bound` and removes the runner.
- **Binding events.** A deferred environment records no
  `environment.binding.started` / `.completed` at session start, because nothing
  binds then. When the runner materializes, the runtime records the same pair an
  eager bind records, with the same binding generation and the real bound
  workspace (path, workspace ID, metadata), between
  `environment.materialization.started` and `.completed`. A run that never uses
  the runner still records the binding finalization events at teardown; they
  report that nothing was published.

`DockerCodingEnvironmentFactory(deferred=True)` implements this contract: the
session's allocation reserves the container name `cayu-coding-<allocation id>`
(derived from the `ealloc_` allocation ID, not the session; without an
allocation ID the name derives from the session, environment and configuration
fingerprint), and the container is created on first use. Every path that acts
on that name (reconnect, use, disposal, discard and crash release) requires
exactly the reserved name. `warm_spares=N` (requires
`deferred=True`) keeps N containers pre-started through the exact
cold-start path. Each idle spare holds its memory reservation (512 MiB by
default) and a container slot. `deferred=True` cannot be combined with
`immutable_inputs` yet, and the factory rejects that at construction: immutable
inputs are attached and mounted when an allocation is created, before a deferred
container exists.

### Warm spare pools

`warm_spares=N` composes a `cayu.environments.WarmSparePool` with a Docker
backend; `factory.warm_spare_pool` returns it. The pool is usable on its own: give
it any `WarmSpareBackend` (create a spare through your cold-start path, check that
an idle spare is alive, claim one for a consumer, discard one, and list or remove
spares by name) and call `take(name, requirements)` from your `materialize`
callable, falling back to your cold start when it returns `None`.

- A spare is claimed by exactly one consumer and never returned. Handout re-checks
  liveness. The Docker backend creates spares with the factory's own executable
  requirements. When a session's tools need more (for example `git` or a search
  executable with a probe), the claim verifies them live on that exact container
  through the strict reconnect completion recovery uses, instead of skipping the
  spare. If that verification fails, the pool removes that one spare and sends
  the session to a cold start. When the check found an executable unavailable
  (the image cannot serve those requirements), later sessions with the same
  requirements go straight to a cold start for the pool's reap interval
  (`reap_interval_s`) instead of spending more spares; a transient Docker error
  is not remembered.
  A spare whose liveness check raises is kept for later; one that is no longer
  running is removed and the next spare is tried. `take` returns `None` instead
  of raising for any backend failure, so the caller cold-starts. A cancelled
  `take` returns an unchecked spare to the pool (or removes it if the pool was
  closed, trimmed or refilled meanwhile) and removes one it was claiming. The
  cancellation propagates at once while that removal continues detached; if
  teardown cancels the removal too, stale-spare reaping or the session's
  reserved-name cleanup removes the container later.
- Refill runs in the background, is single-flight, and backs off on backend
  errors.
- Spare names are `<prefix><pid>-<nonce>-<id>`, with a host-specific prefix.
  Refill re-scans once per reap interval (`reap_interval_s`, five minutes by
  default) and removes spares of dead processes or
  closed pools on the same host. A reused PID makes a dead owner look alive until
  that PID exits, so such spares are removed later, never handed out.
- `release_idle()` removes idle spares and lets the next `take` refill.
  `close()` removes them and creates no more. `CayuApp.drain_environment_cleanups`,
  which an idle application may call at any time, calls
  `EnvironmentFactory.release_idle_resources()`, which trims the Docker factory's
  pool. `CayuApp.close_idle_environment_resources()` calls
  `EnvironmentFactory.close_idle_resources()`, which closes it. Application
  shutdown, including server shutdown, calls it after the environment drain
  within the same deadline. Sessions that materialize after that start cold.
- An SDK application that never drains or closes still loses no containers on a
  normal interpreter exit: the pool registers an exit hook that removes its idle
  spares synchronously when the backend provides `remove_spares_at_exit(spares)`
  (the Docker backend runs one bounded `docker rm -f`). A forked child drops the
  spares it inherited and never hands out or removes them; its exit hook only
  acts on spares the child created itself. A process that is killed
  or crashes leaves its idle spares running until another pool on the same host
  reaps them, which happens on that pool's next refill.
- A backend's `claim_spare` raises `WarmSpareRequirementsUnsatisfied` (exported
  from `cayu.environments`) when a spare cannot serve the consumer's
  requirements at all, as opposed to a transient failure.

### Containers that outlive their process

A session's container is removed when its binding finalizes, and
`await app.aclose()` retries any release that failed. When a process ends
without closing its app, Cayu decides what to remove from allocation
ownership, never from container labels alone, because the container of a
session that can still be resumed or recovered holds that session's workspace:

- A removal that started but never settled (the runner's close deadline passed,
  or the event loop stopped while `docker rm` was running) is finished at normal
  interpreter exit with one bounded `docker rm -f` of the exact container IDs
  (one call per Docker daemon). The runtime only asks for that removal after
  workspace copy-back, so this is always safe. The seam is provider-neutral:
  any `Runner` class can override the `_close_all_at_interpreter_exit(entries)`
  classmethod to finish its own removals synchronously.
- An application whose session store does not outlive the process (the
  in-memory store, or SQLite `:memory:`) keeps its allocation records only in
  memory, so no later process can reconnect to what its sessions allocated. At
  normal interpreter exit it applies each held factory runner's close action
  (for Docker coding, `docker rm -f`), covering a release that failed or never
  ran, even when the app object was dropped first. Environments the
  application registered directly are never touched.
- A durable store keeps the records, and its sessions may still be resumed. A
  container whose session is terminal but whose release is still pending is
  released by `CayuApp.recover_incomplete_sessions` (or `cayu recovery`)
  through those records; a container whose session is still recoverable is kept
  until recovery has copied its workspace back, also when a lost tool call has
  still to be reconciled. What was in it outside the workspace goes with it:
  installed packages, `/tmp` and running processes.
- A killed process runs no exit hook. For a process-local store, every
  factory request, creation and reconnect alike, carries
  `EnvironmentFactoryRequest.process_local_owner`, a token naming the kernel
  boot, the PID namespace, the PID and that process's start time
  (`v1:<boot>:<pid namespace>:<pid>:<start>`). A process that cannot read all
  of them (for example on a platform other than Linux or macOS) gets no token.
  The Docker coding factory records the token on the container as the
  `io.cayu.process-local-owner` label, for eager and deferred containers alike,
  including a deferred container first created after a session resumed.
  `await cayu.environments.reap_orphaned_docker_coding_containers()` removes
  only `cayu-coding-` containers with that label whose owner
  `process_local_owner_exited` proves gone: same boot and PID namespace as the
  caller, and the PID no longer runs or now belongs to a process with another
  start time. It fails closed: a live owner, another boot, host or PID
  namespace (such as a process in a host-network container sharing the
  daemon), an unreadable start time or a missing label keeps the container.
  Containers of durable stores never carry the label, and neither does a
  claimed warm spare, because Docker labels are fixed when a container is
  created. Pass `label=` to restrict it further, for example to one test run.
  Call it at startup or from a test session fixture; other factories can record
  and check the same token.

Signals still need handling by the application: Python's default `SIGTERM`
action ends the process without running exit hooks, so a long-running SDK
process should translate `SIGTERM` into closing its app.

## Execution admission for custom integrations

Applications attach provider-neutral workload requirements to the agent, not
to a factory or `RunRequest`:

```python
from cayu import AgentSpec
from cayu.environments import ExecutionRequirements

app.register_agent(
    AgentSpec(name="coding-agent", model="provider/model"),
    execution_requirements=ExecutionRequirements.untrusted(),
)
```

Omitting `execution_requirements` preserves the permissive
`ExecutionRequirements.trusted()` default. Existing integrations that make no
admission claim therefore continue to work for trusted agents whose admitted
tools have no external execution requirements. Agent and tool requirements both
fail closed when the integration provides no corresponding evidence.

For a trusted agent whose tools need local execution evidence, use a prepared
checkout with a known path. Unlike the allocating example above, this factory
requires the directory to exist before `app.run`; it does not depend on a
caller knowing runtime-generated session or child IDs:

```python
class PreparedLocalFactory(EnvironmentFactory):
    def __init__(self, root):
        self._root = root.resolve(strict=True)

    def execution_admission_candidate(self, request):
        return LocalRunner(self._root).execution_admission_candidate_for(
            request.execution_requirements
        )

    async def create(self, request):
        return EnvironmentFactoryResult(
            environment=Environment(
                EnvironmentSpec(name=request.environment_name),
                workspace=LocalWorkspace(self._root),
                runner=LocalRunner(self._root),
                binding=NativeBinding(),
            )
        )
```

The hook forwards evidence for the same existing root as the final runner.
Pre-create admission must not create directories or start workloads. A refusal
names the tool, its requirement, and each refused capability or executable;
absent evidence points to `EnvironmentFactory.execution_admission_candidate` for
factories or `Runner.execution_admission_candidate_for` for static environments.
A shared prepared checkout does not provide per-session filesystem isolation.

A custom integration supplies evidence at two boundaries. The factory hook
describes the candidate before allocation; the runner hook describes the exact
live candidate that will execute commands:

```python
from cayu.environments import EnvironmentFactory, ExecutionAdmissionCandidate
from cayu.runners import Runner


class HostedFactory(EnvironmentFactory):
    def execution_admission_candidate(self, request):
        return ExecutionAdmissionCandidate(
            candidate="acme-sandbox",
            evidence=self._declare_candidate_evidence(request.execution_requirements),
        )

    async def create(self, request):
        ...


class HostedRunner(Runner):
    def execution_admission_candidate_for(self, requirements):
        return ExecutionAdmissionCandidate(
            candidate="acme-sandbox",
            evidence=self._snapshot_exact_runtime_evidence(requirements),
        )

    async def collect_execution_admission_candidate_for(self, requirements):
        return ExecutionAdmissionCandidate(
            candidate="acme-sandbox",
            evidence=await self._observe_exact_runtime_evidence(requirements),
        )
```

Both evidence objects are `ExecutionCapabilityEvidence` whose `subject` is the
same candidate string. The example's declaration, snapshot and observation helpers are
integration-owned: receiving a requirement is not evidence that it is met.
The snapshot helper must read matching evidence without dispatching work, and
must reflect the exact runner identity observed by the collection helper. An
async collector alone is insufficient: dispatch re-reads the synchronous
snapshot even before evidence expires. If observation requires retained state,
use the request-local observer described below rather than a shared mutable
current plan.
The request includes the exact admitted tools' immutable requirements composed
with the caller's requirements; an integration must not weaken that policy.
The pre-create hook must be side-effect free: it may
publish integration declarations, but it must not allocate a sandbox or claim
that a live resource was observed. The final runner hook may perform bounded
asynchronous inspection of the exact runner, but it must preserve caller
cancellation and either settle every dispatched inspection or transfer an
authenticated settlement owner before any return or exception. Cayu sequences
unexposed release behind a transferred owner. Runners whose evidence is already
immutable can instead implement
the synchronous `execution_admission_candidate()` hook; the default async
collector delegates to it. Cayu calls the async collector after
allocation/reconnect, binding, and setup, so evidence with a validity window
must still be fresh then and at the later dispatch boundary.

The lifecycle creates one `RunnerExecutionAdmissionObserver` after binding
selects the final runner. Its default implementation delegates to the
request-bound collection and snapshot hooks and the runner's refresh hook.
An integration that retains observations should override
`execution_admission_observer(requirements)` with request-local state for the
exact runner and requirements. Do not store a shared mutable current probe
plan: concurrent sessions may admit different tool sets. The observer is not
serializable; recovery creates a new observer for the newly bound runner.

For executable requirements, a non-toolchain `DockerRunner` uses a request-local
observer and the same supervised guest-probe machinery as strict Docker
admission. It requires the exact container ID supplied by creation or reconnect,
checks the running container and immutable image before and after collection,
and timestamps evidence before the first inspection. A name-only runner cannot
provide this proof. The Docker virtual-egress adapter supplies only planned
executable declarations before creation; final executable proof comes from the
bound runner, without strengthening the adapter's security claims.

This non-toolchain Docker collector uses the configured guest working directory
and environment overlay, including credential-bearing overlays. Overlay values
travel through a private environment file, not host-visible argv or the Docker
CLI environment, and participate in output redaction. The owned probe task keeps
the file until the host CLI is terminal, including when caller cancellation
transfers guest settlement to a retained owner. For configured `secret_env`, the
collector uses the same credential-mode validation, read-only secret resolution,
and overlay precedence as Docker execution. Resolution precedes guest dispatch;
lookup failure or cancellation does not produce executable proof. Secret values
and their digests are not published as admission identity. Changing declared
references or the configured resolver invalidates the request-local snapshot.
Executable evidence is a time-bounded observation, not proof of credential
validity or a subscription to changes in an external vault.

A runner may implement `refresh_execution_admission()` to renew only expired
live observations for that exact admitted runner. The common runtime invokes
this hook under its private exposure authority immediately before an actual
provider, provider-backed token-count, or tool dispatch, then re-reads the
side-effect-free admission candidate. The renewed candidate must retain the
same schema, environment fingerprint, immutable-image fingerprint, toolchain
profile fingerprint, candidate, environment authority, and binding generation.
It cannot allocate or select a replacement or mint authorization itself.
Unsupported renewal, failed inspection, identity drift, and evidence that is
still stale fail closed. A runner whose `lifecycle_state` is `closed` or
`poisoned`, for example after timeout or cancellation cleanup removed its
sandbox, is refused before tool-dependent or expired-evidence dispatch without
a renewal attempt, even while its retained evidence is unexpired. The refusal
is `missing_final_evidence` with reason code `runner_closed` or
`runner_poisoned`. A runner whose execution resource is gone for good must
report one of these, not `fenced` (which a runner may reopen): a brokered
sandbox runner whose lease was lost, or whose sandbox stopped being ready, is
`poisoned`. A renewal implementation must settle every dispatched
probe or transfer an authenticated settlement owner on every return and raise
path; the runtime fences later dispatch and final binding cleanup behind that
owner.

### Live tool-requirement qualification

`tests/runners/test_tool_admission_live.py` qualifies `SearchTextTool` through
`CayuApp.run`, using a scripted provider rather than a paid model. It runs
against Docker and has a present-`rg` case that must return an actual guest file match, and a
missing-`rg` case that must refuse before any provider request or successful
session. The test driver creates a small uniquely named fixture in the guest.
Local driver tests and evidence fixtures are not live backend qualification.

Prepare targets explicitly before opting in. Both cases need `python3`, `sh`,
and a writable `/workspace`; only the positive case may provide `rg`. Do not
put credentials or valuable data in these disposable targets. The harness does
not install packages, build images, or request image pulls.

- Docker: set `CAYU_860_DOCKER_PRESENT_IMAGE_ID` and
  `CAYU_860_DOCKER_MISSING_IMAGE_ID` to already-loaded immutable `sha256:` image
  IDs. The test checks each exact local image before creating a uniquely named,
  restricted, network-disabled container and removes its container afterward.
  Its test-only transport guard adds `--pull=never` to real Docker creation, so
  a concurrent image prune cannot trigger an implicit download. Guest dispatch
  and admission evidence still use the production Docker implementation.

After exporting the target variables, run:

```sh
CAYU_RUN_TOOL_ADMISSION_LIVE=1 PYTHONPATH=src pytest -q tests/runners/test_tool_admission_live.py -k docker
```

Without opt-in, these tests skip. Once opted in, missing configuration or
infrastructure fails qualification rather than being reported as passing or
silently skipped. A skipped or unavailable live test does not satisfy the live
acceptance requirement.

If a binding replaces the factory's runner, the replacement must report the
same admitted candidate. Missing evidence, a changed candidate, insufficient
claims, and expired live observations fail closed before the runner is exposed
to the agent. Cayu evaluates only the selected candidate; admission never
chooses a provider or silently falls back to another environment.

Factories and runners do not authorize themselves. Only the runtime-owned
`EnvironmentLifecycle` can mint the private exposure marker accepted by
runtime model and tool dispatch before downstream provider, runner, workspace,
or tool effects. Runner- or tool-specific admission checks remain defensive
validation and cannot create that marker. Every new or reconstructed
environment used by a run, resume, recovery, or fork traverses the same
selected → preflight → final-evidence → admitted → exposed gate. A same-process
continuation may reuse only its exact process-local exposure authority and
still repeats the dispatch-time structural and freshness check. Factory-backed
environments additionally record allocation or reconnection, and environments
with setup binding record the bound phase.
The durable `environment.lifecycle.transition` events describe those bounded
milestones and unexposed-result release outcomes without publishing commands,
reconnect metadata, credentials, or executable names.

See [Execution admission](runtime-contracts.md#execution-admission) for the
complete capability vocabulary, evidence states, live-proof bounds, structured
refusals, and trusted versus untrusted presets.

## Workspace bindings

A binding subclasses `cayu.environments.WorkspaceBinding` and implements `bind` + `finalize`. `bind`
returns a `BoundWorkspace` (the workspace + runner the tools will use, plus optional
`metadata`/`snapshot`); `finalize` optionally returns a `WorkspaceSnapshot`:

```python
async def bind(self, workspace, runner, *, session_id,
               agent_name=None, environment_name=None, metadata=None) -> BoundWorkspace: ...
async def finalize(self, bound, *, outcome=None, metadata=None) -> WorkspaceSnapshot | None: ...
```

On the returned `BoundWorkspace`, `workspace` is what the tools actually bind to and
`source_workspace` is the original workspace the factory built. They **differ** when a binding
swaps in a copy or a remote view (e.g. `SyncBinding` binds tools to a target while the source
stays durable) and **coincide** for native/local bindings that pass the same workspace through.

Factory-result ownership transfers only when `bind` returns successfully. On a
failed or cancelled bind, the binding must roll back only state it created
during that attempt; Cayu calls the still-unadopted factory result's `release`
callback for its runner and allocation. After success, `finalize` is the sole
lifecycle owner. A binding that replaces the factory runner must retain enough
state to finalize both the source and replacement resources and must not rely on
the factory release callback as a second cleanup path.

The built-in bindings live in `src/cayu/environments/bindings.py`:

| Binding | What it does | Pairs well with |
|---|---|---|
| `NativeBinding` | Pass-through — workspace and runner already share a filesystem; revision observation is explicitly unsupported. `exclusive_writes=True` allows one writer at a time. | `LocalRunner` + `LocalWorkspace`; a Docker bind-mount. |
| `DeterministicWorkspaceBinding` | Native pass-through plus bounded backend-neutral workspace revision observation. | Tests, conformance adapters, and simple workspaces whose public list/read APIs are authoritative. |
| `NoWorkspaceBinding` | Exposes no workspace to the runner (compute-only runs). | Any runner when the agent needs no files. |
| `SyncBinding` | Copy-in on bind, conditional copy-out on finalize. | An ephemeral/remote runner + a `RunnerWorkspace` (Docker, E2B, microVM). |
| `GitRepositoryBinding` | Ensures the workspace has a checked-out repo at a ref and provides bounded read-only HEAD/branch/index/worktree observation (never commits or pushes). | Any runner for code-on-a-branch workflows. |

`SyncBinding` is policy-driven: `sync_back` (`always`/`on_success`/`never`) controls when changed files
are copied back (`on_success` includes a producer whose turn completed with input still queued,
and a turn that completed before an operator's stop of its session,
although its session ends `interrupted` and `finalize` gets that outcome), while `clean_target`, `delete_missing`, `pattern`, `max_files`, `max_file_bytes`,
`max_total_bytes`, `max_archive_bytes`, and `preserve_git_modes` control each copy. The per-transfer
defaults are 100,000 files, 4 GiB of logical file data and 8 GiB for the complete raw tar, including
framing and path metadata. They are ceilings: a transfer measures the files it is about to stage
(`LocalWorkspace` and `RunnerWorkspace` can) and reserves staging capacity for those sizes. A
transfer from a workspace that can't measure reserves for its limits, or for what the staging
capacity holds when the limits are larger, and then copies at most that.

Copy-back sends only what the run changed. Right after copy-in, `SyncBinding` has the target hash
the files it received (SHA-256, size and Git mode, measured where the files live, so no content
moves); copy-back hashes the target again and skips every file whose three still match. A session
that edits two files in a 5,000-file tree copies two files back, plus the files it created, and
deletes the ones it removed. A file changed and then put back byte for byte counts as unchanged;
a mode change counts. Files published by an earlier copy-back pass (`copy_back="after_step"`) are
copied on every later pass rather than compared. The comparison needs a target with
`capture_content_manifest` (`RunnerWorkspace`, and so the Docker, Lambda MicroVM and brokered
sandbox targets) and a finite `max_total_bytes`. When the target can't hash its files, a hash fails
(for example a manifest larger than the listing limit), or the copy-back is a crash recovery, every
target file is copied back as before. `copy_back_scope="all"` asks for that every time. The final
snapshot reports `copy_back_scope` (`changed` or `all`, what was done) and `unchanged_files`. With
`source_conflict_policy="overwrite"`, a skipped file keeps whatever the source holds, so a change
made to it outside the run is no longer overwritten by the copy taken at bind.

`source_conflict_policy` decides what happens when someone else changes the source between copy-in
and copy-back. `"overwrite"` (the binding's default) publishes and deletes regardless, and
`"require_revision"` fails the copy-back if any file that went in changed. With `"writes_win"` the
run's writes replace what is there, and its deletions give way to someone else's write:

- A file the run deleted is deleted only if the source still holds the copy the run was given: the
  same SHA-256 and size, and the same Git mode with `preserve_git_modes=True`. Times don't count.
  Anything else stays, a symbolic link in its place included. The final snapshot always has `kept_files`, the number of files that stayed;
  `kept_paths` names them, and `kept_paths_cut` is `true` when the metadata had no room for all.
- Without `preserve_git_modes`, a file whose mode alone the run changed counts as one it left alone.
  A file the run wrote keeps the mode it has in the source, and a new one gets the source's default,
  so a script that the run made executable arrives without its executable bit. A `RunnerWorkspace`
  can't be a source that keeps modes under this policy: the bind refuses `preserve_git_modes=True`.
- A kept file is no longer the run's. A later copy-back of the same binding doesn't try to delete it
  again; if the run writes the path again, that write is published.
- When something of someone else's keeps a write of the run from its place, the copy-back raises
  `SyncBindingSourceConflictError` before anything changes: a file or a link above the path, files
  or links in a directory at the path, a link there, or a path the source excludes. The same goes for a
  write or a deletion that the source workspace itself would refuse: its permissions don't allow it,
  or, in a `RunnerWorkspace`, the file has several hard links. What can still stop a copy-back
  halfway is what no look ahead can tell: something that changes after it, or a file system that
  runs out of space. A file written after that check raises it
  too when it stops a deletion, by then possibly after others; anything else that gets in the way
  that late fails with the file system's error.

It rests on the target's own hashes, so it needs `copy_back_scope="changed"`, a finite
`max_total_bytes` and a target with `capture_content_manifest`. The source needs
`find_write_obstacle`, an optional `Workspace` method that `LocalWorkspace` and `RunnerWorkspace`
have; a custom workspace adds its own or is refused at bind. A failed hash fails the bind, or
fails the copy-back before it changes the source; so does a target tree larger than the limits.

The comparison and the delete are one step only as far as the source workspace makes them one
(`delete_if_revision`). `LocalWorkspace` does both under its path lock, which every
`LocalWorkspace` on the same machine takes. `RunnerWorkspace` does the same inside its sandbox, and
its bulk write takes the lock for each file. A plain process on that machine (an editor, a script,
`git`) doesn't take it, so what it writes between the comparison and the delete is lost. The lock is
a file in the machine's temporary folder, so neither another machine on the same network disk nor
a container with a temporary folder of its own is held back by it, Cayu or not. A custom workspace promises only what its own `delete_if_revision` does.

`copy_back_pattern` selects what comes back when that isn't what `pattern` sent in. Neither has to
contain the other. Only a file that went in, or that an earlier copy-back of the binding published,
can be deleted, and only one that matches `copy_back_pattern`. A file that never went in but exists
in the source is a conflict under `"require_revision"` and is replaced under the other two. What the
run changed outside the pattern stays in the target; when copy-back hashed the target, the
snapshot's `changed_outside_files` says how many of the files that went in those are. Files the run
created outside it aren't counted. When the run put a file in place of a directory, or a directory
in place of a file, and the pattern leaves out what is in the way in the source, the copy-back is
refused before anything changes. With `"require_revision"`, a source change to any file that went in
is still a conflict, inside the pattern or not, also when another process finishes the copy-back.

Under every policy the copy-back first looks for what would keep a write from its place: a file or a
link above the path, someone else's directory at the path (`"writes_win"` replaces an empty one), or
a link there. With `"require_revision"` also a file at the path of a new file. It then raises
`SyncBindingSourceConflictError` before anything changes. This needs the source's
`find_write_obstacle`; without it the obstacle is met when that path is written. With `"overwrite"`,
a link where the run deleted a file stays and is named in `kept_paths`. A `"require_revision"`
copy-back that another process finishes also checks first that each file holds either the revision
the run was given or what the run has now. When the source has more files than `max_files`, it
checks each changed file on its turn instead.

A copy-back that fails partway can leave some files published. With `"overwrite"` or `"writes_win"` it deletes and
clears directories only once everything it is going to write is staged, so a result over the limits
changes nothing. Between two workspaces without a bulk transfer, and with every limit `None`, it
copies file by file and stages nothing.

The error of a failed copy-back, or its cancellation, carries a note with the files it had already
written, those it had deleted or found already gone, and those it had sent without an answer. The
note names twenty of each at most and counts them all. `SyncBindingSourceConflictError` has the
first two in `applied_paths`, and a note only for the third. A change that an earlier copy-back
had already made isn't in `applied_paths`. A copy-back in one call, as between two
sandboxes, sends all its files at once. When that call fails, also because the source refused one of
them, no file of it has an answer.

A later copy-back of the same binding may delete only what the run was given and what it wrote with
an answer from the source. A change without an answer is settled first, before anything else changes,
by comparing the file in the source with what was sent:

- The same: a file the run was given counts as written. A new file isn't known to be the run's,
  because an equal one may have been there all along. If the run still has it, it is written once
  more. If the run has changed it since, `"require_revision"` fails with that path before anything
  changes, and the other two policies write it. The error names the target workspace, which still
  has the run's version: move the source's file away, or rename or delete the run's, and copy back
  again. That works as long as the target exists: a reused brokered sandbox is destroyed after a
  failed finalization. If the run has dropped it, it stays, and the final
  snapshot has `kept_files`, `kept_paths` and `kept_paths_cut`.
- Different, or gone: a write counts as not sent, and a deletion that left nothing is done. What the
  run was given stays known, so a file it has put back counts as one it left alone.
- The source doesn't show the whole file and its mode: the copy-back fails with an error that names
  the file, and the change stays unsettled. A new file that the run has dropped is only named, also
  when two versions of it were sent without an answer and the source has a file other than the
  later one: it may be the earlier one.

So `"require_revision"` never replaces what someone else wrote, and it reports the run's own write as
a conflict only for a new file that the run has changed since. Another process that finishes the
copy-back from the state saved after the failure does the same.

Copy-in can work the same way for a target that keeps its files between binds, such as a reused
brokered sandbox. With `copy_in_scope="changed"` (the default is `"all"`) the binding has the
target hash what it holds before copying and skips each source file the target already holds with
the same SHA-256, size and Git mode. With `clean_target="always"` the clean removes everything else
and keeps those, so the target still ends up holding exactly the source while only files that
differ cross. When nothing crosses, that measurement also serves as copy-back's baseline, so the
target isn't hashed twice. It needs `source_conflict_policy="require_revision"` (whose observation
hashes the source) and `preserve_git_modes=True`; a target that can't hash itself, or a failed
measurement, gets every file. The bind metadata then reports `copy_in_scope`, `unchanged_files`,
`transferred_files` and `transferred_bytes`; `copied_files` and `copied_bytes` still describe the
whole tree the target holds.

Those per-binding limits are independent of the process-wide staging governor. By default, all
`SyncBinding` instances share a governor with 16 transfer slots and 4 GiB of byte-weighted
working-set capacity. Archives spool to temporary files; the capacity also bounds the one file a
transfer holds in memory at a time. Pass the same `SyncBindingStagingCapacity` instance to a group
of bindings to define another capacity domain (`DockerCodingEnvironmentFactory`,
`DockerCodingBackendOptions` and `SandboxCodingEnvironmentFactory` take `staging_capacity=` too):

```python
from cayu.environments import SyncBinding, SyncBindingStagingCapacity

staging = SyncBindingStagingCapacity(
    max_concurrency=8,
    max_staged_bytes=1024 * 1024 * 1024,
)
binding = SyncBinding(target_workspace=target, staging_capacity=staging)
```

Copying a large tree is mostly Python work: reading and hashing each file and packing the archive.
In a thread it still takes turns with the event loop, so one big copy would slow model streaming and
tool calls for every other session in the process. A `LocalWorkspace` source therefore checks its
files' revisions (`file_identity_reader()`) and packs the archive in helper processes, a batch per
call. Each process starts at most `CAYU_WORKSPACE_TRANSFER_PROCESSES` helpers (default 2), which is
also how many such batches it runs at once; `0` runs them in a thread of the process instead. A
helper starts on first use, is reused, and exits with the process. A custom workspace can offer
the same batched revision reads by returning a `WorkspaceFileIdentityReader` from
`file_identity_reader()`.

Admission reserves the peak archive-plus-transient payload before creating its private spool.
A worker that lost its session doesn't copy back over newer files. Before a copy-back, and again just
before `"overwrite"` or `"writes_win"` changes the first file, the runtime checks in the session's checkpoint that the
copy is still owed. If another worker settled it, this one writes nothing, closes what it holds and
logs a warning that names the session. If another worker has the session now and nothing says how
the copy-back ended, or the store can't be read, it writes nothing and leaves the files where the
session worked. `drain_environment_cleanups()` then returns `False`, `CayuApp.aclose()` isn't
settled, and a warning names the session and the id of the workspace that holds the files: the
target directory's workspace id, or for Docker coding `docker:<container id>:workspace`.

What becomes of kept files depends on whether the session still records that a copy-back is owed:

- It does, for example when only the store was unreachable. Each later drain tries again, the
  session's next turn in this process, once it may start, copies them back before it binds, and
  after the process has ended `CayuApp.recover_incomplete_session(...)` copies them back, as long as the sandbox still
  exists.
- It doesn't, because another worker has settled it, or because nothing was recorded. Cayu won't
  copy these files back, in this process or a later one. To keep them, copy them out by hand (`cp`,
  or `docker cp` from the container) before the session goes on. To drop them, do nothing. Once the
  session has had another turn, the worker lets go of them, with a warning that says so.

A binding that copies back is recorded in the session's checkpoint as soon as it is bound, so the
files of a worker that is killed in the middle of its run aren't lost with it. Recovery ends such a
run and then copies its files back, also when the run was waiting for an approval, an answer or a
wake. If that recovery is itself lost before it has copied them, `reconcile_orphaned_sessions` copies
them back. A run that recovery completes from its records goes on in the sandbox it had. What applies to
each binding:

| Binding | Files of a run whose worker was killed |
| --- | --- |
| `SyncBinding` with a fixed target, `sync_back="always"` | Recovery copies them back. |
| Docker coding, also with deferred materialization | Recovery reconnects to the container and copies them back. Then it removes the container, as at the end of any run. |
| A factory without reconnect metadata, or a brokered sandbox | Recovery can't reach them. An interrupted run owes them until a person copies them out and gives them up with `discard-sandbox`. A failed run ends, and an `environment.binding.finalize_failed` event with `error_type: "WorkspaceOutOfReach"` says that they may be lost. |
| `sync_back="on_success"` | Not copied back, as for any run that didn't complete. |
| `sync_back="never"`, native, Git worktree and shared bindings | Nothing is copied back, so nothing is recorded. |

Letting go doesn't delete files by itself. A target directory keeps them until a session uses it
again, and a binding with a fixed target can be used again right away. A Docker coding container
stays as it is. A sandbox behind managed egress is closed as its run's ending asks: kept if the run
was interrupted and its adapter can keep it, otherwise removed with the files in it.

A turn that starts in a process that still holds files of the session's earlier turn waits until
those are copied back or let go of. Nothing but the sandbox and the source limits that wait; stopping
the turn ends it, and other workers can then use the session.

If they can't be copied back, for example because the container doesn't answer, the turn fails before
it gets a sandbox of its own. The files stay owed, and a later drain or turn in this process tries
again.

If the sandbox is gone for good, for example because someone removed the container, the files can't
be saved, and Cayu never decides by itself to go on without them: recovery fails each time with the
sandbox's own error, and `resume` and `close_session` stay refused. A note on that error, the result
of `recover_incomplete_sessions` and the refusal of `close_session` name the way on.

A target directory can also be there and no longer hold what it held: its disk went with the lost
machine, it was made anew, it was restored in place from an older copy, another bind took it over,
or recovery points at a different directory that shares the same workspace id. Without a proof of
the bound target, that looks like a run that deleted files or made no edits. At bind time,
`SyncBinding` records the target's underlying resource identity (and, for local directories, the
directory's device and inode within the same host and boot) and, on built-in `LocalWorkspace` and
`RunnerWorkspace` targets, writes an internal bind seal into the target itself. The seal is hidden
from workspace listings, tools, Git baselines, and copy-back, stays in place across failed
copy-back retries and crashes before settlement, and is removed only after durable settlement.

Before copying anything back — both on a live worker and during recovery — `SyncBinding` verifies
that proof. If the target's resource identity differs, the directory is missing or was replaced, or
the bind seal belongs to another bind — or is missing during recovery — `SyncBinding` refuses the
copy-back whatever `delete_missing` says, leaves the source untouched, and keeps the files owed
until the original target is back or a person discards the sandbox as below. A run that legitimately
deletes or renames every workspace file through the workspace keeps its bind seal intact, so
copy-back still succeeds.

On a live, non-recovered worker whose target still has the same resource and directory identity, if
the bind seal itself was removed (for example by an in-sandbox `git clean -fdx`), `SyncBinding`
falls back to requiring that at least one copied-in file (or a file/directory swap at one of those
paths) still exists in the target and refuses to delete any copied-in file from the source under
`delete_missing=True`, so an emptied target or an older copy missing copied-in files is still
refused; an older snapshot that retains every copied-in path with stale contents can still overwrite
source files. For custom `Workspace`
implementations without internal bind seals, or when recovering an older marker recorded before
target proofs existed, recovery uses that same copied-file check. With a `copy_back_pattern`, every
file that went in counts, and if the target holds more files than one listing of `max_files` shows,
the check asks for the copied-in files one by one. In that fallback mode, a run that deleted or
renamed every copied-in file is refused until a person copies any needed work out by hand and
discards the sandbox; when nothing went in because the source was empty, copy-back takes what it
finds without deleting anything in the source.

A person gives the files up with `cayu session discard-sandbox SESSION_ID --reason "..."`, or with
`CayuApp.discard_session_sandbox(session_id, reason=...)`. The files are lost, also when the sandbox
could still have given them back, so recover the session first if there is any chance that it can.
The decision is stored before anything else happens: from then on no worker copies those files back,
and if this process is lost, the next recovery finishes the same request, and so does the sweep of
`reconcile_orphaned_sessions`. The sandbox is then removed. One that is gone already counts as removed. If its provider can't be reached, or its
factory has no `reap_allocation`, the session still goes on, and the answer and the history name the
sandbox as possibly still running, for a person to check there. An interrupted session can then be
resumed with a new sandbox or closed; a linked task whose output was lost fails. The history keeps who asked and
why, in the `environment.binding.finalize_failed` event with `error_type` `SandboxDiscarded`.

The same request removes the sandbox that a lost worker left behind a session that has already
failed. `recover_incomplete_session` leaves such a sandbox alone, because its files may be the only
copy, and says in its message that it may still be there.

It is refused while a live worker or a recovery holds the session, and when there is nothing to
discard, which includes a sandbox that is kept on purpose or parked. A worker that still tries
to copy the files back holds the session too, for as long as it runs. `--recover-first` takes the
session over from it and tries once more to copy them back; only if that fails too are they given
up. In Python that is `recover_first=True`. It never takes over a session that is still running.
If recovery doesn't get to try, nothing is given up, and the answer says so. That can be the case for a
sandbox that a lost worker left behind, since nothing may say how to copy its files back. The
request without `--recover-first` removes it.

To keep the owing session as it is and go on beside it, fork it at the end of its transcript without
its checkpoint (`ForkSessionRequest(copy_checkpoint=False, transcript_cursor=...)`). The fork is a
session of its own, starts from the source as it is now, and doesn't owe the lost files.

Two sessions whose bindings use one fixed target directory are kept apart by [one session per synced
workspace](#one-session-per-synced-workspace): while the first still owes files, a turn of the second
is refused and its run fails. Give each session a target of its own, for example with an environment
factory, or recover the first before the second runs. A fork that goes on beside its source counts as
a second session here.

`"overwrite"` can still lose a change that someone else makes to a source file during a copy-back.
That also holds when a worker pauses in the middle of one and goes on after the session has moved to
another worker, and when two workers have both made their last check: they write the same files, and
an edit made between the two writes is lost. Choose `"require_revision"` when anyone but this session
can change the source, because it checks each file as it writes it.

Runner-backed workspaces stream raw tar bytes without whole-archive JSON/base64 copies. Exact
revision-aware fan-out can share one sealed archive while consumers are active; weak identities,
mutable content or executable-mode conflicts, different path/exclusion/mode policies, or different
copy limits never reuse it.
`binding.staging_snapshot()` reports bounded content-free queue, byte, peak, reuse, cleanup, and
wait-duration facts. Durable lifecycle-phase projection remains the responsibility of the
environment progress contract. See the `*_sync_binding_live.py` examples below.

For runtime-managed completed outcomes that require sync-back, finalization is a commit boundary:
the linked task and public session-completed event are published only after the durable source is
updated. A failure leaves a private bounded recovery marker and the retained target generation,
fails the task/session with `workspace_output_committed=false` (`true` when only a later phase,
such as closing the runner, failed after copy-back), and can be retried with
`CayuApp.recover_incomplete_session(...)` after reconnecting the same target. Recovery validates the
binding policy and, when `source_conflict_policy="require_revision"`, the original revision baseline;
it does not repeat model or tool execution.

Completion-critical bindings retain the same durable retry ownership when an
invocation fails or is interrupted. Recovery preserves that original outcome
and retries finalization only; it does not report a successful application result.
Inspect the recovery plan's `environment_recovery.finalization_outcome` alongside
`completion_finalization_pending`. A failed publication or disposal remains pending
until its exact owner settles, including after process restart.

### Shared immutable Docker inputs

Use an immutable input projection for large runtime or support trees that many
Docker environments must read but must never change. Unlike `SyncBinding`, this
path materializes an exact tree once in a private manager store and attaches the
same host object to each container as a read-only bind mount. The mutable
`/workspace` copy-in/copy-back lifecycle remains separate.

```python
from hashlib import sha256

from cayu.environments import DockerCodingEnvironmentFactory, DockerCodingToolchainProfile, ImmutableInputStore, inspect_local_immutable_input
from cayu.runners import DockerImageIdentity
from cayu.workspaces import LocalWorkspace


def identity(label: str) -> str:
    return "sha256:" + sha256(label.encode()).hexdigest()


image = DockerImageIdentity(
    reference="registry.example/coding@sha256:" + ("a" * 64)
)
runtime_compatibility = image.fingerprint
runtime_input = inspect_local_immutable_input(
    "/srv/cayu/runtime-input",
    target_path="/opt/cayu/inputs/runtime",
    policy_fingerprint=identity("runtime-input-policy-v1"),
    runtime_compatibility_fingerprint=runtime_compatibility,
    authorization_scope_fingerprint=identity("tenant-and-purpose-scope"),
)
store = ImmutableInputStore("/var/lib/cayu/immutable-inputs")
factory = DockerCodingEnvironmentFactory(
    source_workspace=LocalWorkspace("/srv/cayu/workspace"),
    toolchain_profile=DockerCodingToolchainProfile(
        profile_id="coding", revision="1", image_identity=image,
        platform_architecture="amd64",
    ),
    immutable_inputs=(runtime_input,),
    immutable_input_store=store,
    immutable_input_runtime_compatibility_fingerprint=runtime_compatibility,
)
```

The projection identity binds the exact file manifest and executable modes,
format version, normalized target, copy limits, policy, Runtime compatibility,
and authorization scope. Sources may contain only regular files and real
directories; symlinks and special entries fail inspection. Targets must be
dedicated paths outside `/workspace`, `/tmp`, `/proc`, `/sys`, and `/dev`, and
must not overlap another immutable or tmpfs target. Keep the source, mutable
workspace, and mode-`0700` store in separate directory trees.

`DockerRunner` accepts only opaque mounts issued by `ImmutableInputStore`. It
verifies the daemon's exact bind-mount inspection and proves that even a root
process cannot create a probe file before it exposes the runner. A successful
workspace finalizer hashes and publishes only `/workspace`, closes the
container, and then releases its durable immutable-input references. Exact
attachment replay, release, orphaned-publication adoption, inspection, and
garbage collection work from a fresh `ImmutableInputStore` instance and do not
depend on process-local counters. `store.inspect()` returns only identities,
logical and physical bytes, counts, reuse, wait reason, and cleanup state; it
never returns file names or contents.

Adapters report `shared_read_only`, `mutable_sync_binding`,
`workspace_materialization`, or `unsupported` through
`input_capability()`. Use `require_immutable_input_projection(...)` to reject
weaker adapters. A bounded mutable copy is accepted only when the application
sets `allow_bounded_copy_fallback=True`; no adapter silently downgrades the
guarantee. Docker reconnect verifies the exact retained container and its
immutable mounts; deterministic attachment replay retains one durable reference
for that same physical container instead of allocating a duplicate.

Attachment ownership follows the allocation lifetime, rather than the session.
Recoverable creation uses Runtime's durable allocation ID; direct `create()`
reserves an incarnation in the shared input store before admitting attachments.
Retries and reconstructed workers retain that identity. After confirmed disposal,
a new allocation for the same session receives distinct attachment ownership and
can reuse the retained bytes. Released attachment tombstones remain terminal even
after collection. Admission cancellation leaves references with the durable
allocation so another worker's replay cannot release them.

For interrupted Docker binding finalization, Runtime checkpoints exact disposal
authority before removing the container. Successful disposal retires the live
reconnect receipt. Recovery finishes any pending exact disposal before requesting
a new allocation; it never substitutes a new container for an exact reconnect.
Use the same managed immutable-input store across cooperating Docker factories.

A `SyncBinding` target plan factory is an identity-resolution boundary, not an
allocation owner: `target_workspace_plan_factory` returns a
`SyncTargetWorkspacePlan` containing an already lifecycle-owned, quiescent
`Workspace`.
Allocation that establishes the target's stable identity belongs in the
surrounding `EnvironmentFactory`. Once that identity exists, attachment or setup
that must mutate the workspace is represented by
`SyncTargetWorkspacePlan(workspace=target, provision=setup)`. Cayu
reserves the source and target pair before invoking `setup`; failed-bind resource
cleanup remains the surrounding `EnvironmentFactoryResult.release` owner's
responsibility.

The legacy `target_workspace_factory` entrance is rejected before its callback
is invoked. Its earlier create-or-attach contract could mutate a target before
Cayu knew the target identity and therefore could not satisfy resource
exclusion.

Two patterns the issue that motivated this guide called out are **not** separate classes:

- **Snapshots** are not a `SnapshotBinding`; they are the `WorkspaceSnapshot` a binding
  returns from `bind`/`finalize`. To restore-before / save-after, write a small custom
  binding — see [`examples/environments/snapshot_restore.py`](../examples/environments/snapshot_restore.py).
  There is no `snapshot()`/`restore()` on `Workspace`; the binding owns that policy so core
  doesn't have to know your snapshot backend.
- **Artifacts** are not a binding; they are a separate concern — attach an `ArtifactStore`
  to the `Environment` and persist selected outputs as artifacts.

### Export locations

`Environment`, `EnvironmentSpec`, `EnvironmentFactory`, `WorkspaceBinding`, `BoundWorkspace`,
`WorkspaceSnapshot`, and the concrete bindings (`NativeBinding`, `NoWorkspaceBinding`,
`SyncBinding`, `GitRepositoryBinding`, `DeterministicWorkspaceBinding`) plus `SyncTargetWorkspacePlan` are available from
`cayu.environments`. Import `Workspace` and `Runner` from their owning packages:

```python
from cayu.environments import WorkspaceBinding, BoundWorkspace, WorkspaceSnapshot
from cayu.workspaces import Workspace
from cayu.runners import Runner
```

## Vendor integrations are recipes, not core

Vendor/filesystem pairs live as example-level recipes that compose the primitives above. The
repository already ships worked, live ones:

- Copy-in/copy-out with `SyncBinding`:
  [`examples/sync_binding_local.py`](../examples/sync_binding_local.py) (local, no runner),
  [`examples/docker_sync_binding_live.py`](../examples/docker_sync_binding_live.py),
  [`examples/e2b_sync_binding_live.py`](../examples/e2b_sync_binding_live.py).
- A custom runner backend (Modal Sandboxes):
  [`examples/modal_runner.py`](../examples/modal_runner.py) and the companion
  [Build a Runner](./build-a-runner.md) guide.

For a new vendor, pick the runner (or build one per *Build a Runner*), pick the binding that
matches how its filesystem relates to the runner (`NativeBinding` if they share files,
`SyncBinding` if you must copy across a boundary, or a custom binding for snapshot/restore),
and wire them in a factory. That combination — not a core-owned matrix — is the extension
point.
