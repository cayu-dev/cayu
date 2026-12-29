# Build a Runner

This is a how-to guide for implementing a custom `Runner` — the component that
executes commands inside a workspace or sandbox — so you can connect Cayu to any
execution platform (a cloud sandbox, a container service, a microVM, a remote
worker). It walks through a working `ModalRunner` ([`examples/modal_runner.py`](../examples/modal_runner.py))
built against [Modal](https://modal.com) Sandboxes, but the contract is the same
for any backend.

The built-in runners (`LocalRunner`, `DockerRunner`, `E2BRunner`,
`LambdaMicroVMRunner`, `KubernetesSandboxRunner`) all implement this same contract;
read their source in `src/cayu/runners/` alongside this guide. The last two drive the
same Cayu command sidecar and share its protocol code; a runner for another platform
that hosts that sidecar can do the same.

If you only want an existing runner's commands to go through your own wrapper
(`sudo` to another user, bubblewrap, firejail, a `docker exec`), you don't need
a new runner; see [Send commands through your own launcher](#send-commands-through-your-own-launcher).

## Send commands through your own launcher

`LaunchedRunner` wraps any runner and rewrites every command before the wrapped
runner sees it. Pass an argv prefix, or a function that takes an `ExecCommand`
and returns the command to run:

```python
from cayu.environments.admission import ExecutionCapabilityClaim
from cayu.runners import ExecCommand, LaunchedRunner, LocalRunner

root = "/srv/review/checkout"

# Run as the unprivileged "sandbox" user. -n fails instead of prompting for a
# password. sudo resets the environment; the command's own variables still
# arrive (see below), but drop --preserve-env if the sandbox user must not see
# the wrapped runner's environment, such as its secret_env.
runner = LaunchedRunner(
    LocalRunner(root),
    ["sudo", "-n", "-u", "sandbox", "--preserve-env", "--"],
)

# Bubblewrap: read-only host, writable checkout, no network, and the sandbox
# dies with the launcher, so LocalRunner can still stop the whole command.
runner = LaunchedRunner(
    LocalRunner(root),
    [
        "bwrap", "--ro-bind", "/", "/", "--bind", root, root,
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--unshare-all", "--die-with-parent", "--",
    ],
    preserve_claims=["confirmed_cancellation", "confirmed_cleanup"],
    claims=[ExecutionCapabilityClaim.declared("deny_by_default_network")],
)


# A function can choose the wrapper per command, for example your own script.
def through_script(command: ExecCommand) -> ExecCommand:
    argv = command.argv if command.kind == "process" else ["bash", "-c", command.shell]
    return ExecCommand.process("/usr/local/bin/run-sandboxed", *argv)


runner = LaunchedRunner(LocalRunner(root), through_script)
```

A prefix goes in front of process commands as they are. A shell command becomes
`[*prefix, "sh", "-c", script]`; pass `shell=("bash", "-c")` to use another
shell. End the prefix with `--`: without it, a command whose first argument
starts with `-` is refused, because the launcher would read it as its own
option (`--bind / /` for bwrap, `-s` for sudo). A function gets a private copy
of the command and may be called more than once for one command (preflight,
then dispatch), so keep it deterministic, and make it keep the command from
passing options to your wrapper.

A command's `env` and `env_remove` never reach the launcher's own process. The
wrapped runner starts the launcher with its own environment, and the command's
variables are applied inside the launcher by `env -u NAME ... -- NAME=VALUE ...`
in front of the command (a function launcher receives that `env` command).
Otherwise a command could set `PATH` to a workspace directory holding a fake
`bwrap`, or `LD_PRELOAD` to a library there, and run code outside the sandbox
before it starts. The values therefore appear in the launcher's argument list;
keep secrets in the wrapped runner's own `secret_env`, which the launcher
inherits. `runner.launch(command, env=..., env_remove=...)` returns the command
the wrapped runner would receive.

Every path built-in tools use goes through the launcher: `exec`,
`exec_redacted`, `exec_stream` when the wrapped runner supports binary streams,
interactive processes when it offers them, and `preflight_exec`, so the wrapped
runner validates the launched command. `LaunchedRunner` doesn't offer durable
command receipts; tools then use the ordinary redacted `exec`, which is
launched too. `exec_system`, which runs Cayu's own control-plane commands such
as a coding sandbox's Git baseline, goes to the wrapped runner unlaunched, so
`LaunchedRunner` declares `system_execution_mode = "separate"`. Native workspace
file capabilities and port forwards are passed through because they run no
command. Closing the `LaunchedRunner` closes the runner it wraps.

Admission evidence covers what runs, not what the wrapped runner would have
run:

- Executables that tools require are probed through the launcher, so a
  launcher that hides `rg` makes `search_text` fail admission instead of failing
  at its first call. Before collection, a snapshot reports them as declared.
- The wrapped runner's negative claims (unsupported, unverified) pass through.
  Each positive claim becomes `unverified` with reason `launcher_unverified`,
  because a launcher can change where and as whom a command runs. For example,
  `LocalRunner` confirms cleanup of its own process group, but `sudo` to
  another user takes the command out of what it can kill.
- `preserve_claims` names capabilities your launcher keeps, and passes the
  wrapped runner's claims for them through unchanged. `claims` adds your own
  declarations for what the launcher provides. Cayu doesn't check either; they
  are your statements, so make them only for what the launcher enforces.
  Live-verified claims are refused because nothing observed them.
- The environment fingerprint changes, and the wrapped runner's image and
  toolchain fingerprints are folded into it instead of passed through.

`LaunchedRunner` is a `Runner`, so it goes anywhere a runner does: an
`Environment`, a binding, or the `runner_factory` of
`LocalWorkspaceEnvironmentFactory`. If you don't need your own wrapper, Cayu's
intended local sandbox is the Docker runner; see
[Choose a sandbox and restrict network access](execution-capabilities.md#choose-a-sandbox-and-restrict-network-access).

## The Runner contract

A runner subclasses `cayu.runners.Runner` and implements one method, `exec`
(`src/cayu/runners/base.py`):

```python
class Runner(ABC):
    isolation: str = "unknown"

    @abstractmethod
    async def exec(
        self,
        command: ExecCommand,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        env_remove: tuple[str, ...] = (),
        timeout_s: int | None = None,
        stdin: str | None = None,
        output_limit_bytes: int | None = DEFAULT_EXEC_OUTPUT_LIMIT_BYTES,
    ) -> ExecResult: ...
```

- `command` is positional; everything else is keyword-only. Match the signature
  and defaults exactly — `ExecCommandTool` calls `exec(...)` with these keywords.
- Set `isolation` to a short label for your backend (`"modal"`, `"docker"`, …).
- Validate each execution request's command text, `cwd`, and `env` / `env_remove`
  structure before resolving secrets or starting external command preparation for that
  request. Command argv/shell and `cwd` text reject NUL and Unicode surrogate code points,
  as do caller-provided environment values; stdin permits NUL but rejects surrogates.
  Snapshot and revalidate enforced backend overlays at the same execution boundary.
  Reject any additional backend-specific transport limitations before dispatch (for
  example, Docker env-file keys use Docker's whitespace/comment grammar, values cannot
  contain line breaks, and complete lines are size-bounded). Override
  `Runner.preflight_exec(...)` with those stricter checks so invocation and managed-runner
  wrappers can reject the request before consulting secret state or admitting workspace
  dispatch; the override must not perform lookup, dispatch, or mutation, and `exec(...)`
  must still revalidate at its own execution boundary. If authentic caller cancellation
  is already pending when preflight rejects, cancellation remains authoritative and the
  invocation wrapper may consult its secret snapshot only to redact the cancellation
  reason; runner `SecretRef` resolution and dispatch remain skipped. Apply validated
  `env_remove` entries after ordinary/injected
  environment construction and before enforced backend overlays.
  This lets trusted built-ins remove ambient variables that would redirect a
  supposedly read-only process while preserving mandatory sandbox networking
  configuration.
- Implement `resolve_cwd()` as an idempotent containment boundary. Relative
  requests resolve beneath `default_cwd`; an absolute input is accepted only
  when it is the runner's own canonical root/child path. In particular,
  `resolve_cwd(resolve_cwd(value))` must equal `resolve_cwd(value)`. A configured
  `CommandPolicy` authorizes that canonical result and `ExecCommandTool` passes
  the same value to `exec(...)`, including the canonical default when the model
  omitted `cwd`. Therefore attaching a command policy requires a runner whose
  resolver accepts its own canonical output on every invocation.
  Revalidate the stored effective default on every call so post-construction mutation
  cannot carry non-portable text into secret lookup or backend preparation.
- Import **`Runner`** and its concrete implementations from `cayu.runners`:

  ```python
  from cayu.runners import Runner
  from cayu.runners import ExecCommand, ExecResult, DEFAULT_EXEC_OUTPUT_LIMIT_BYTES
  from cayu.runners import attach_cancellation_artifacts
  ```

### `ExecCommand` — what you receive

```python
class ExecCommand(BaseModel):
    kind: Literal["process", "shell"] = "process"
    argv: list[str] | None = None    # process form (the safe default)
    shell: str | None = None         # explicit shell script
```

`process` is argv (no shell parsing). `shell` is a script string where quoting and
expansion are intentional. Translate both to your platform:

- Pass every argument on as it is, empty strings included: command-line tools read
  `--tools ""` as a value. Only the first entry, the program, can't be blank.
- If your SDK takes argv natively (Modal), pass `command.argv`
  through and run a `shell` script as `["bash", "-c", command.shell]`.
- If your SDK only takes a command *string* (E2B runs through Bash), quote argv
  with `shlex.join(command.argv)` and pass `command.shell` verbatim. See
  `src/cayu/runners/e2b.py`.

### `ExecResult` — what you must return

```python
class ExecResult(BaseModel):
    stdout: str = ""
    stderr: str = ""
    exit_code: StrictInt = 0
    timed_out: StrictBool = False
    cancelled: StrictBool = False
    stdout_truncated: StrictBool = False
    stderr_truncated: StrictBool = False
    artifacts: list[dict] = Field(default_factory=list)
```

`exec` must **return a real `ExecResult`** (the tool layer does
`type(result) is ExecResult`). A non-zero exit code is **not** an error — put it
in `exit_code` and return normally. Reserve raising for typed runner conditions:
cancellation (below), or a `RunnerUnavailableError` subclass when provider
evidence confirms that the execution environment cannot accept more commands.

### Cancellation

On `asyncio.CancelledError`, stop the running command, attach cleanup diagnostics
with `attach_cancellation_artifacts(exc, artifacts)`, and re-raise the original
exception. Do not swallow or replace it.

Cleanup evidence uses the canonical `cayu.runner_cleanup.v1` status values.
Use `status="completed"` only after the selected `kill_command` or
`kill_sandbox` boundary positively completed. `failed`, `timeout`,
`unsupported`, and `skipped` do not prove that workspace mutation stopped. If
cleanup is still owned asynchronously, report `status="deferred"`, implement
`await_pending_command_settlement()`, and declare
`pending_command_settlement_cancellation_safe = True` on the exact runner class
only when cancelling that waiter stops observation without cancelling or
releasing the underlying cleanup owner.

### LocalRunner interruption evidence

On POSIX, `LocalRunner` reports completed command cleanup only after killing its
owned process group, observing that the group is gone, reaping the direct child,
and settling stdin/stdout/stderr with consumed output EOF and no observed I/O
failure. Timeout results carry the receipt in `ExecResult.artifacts`;
cancellation carries it on the original `CancelledError`. A registered native
`workspace_mutation=True` tool can then use supported workspace operations in
`finally` to remove its exact invocation-owned temporary files. A completed
cleanup receipt proves quiescence within this process-group boundary, not command
success or rollback of filesystem effects. Timeout and cancellation retain their
original outcome.

Local execution is not process containment: commands must keep descendants in
the owned group. Processes deliberately escaping that group and closing inherited
pipes cannot be tracked by this boundary; use a containing runner for such work.
An escaped descendant retaining a pipe, an unconfirmed kill, or failed I/O
shutdown cannot receive a completed receipt. LocalRunner keeps cleanup owned
through repeated cancellation and blocking stream I/O; it does not publish a
successful receipt while cleanup is pending. Unproven interruption closes its
exec lane and native mutation access remains fail-closed. Windows tree cleanup
still runs, but does not supply the POSIX proof required for a completed receipt.

## Build a ModalRunner, step by step

Follow [`examples/modal_runner.py`](../examples/modal_runner.py).

1. **Lazy-import the SDK.** Modal is not a Cayu dependency, so import it lazily so
   the module imports even when `modal` is absent — and let tests inject a fake:

   ```python
   def _modal_module(module=None):
       if module is not None:
           return module
       try:
           return importlib.import_module("modal")
       except ModuleNotFoundError as exc:
           if exc.name != "modal":
               raise
           raise RuntimeError("ModalRunner requires the optional modal package. ...") from exc
   ```

   This mirrors `_e2b_module()` in `src/cayu/runners/e2b.py`.

2. **Subclass and translate.** Set `isolation = "modal"`, validate
   `type(command) is ExecCommand`, resolve relative or already-canonical `cwd`
   to an absolute in-root path, and build argv (`process` → `argv`; `shell` →
   `["bash", "-c", script]`). Reject every absolute path outside the runner root.

3. **Run it on the platform.** Modal's `exec` takes a plain `env` dict directly
   (it also accepts a native `timeout=` and a `secrets=` list) — passing the
   resolved `env` is the `ExecCommand` → SDK translation point:

   ```python
   process = await self._sandbox.exec.aio(*argv, workdir=working_dir, env=environment)
   ```

   (Modal's own guide demonstrates env via `secrets=[modal.Secret.from_dict(env)]`; the
   `env=` parameter in the API reference is equivalent and simpler, so we use it.)

4. **Capture output with truncation.** Set `stdout_truncated` / `stderr_truncated`
   and decode bytes with `errors="replace"` so non-UTF-8/binary output never
   crashes you (the example's `_truncate` accepts `bytes | str`). **The contract
   expects `output_limit_bytes` to bound capture *inside* the runner** so a command
   can't exhaust memory before the result is built. The example reads *all* output
   and truncates the final string — simple, but **not memory-safe for unbounded
   output**. A production runner streams into a bounded buffer (`RedactedOutputCapture`,
   used by `e2b.py`), which also lets partial output **survive a timeout** and —
   for OS-pipe backends — lets you read stdout/stderr **concurrently**
   (`asyncio.gather`) to avoid a full-pipe deadlock. (Modal's streams are
   network-buffered, so the example reads them sequentially — and because it reads
   *before* `wait()` returns, partial output survives a command timeout.)

5. **Enforce timeout and cancellation.** Prefer your platform's *native* command
   timeout so one slow command doesn't destroy shared state: the example passes
   Modal's `exec(..., timeout=timeout_s)` (bounded server-side). At the deadline Modal
   kills the command and `wait()` returns `-1` with the partial output still readable,
   which the example maps to `ExecResult(timed_out=True, exit_code=-9, ...)` (keeping the
   partial output) **without** tearing down the sandbox. On `asyncio.CancelledError`,
   **re-raise the original cancellation**; *there*
   the example does terminate the sandbox, because Modal has no per-command kill
   (`ContainerProcess` has no `terminate`) — and it **bounds** that cleanup so a
   hung terminate can't make cancellation hang, attaching a `cayu.runner_cleanup.v1`
   diagnostic. A backend with a real per-command kill should stop just the command
   (the built-in runners do this via their cleanup-policy path).

6. **Return** a real `ExecResult` with the captured stdout/stderr/exit code.

## The secret-injection gotcha

**Runners never receive a vault or secret references — only a plain, already
resolved `env: dict[str, str]`.** Two rules follow:

- **Never inherit the host process environment.** The built-in sandbox runners
  call `copy_runner_env(env, inherit_env=False)`, so host secrets (your API keys,
  cloud credentials) never leak into the sandbox. Build the child env from the
  explicit `env` only, as the example's `_copy_env` does.
- **Secret resolution happens at the environment/vault boundary — it is the
  app's responsibility, not something the runtime does for command execution.**
  Cayu's secret machinery (`SecretRef`, `Vault`, `Environment.resolve_secret`)
  lives on the `Environment`. Note that the built-in `ExecCommandTool` forwards the
  **plain `env` from its tool arguments** straight to `runner.exec` — it does
  **not** itself resolve `SecretRef` into runner env. An app that wants secrets in a
  command's environment resolves them at the environment/vault boundary and passes
  the resolved values in. Either way, do **not** add a vault parameter to your
  runner — that breaks the `Runner` contract and the substitutability the tool layer
  relies on.

Keep model-provider credentials in a separate authority domain. Registering a
`ModelProvider` must never populate runner `env`, `secret_env`, a workspace,
mount, environment-factory request, or reconnect record. Provider credentials
authorize the trusted Cayu process to call the model; workload credentials are
separately and deliberately delivered through the existing credential modes.

Apply the same rule to every runner helper subprocess. A local CLI or sidecar
launcher used to create, reconnect, inspect, cancel, or clean up a sandbox must
receive an explicit operational environment allowlist. Do not copy the whole
parent environment merely because the helper itself is trusted. Creation and
reconnect paths must also make mounts explicit: never mount `CAYU_HOME`, the
host home, or a provider auth-store path by default.

`DockerRunner` follows that rule with a fixed default Docker CLI allowlist.
Private-registry credential helpers that need additional ambient host variables
must opt in by name, for example
`docker_cli_env_allowlist=("AWS_PROFILE",)`. These are trusted host-side grants:
the values are read from the host environment for Docker CLI operations and are
never added to the container command's environment. Do not populate this
allowlist from model-controlled input. ECR, GCR, rootless-Docker, and desktop
credential helpers may require different names, so grant only the variables
required by the configured helper. Pass the same argument to
`DockerEgressAdapter` when virtual egress creates or prepares the Docker
workload.

Docker exec transport admits at most 64 KiB per encoded argument (including its
terminator) and 128 KiB in aggregate (including argument pointer overhead).
The shell supervisor quotes the command once and forwards it through positional
arguments; it does not consume command stdin. Commands over these limits raise
a bounded `ValueError` before Docker dispatch. A local exec `E2BIG` refusal also
leaves the runner reusable without guest cleanup. Other transport failures and
cancellation still require guest settlement; a launch-phase diagnostic alone is
not proof of non-dispatch.

Also avoid baking long-lived secrets into the sandbox image or a persistent
sandbox env, where they outlive the command and may be exfiltrated by sandboxed
code. Modal's own guidance is explicit: never put secrets inside a sandbox. For
credential brokering that keeps secrets off the sandbox entirely, see:

- [Virtual egress](virtual-egress.md) — Cayu's maintained credential-broker contract for keeping provider credentials outside the runner
- [Modal Secrets](https://modal.com/docs/guide/secrets)
- [Infisical Agent Vault](https://infisical.com/blog/agent-vault-the-open-source-credential-proxy-and-vault-for-agents) — open-source credential proxy; recommended for platforms without built-in proxy support
- [IETF CB4A draft](https://www.ietf.org/archive/id/draft-hartman-credential-broker-4-agents-00.html) — emerging credential-brokering standard

## Testing pattern

Mock the platform SDK — never hit the real service in unit tests. Construct the
runner with a **fake sandbox** and drive `exec()`; the SDK module is only needed
by `create()`, which takes a `modal_module=` injection hook (mirroring
`e2b_module=` on `E2BRunner.create`), so you never monkeypatch `importlib`:

```python
# FakeSandbox.exec records its call and returns stdout="abcdef".
sandbox = FakeSandbox(stdout="abcdef")
runner = ModalRunner(sandbox)
result = await runner.exec(
    ExecCommand.process("echo", "abcdef"), cwd="src", env={"VISIBLE": "1"},
    timeout_s=5, output_limit_bytes=3,
)
assert sandbox.exec_calls[0]["argv"] == ["echo", "abcdef"]
assert sandbox.exec_calls[0]["workdir"] == "/workspace/src"
assert sandbox.exec_calls[0]["env"] == {"VISIBLE": "1"}   # no host env leaked in
assert result.stdout == "abc" and result.stdout_truncated is True
```

Assert: command translation (argv/workdir/env recorded by the fake), output
truncation, the no-host-env-leak rule (a host env var you set is absent from the
forwarded env), timeout → `timed_out=True`, and cancellation → the original `asyncio.CancelledError`.
`tests/runners/test_e2b.py` is a full worked example.

For a credential-boundary regression, use
`cayu.testing.base.verify_provider_credential_isolation(...)`. Install unique host
canaries for provider keys, auth-store tokens and paths, account identifiers,
and authorization headers; pass unrelated operational values and an intentional
workload credential as positive controls; then run the probe through create and
supported reconnect paths. The verifier inspects raw results before redaction
and emits only content-free evidence. Unit tests should inject fake SDKs so
optional runner packages and live credentials are not required.

The guest used by this verifier must provide `python3`. A missing interpreter is
a failed verification, not evidence of credential isolation. The probe also
fails closed when its bounded filesystem scan is incomplete; use declared,
focused guest auth-search roots rather than scanning a populated dependency
tree.

The probe checks what the guest's own user can reach. A well-known path inside a
directory that user cannot enter, such as `/root` for a non-root guest, counts as
absent, whatever Python version the guest has. The working directory is checked the
way the guest reaches it, even below such a directory. A search root you declare must be
reachable, or the scan is incomplete and verification fails. If the guest can gain
another user's access, for example through `sudo`, also run the probe as that user.

## Registration

A runner attaches to an `Environment` (which validates
`isinstance(runner, Runner)`), and the environment registers on the app:

```python
from cayu import CayuApp
from cayu.environments import Environment, EnvironmentSpec

runner = await ModalRunner.create(app=modal_app, image=modal.Image.debian_slim())
app = CayuApp()
app.register_environment(Environment(EnvironmentSpec(name="modal"), runner=runner), default=True)
```

Any agent in that environment whose tools include `ExecCommandTool` then runs its
commands through your runner.

A built-in runner registers the same way. For example, `KubernetesSandboxRunner`
attaches to a sandbox pod that a control plane created, with the sidecar in
Kubernetes mode:

```python
import ssl

from cayu.runners import KubernetesSandboxRunner

runner = KubernetesSandboxRunner(
    endpoint="https://sandbox-1.example.test:8080",
    token=read_sidecar_token,  # str, or a sync or async callable returning it
    sandbox=("sandboxes", "sandbox-1"),
    # Trust only this sandbox's own self-signed certificate, issued for its Service name.
    verify=ssl.create_default_context(cadata=sandbox_certificate_pem),
)
app.register_environment(Environment(EnvironmentSpec(name="sandbox"), runner=runner))
```

A runner that ships inside Cayu is also registered for conformance: add it to
`REGISTRATIONS` in `tests/runners/test_runner_conformance.py` (a test fails when an
exported runner is missing), declare each capability as supported or not
applicable with a reason, and give it a probe for each supported optional
capability.

## Extension seams (experimental)

Cayu's own sandbox runners share cleanup, redaction, and validation helpers. The
modules below publish those same objects so an adapter shipped as a separate
package does not need to import private `cayu.*._module` paths.

**Compatibility.** Everything in this section is experimental. Names and
signatures may change between Cayu releases until the supported extension
contract and its compatibility tiers are defined. Pin the Cayu versions you
test against.

### Adapter identity registry

Runner diagnostics (`cayu.runner_execution_error.v1`, `cayu.runner_unavailable.v1`)
and cleanup receipts (`cayu.runner_cleanup.v1`) are durable, so Cayu publishes
only adapter names and exception class names it trusts. Unregistered adapter
names become `"unknown"` and unregistered exception classes become
`"Exception"`. To have your runner's `isolation` label and your SDK's error
classes appear in that evidence, register them once, explicitly, when your
package is composed into the application:

```python
from cayu.extensions.runners import register_runner_adapter_identity

register_runner_adapter_identity(
    "modal",
    trusted_error_types=("SandboxTerminatedError", "ExecTimeoutError"),
)
```

- The name must be a lowercase ASCII slug (letters, digits, single hyphens,
  starting with a letter, at most 63 characters) and cannot be `"unknown"`.
  Error types are Python class-name identifiers (at most 128 characters, at most
  64 per adapter). Only the bare class name is ever published, never messages.
- Registration is process-wide and permanent. Repeating an identical
  registration returns the existing `RunnerAdapterIdentity`; registering the
  same name with a different error-type set raises `ValueError`. Built-in
  identities (`docker`, `e2b`, `kubernetes-sandbox`, `lambda-microvm`, `local`) are
  pre-registered and cannot be widened.
- `registered_runner_adapter_identities()` returns a read-only snapshot.
- Cayu never discovers adapters automatically (no entry points). An adapter
  that is not registered keeps working; its diagnostics are just anonymous.

### `cayu.extensions.runners`

| Name | Purpose |
| --- | --- |
| `cleanup_runner_command_with_diagnostic` | One bounded `kill()` of a command handle (`"command"`) or sandbox (`"sandbox"`), or a skipped receipt (`"none"`); returns a `RunnerCleanupResult` with a `cayu.runner_cleanup.v1` artifact. Only an awaited, non-`False` kill is `completed`. `"command_or_sandbox"` tries the command handle and, unless that completes, records its artifact in `preceding_artifacts` and kills the sandbox; each phase gets the full timeout. |
| `RunnerCleanupResult`, `RUNNER_CLEANUP_ARTIFACT_TYPE` | Cleanup receipt container and its artifact type string. Report `result.artifacts`, which includes preceding phases. |
| `validate_runner_cleanup_policy`, `validate_cancel_timeout`, `DEFAULT_RUNNER_CANCEL_TIMEOUT_SECONDS` | Constructor validation for `cancellation_cleanup` / `timeout_cleanup` and `cancel_timeout_s` (default 5 seconds). Pass `allow_sandbox_fallback=True` to accept `"command_or_sandbox"`, and only when your handle's `kill()` returns success solely after confirming that the command's whole process tree exited, from evidence the command cannot write (not a guest state file or acknowledgement it could forge). Bound settlement observation by twice `cancel_timeout_s` for that mode. |
| `RedactedOutputCapture` | Streams output through a `SecretRedactor` into a bounded head, counting original bytes and reporting truncation. |
| `redact_completed_exec_result` | Redacts and bounds a complete `ExecResult`. |
| `validate_timeout`, `validate_output_limit`, `validate_stdin` | The `Runner.exec` argument rules for `timeout_s`, `output_limit_bytes`, and `stdin`. |
| `copy_runner_env`, `remove_runner_env` | Validated environment construction; pass `inherit_env=False` so no host variable reaches the sandbox, then apply `env_remove`. |
| `copy_exec_command` | Detached, revalidated `ExecCommand` snapshot. |

The policy constants and `RunnerCleanupPolicy` type remain in `cayu.runners`.

### `cayu.extensions.egress`

For runners that pair with a remote virtual-egress adapter (see
[Virtual egress](virtual-egress.md)):

| Name | Purpose |
| --- | --- |
| `prepare_exposed_proxy_binding` | Starts a session proxy listener, exposes it through a `ProxyExposure`, and returns an `EgressBinding`. Teardown revokes grants before releasing the exposure and listener; failed preparation rolls back the same way. |
| `ProxyExposure`, `ExposedProxy` | The exposure protocol and its result (`credentialless_isolated` must be asserted for credentialless routes). |
| `ProxyServerFactory`, `DEFAULT_PROXY_SERVER_FACTORY` | Injectable proxy listener constructor. |
| `run_setup_commands`, `DEFAULT_REMOTE_SETUP_COMMAND_TIMEOUT_SECONDS` | Runs the request's setup commands through `Runner.exec_system`, each bounded by `request.setup_command_timeout_s` (the factory's `setup_command_timeout_s`, default 300 s). A failure ends with a masked tail of the command's output. |
| `SandboxEgressAdapter.supports_setup_files` | Class attribute defaulting to `False` on `SandboxEgressAdapter`. Set it to `True` on an adapter that stages `request.setup_files` (for example by calling `run_setup_commands`, which writes `request.setup_files` through `Runner.exec` as the sandbox user before running `request.setup_commands` and skips nothing silently); `VirtualEgressEnvironmentFactory` refuses `setup_files` at construction for adapters that leave it `False`. |
| `run_enforcement_preflight` | In-guest probe proving brokered reachability and direct-egress denial; returns the observation time. |
| `virtual_egress_execution_capability_evidence` | Builds `ExecutionCapabilityEvidence` for an enforced virtual-egress runner with strictly typed inputs. |

### Runner lifecycle hooks

The built-in sandbox runners manage their exec fence through these protected
`Runner` methods. Subclasses may use them as part of the experimental extension
contract; keep the leading underscore, and do not override them.

- Call `_ensure_exec_open()` at the start of `exec` so a closed, closing,
  fenced, or poisoned runner refuses new commands.
- `_close_exec(reason)` fences the exec path. `reopen_exec()` (which calls
  `_open_exec()`) clears that fence unless the runner is poisoned, closing, or
  still settling command cleanup.
- `_poison_exec(reason=None)` fences the exec path permanently. Use it when
  cleanup cannot prove that an interrupted command stopped.
- `_settle_command_cleanup(operation, *, adapter, timeout_s, policy, cancellation=None)`
  runs your cleanup coroutine factory in a shielded task and keeps new commands
  fenced until it settles. `timeout_s` bounds observation, not the cleanup
  itself: a timed-out cleanup keeps running and the runner is poisoned. It
  applies the result with `_apply_cleanup_result` and, when given the caller's
  `cancellation`, re-raises it with the cleanup artifacts attached.
- `_apply_cleanup_result(result)` closes the exec path when
  `result.close_runner` is set, marks the runner closed after a completed
  `kill_sandbox`, and poisons it after any `kill_command` that is not
  `completed` or `deferred`, or any `kill_sandbox` that is not `completed`.
- `_record_loss(reason)` records why the runner's execution resource is gone,
  as a short lowercase code with no provider text (the built-in runners use
  `container_missing`, `container_not_running`, `container_removed`,
  `docker_daemon_unavailable`, `sandbox_disk_full` and `lease_lost`). The first
  call wins. When a closed or poisoned runner has a loss reason, the admission check before the
  next model step refuses it with `reason_code="runner_lost"`, `cause_code` set
  to that reason, and `cause_event_seq`/`cause_event_id` pointing at the runner
  event after which Cayu first saw the runner terminal. Read it with the public
  `loss_reason` property. A runner without one is refused as `runner_closed` or
  `runner_poisoned`, as before.

## Checklist

- [ ] Subclass `cayu.runners.Runner`; set `isolation`.
- [ ] Register the `isolation` label (and any SDK error class names) with
      `register_runner_adapter_identity` if diagnostics should name your backend.
- [ ] Match the exact `exec` signature/defaults; validate `type(command) is ExecCommand`.
- [ ] Translate `process` (argv) and `shell` (script) commands.
- [ ] Enforce `timeout_s` → return `ExecResult(timed_out=True, exit_code=-9)` (the
      built-in sandbox runners' timeout convention).
- [ ] On `asyncio.CancelledError`, terminate the command, attach diagnostics, and re-raise the original exception.
- [ ] Truncate stdout/stderr to `output_limit_bytes`; set the `*_truncated` flags.
- [ ] For OS-pipe backends, read stdout/stderr concurrently and buffer incrementally
      (preserves partial output on timeout; avoids pipe deadlock).
- [ ] Capture stderr separately; never raise on a non-zero exit — return it in `exit_code`.
- [ ] Build the child env from the explicit `env` only — no host-env inheritance.
- [ ] Give runner helper subprocesses an explicit operational env allowlist.
- [ ] Mount no host home, `CAYU_HOME`, or provider auth-store path by default.
- [ ] Exercise `verify_provider_credential_isolation` with positive controls.
- [ ] Resolve secrets at the environment/vault boundary, not in the runner.
- [ ] Resolve relative `cwd` beneath `default_cwd`; accept only contained
      canonical absolute values; reject outside/escaping paths.
- [ ] Keep `resolve_cwd()` idempotent so policy-authorized canonical paths execute
      unchanged.
- [ ] Lazy-import the optional SDK with an injectable module hook for tests.
- [ ] Return a real `ExecResult`.
- [ ] For a runner shipped in Cayu: export it from `cayu.runners`, add its
      `isolation` label to the built-in adapter identities, and register it in the
      runner conformance suite.
