# Running untrusted code

Use this guide when an application runs code it did not write: a repository's
tests, a model-authored script, a dependency's install hooks. Do not build your
own `docker run` wrapper or allowlisting proxy; Cayu has both parts.

## Choose the path

- **Local development:** a hardened Docker container with virtual egress. The
  container runs as a non-root user with a read-only root, no capabilities,
  no-new-privileges and pid, memory and CPU limits, and it can reach only the
  hosts you allowlist. It still shares the host kernel (the Docker Desktop VM on
  a laptop), so a kernel or Docker escape reaches that host. Use it for code
  whose risk you accept on that machine.
- **Self-hosted production on AWS, or code you treat as hostile:**
  `SandboxCodingEnvironmentFactory` with `LambdaMicroVMEgressAdapter` (its
  default `metadata_isolation="required"`). Each session gets its own Lambda
  MicroVM, and it is the composition that satisfies
  `ExecutionRequirements.untrusted()`. It needs your own AWS permissions. See
  `cayu guide docs/environment-factories#coding-in-a-cloud-sandbox`.
- **An Agent deployed on Cayu Cloud:** `BrokeredSandboxCodingEnvironmentFactory`
  (below). The Agent holds no cloud permission, so it can't use the self-hosted
  path; Cloud allocates, leases and destroys the sandbox for it.

Docker never satisfies `ExecutionRequirements.untrusted()`, hardened or not. Do
not drop that requirement to make admission pass for hostile workloads.

## Hardened Docker with allowlisted egress

Install `cayu[egress]`. This runs a repository's tests in a hardened container
that can reach only the Python package index:

```python
import asyncio

from cayu.egress import (
    ApprovedEgressDestination,
    BrowserEgressPolicy,
    VirtualEgressEnvironmentFactory,
)
from cayu.egress.docker_adapter import DockerEgressAdapter
from cayu.environments import EnvironmentFactoryRequest
from cayu.runners import DockerWorkloadRestrictions
from cayu.runners.base import ExecCommand

HOSTS = ("pypi.org", "files.pythonhosted.org")

factory = VirtualEgressEnvironmentFactory(
    policies={"pypi": BrowserEgressPolicy(name="pypi", allowed_hosts=list(HOSTS))},
    approved_destinations=[
        ApprovedEgressDestination(destination=host, policy_name="pypi") for host in HOSTS
    ],
    adapter=DockerEgressAdapter(workload_restrictions=DockerWorkloadRestrictions()),
    image="python:3.12-slim",
    browser_max_response_bytes=256 * 1024 * 1024,
)


async def run_tests(repo_tar_base64: str) -> str:
    request = EnvironmentFactoryRequest(
        session_id="tests-1", agent_name="tester", environment_name="sandbox"
    )
    environment = (await factory.create(request)).environment
    runner, binding = environment.runner, environment.binding
    bound = await binding.bind(
        None,
        runner,
        session_id=request.session_id,
        agent_name=request.agent_name,
        environment_name=request.environment_name,
    )
    outcome = "failed"
    try:
        await runner.exec(
            ExecCommand.process(
                "sh", "-c", "mkdir -p /workspace/repo && base64 -d | tar -xf - -C /workspace/repo"
            ),
            stdin=repo_tar_base64,
            timeout_s=120,
        )
        result = await runner.exec(
            ExecCommand.bash(
                "cd /workspace/repo && python -m venv /workspace/venv && "
                "/workspace/venv/bin/pip install -q --no-cache-dir --cert /etc/cayu/ca.pem "
                "-r requirements.txt pytest && "
                "/workspace/venv/bin/python -m pytest -q -p no:cacheprovider"
            ),
            timeout_s=900,
        )
        outcome = "completed"
        if result.stdout_truncated:
            raise RuntimeError("The test output was cut; run fewer tests at a time.")
        return result.stdout
    finally:
        await binding.finalize(bound, outcome=outcome)
```

`exec` cuts stdout and stderr at `output_limit_bytes` each (1 MiB by default) and
leaves the exit code unchanged, so cut output can come with exit code 0. Check
`stdout_truncated` before trusting `stdout`, as above. `exit_code` says whether the
tests passed.

What the container can and cannot do:

- It runs as UID/GID 1000. `/workspace` (256 MiB) and `/tmp` (64 MiB, with
  `HOME` at `/tmp/cayu-home`) are the only writable places, so install packages
  into a virtual environment under `/workspace`. Change the sizes, limits and
  mounts with `DockerWorkloadRestrictions` fields. A `DockerTmpfsMount` you
  pass replaces the defaults, so keep `/tmp`; mounts may be listed in any order.
  A mount you add is `noexec` unless you set `noexec=False`, which the default
  `/tmp` and `/workspace` mounts do; set it when the mount holds a virtual
  environment or anything else that must run.
- Memory is limited to 512 MiB by default (`memory_bytes`), and files written
  to the tmpfs mounts count against it. Keep `memory_bytes` well below the
  memory the Docker engine itself has: the Docker Desktop VM's size on a laptop,
  or the outer container's limit when the engine runs inside a container. If the
  limit is above that, a test that allocates too much can get the engine, or
  your own app, killed by the out-of-memory killer instead of failing the
  sandboxed process alone.
- Its only network is an internal Docker network whose one exit is Cayu's
  broker. Requests to allowlisted hosts go through the `HTTPS_PROXY` Cayu sets.
  Everything else fails: direct IP connections, cloud metadata, the network's
  gateway address and any other address of the Docker host, so services that
  listen on all of the host's interfaces are out of reach. The network gives
  the host no address, and the guest has no route off it and no IPv6 address.
  Trust the per-session CA at `/etc/cayu/ca.pem` (`SSL_CERT_FILE`,
  `REQUESTS_CA_BUNDLE` and `NODE_EXTRA_CA_CERTS` already point to it).
- Host files are not mounted unless you pass `host_workspace_path`.
- `setup_commands` run as the same restricted user, not root. Bake system
  packages into the image.
- When you cannot build a custom image (for example, on a catalog image where
  the egress policy denies package indexes), pass `setup_files` on
  `VirtualEgressEnvironmentFactory`: a mapping of paths relative to the sandbox
  working directory to `bytes` or host `Path` files (such as a hash-locked
  `requirements.txt` and pre-downloaded wheels). Cayu writes them into the
  working directory as the sandbox user after the network is up and before the
  first setup command runs, so `setup_commands` can install them offline with
  `pip install --no-index --require-hashes`; they stay in the sandbox
  afterwards and the egress policy does not change. `setup_files` cannot be
  combined with `host_workspace_path` or `host_workspace_path_factory`.
- The runner also has `exec_stream` for binary stdin and stdout (for example a
  tar of the repository), and `runner.name` is the container's name.
- Each session also starts a small sidecar container that links the internal
  network to the broker. Its image is `DEFAULT_SIDECAR_IMAGE` from
  `cayu.egress.docker_adapter`, an `alpine/socat` image pinned by digest, and
  Docker pulls it on first use. On a host without registry access, pull it
  beforehand, or push it to your own registry and pass that reference as
  `DockerEgressAdapter(sidecar_image=...)`:

  ```sh
  docker pull "$(python -c 'from cayu.egress.docker_adapter import DEFAULT_SIDECAR_IMAGE; print(DEFAULT_SIDECAR_IMAGE)')"
  ```

Before the runner is returned, Cayu inspects the live container and fails
closed, removing it, if any declared control is missing. It also checks that
the egress network is internal, has IPv6 off and sets the bridge option
`com.docker.network.bridge.inhibit_ipv4`, which keeps the Docker host off the
network. Then it probes from the guest's network namespace that nothing answers
at the addresses the host would hold, and fails the same way if something does.
Docker 27 still lists a gateway for the network in `docker network inspect`;
that is expected, and the probe decides.

Supported engines: Docker Engine 27.5 or later, on Linux or in Docker Desktop.
Cayu has been checked on Docker Engine 27.5.1 on Linux and on Docker Desktop
with Engine 29.8.2; 28.x has not been tested. An engine that ignores the option
gives the host an address on the network, and the runner is refused with
`egress_host_reachable`. Admission evidence for
the environment then reports `guest_privilege_containment` and
`unprivileged_guest` as available, `deny_by_default_network` and
`brokered_egress` from the egress adapter, and `untrusted_code_isolation` as
unsupported because of the shared kernel.

### Inconclusive admission and upstream failures

`admission_probe_timed_out` means the Docker probe exceeded its observation
window. `admission_probe_completion_unverified` means Cayu did not receive an
exact guest completion receipt, for example after a Docker transport failure
or truncated output. Neither result proves that the host is reachable. Cayu
refuses the allocation and retains cleanup authority; do not use the runner or
disable verification. Wait for cleanup to settle before retrying allocation.
If it recurs under concurrent builds or tests, inspect the engine's load and
logs. The exception notes report transport status without exposing probe output.

A broker HTTP 502 is a separate upstream failure, not an admission failure.
Inspect the broker's error code and egress audit events before deciding whether
to retry. An interrupted upstream request may already have reached its target;
retry only idempotent operations or ones whose outcome you have reconciled.
Reducing concurrent setup work can help diagnose engine contention, but Cayu
does not impose a universal application concurrency limit to hide it.

## On Cayu Cloud

Cloud gives an Agent's processes `CAYU_CLOUD_API_URL`,
`CAYU_CLOUD_APPLICATION_ID` and `CAYU_CLOUD_SANDBOX_TOKEN` where the install
runs a sandbox broker. `BrokeredSandboxCodingEnvironmentFactory` (in
`cayu.sandbox_broker`) uses them to get one sandbox per session:

```python
from cayu.sandbox_broker import BrokeredSandboxCodingEnvironmentFactory, SandboxBrokerClient
from cayu.workspaces import LocalWorkspace

factory = BrokeredSandboxCodingEnvironmentFactory(
    broker=SandboxBrokerClient.from_env(),
    source_workspace=LocalWorkspace(checkout_path, workspace_id="project"),
    egress="none",  # or "allowlist" with egress_hosts=[...], or "public_web"
)
```

`egress="none"` and `egress="allowlist"` (only the listed HTTPS hosts,
through Cloud's logging proxy) give `deny_by_default_network` when the
sandbox record carries the guarantee behind it (`egress_deny_by_default`
from guarantees version 2), so either can satisfy
`ExecutionRequirements.untrusted()`. `public_web` never does. Catalog images
(`coding-python`, and `coding-agents` where offered) don't contain your
project's dependencies; `workspace_setup_commands` can install them after
copy-in, with an allowlist naming the package index. A coding app built with
`cayu new --preset coding` instead picks Docker locally and the broker on
Cloud with `select_coding_backend`, using one toolchain profile on both. See
`cayu guide docs/environment-factories#coding-in-a-sandbox-brokered-by-cayu-cloud`
for leases, copy limits and toolchain profiles in brokered sandboxes.

## Run a reviewed script and get its files back

An Agent that reads a service through fixed scripts you reviewed, instead of
code the model writes, can run one with `run_sandbox_script`:

```python
from cayu.workspaces import SandboxScript, run_sandbox_script

script = SandboxScript(
    source=(scripts / "list_invoices.py").read_text(),
    name="list_invoices.py",
    modules={"paging.py": (scripts / "paging.py").read_text()},
)
result = await run_sandbox_script(
    runner, script, parameters={"account": "example", "days": 30}, timeout_s=300
)
```

- The script runs as `list_invoices.py <parameters file> <output directory>`: it
  reads its parameters from a JSON file and writes what it found to the directory.
  It imports `modules` by name, so scripts share one copy of a helper.
- `result.execution` is the exit code, stdout and stderr, and `result.files` every
  file in the output directory, in full. A script that fails keeps its files and
  raises nothing; one that timed out returns none.
- `result.egress_requests` lists the request events that completed while it ran, when
  `runner` is under virtual egress, and is `None` when the runner doesn't record
  requests. Plain HTTP and ports other than 443 are refused without an event. Scripts running at the same time in one sandbox see each other's requests
  there, so give each its own sandbox when that matters.
- Each run has its own directory, removed afterwards. Runs in one sandbox still share
  its processes and file system, so this separates their files, not their trust.

Inside a tool whose session runs in a registered sandbox environment, pass
`ctx.runner` directly:

```python
async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
    assert ctx.runner is not None
    result = await run_sandbox_script(
        ctx.runner, script, parameters={"account": args["account"], "days": 30}, timeout_s=300
    )
    return ToolResult(content=result.files["summary.json"].decode("utf-8"))
```

With `ctx.runner`, every command belongs to the tool call, `result.execution`
and each decoded file in `result.files` are redacted with the invocation's
secrets, and `result.redacted_files` names any file whose bytes redaction
changed. Outside a tool, `runner` is any `Runner`: the one a
`VirtualEgressEnvironmentFactory` environment holds, a brokered sandbox's, or
a Docker one. It needs Python 3 and `sh` in the image.
Give the script its credential through virtual egress, not in `parameters`.

`run_sandbox_script` records nothing itself: if one job runs several scripts and
the worker stops between them, a rerun starts over unless each script runs
inside `steps.run(name, ...)` from `task_steps`
(`cayu guide lost-worker#save-other-steps-with-tasksteps`). Inside each step,
store every output file with `ArtifactStore.put_bytes(...)` without passing an
`artifact_id` so each run gets fresh ids, and return only small JSON (the exit
code and the artifact ids by file name, not the file bytes). Do not derive an
`artifact_id` from the task and file name: a repeated read can return different
bytes, and `put_bytes` refuses different content under an existing id with
`ArtifactIdentityConflictError`. Raise inside the step if the script timed out
(`result.execution.timed_out`), was cancelled, or exited with a non-zero code so
nothing is saved for it; the task then fails or is retried as the application
chose:

```python
from collections.abc import Mapping
from typing import Any

from cayu.artifacts import ArtifactScope, ArtifactStore
from cayu.runners import Runner
from cayu.tasks import complete_managed_task, task_steps
from cayu.workspaces import SandboxScript, run_sandbox_script


def make_script_job_handler(
    runner: Runner,
    artifact_store: ArtifactStore,
    scripts: Mapping[str, SandboxScript],
    *,
    environment_name: str = "sandbox",
    timeout_s: int | None = 300,
):
    async def handle_script_job(app: Any, task: Any, worker_id: str) -> None:
        steps = task_steps(app.task_step_store, task)

        async def run_one(name: str, script: SandboxScript) -> dict[str, Any]:
            result = await run_sandbox_script(
                runner, script, parameters=task.input, timeout_s=timeout_s
            )
            execution = result.execution
            if execution.timed_out:
                raise TimeoutError(f"Script {name} timed out.")
            if execution.cancelled:
                raise RuntimeError(f"Script {name} was cancelled.")
            if execution.exit_code != 0:
                raise RuntimeError(
                    f"Script {name} exited with code {execution.exit_code}: "
                    f"{execution.stderr.strip()}"
                )
            files: dict[str, str] = {}
            for filename, content in sorted(result.files.items()):
                stored = await artifact_store.put_bytes(
                    content,
                    filename=filename,
                    scope=ArtifactScope.ENVIRONMENT,
                    environment_name=environment_name,
                    metadata={"task_id": task.id, "step": name},
                )
                files[filename] = stored.id
            return {"exit_code": execution.exit_code, "files": files}

        results: dict[str, Any] = {}
        for name, script in scripts.items():
            results[name] = await steps.run(
                f"script:{name}",
                lambda name=name, script=script: run_one(name, script),
            )
        await complete_managed_task(app.task_store, task, worker_id, {"scripts": results})

    return handle_script_job
```

A script interrupted before its step was saved runs again after a restart, so
each script should only read or be safe to repeat; files the lost attempt
already wrote stay in the artifact store with no step referring to them. The
handler also needs a restartable task (`restartable=True`) and a worker that
restarts abandoned tasks
(`cayu guide lost-worker#restart-the-task-after-the-worker-is-lost`).

## Test code that uses a sandbox

`cayu.testing.FakeSandboxBroker` is Cloud's sandbox broker in memory, so a test can drive
`SandboxBrokerClient` and `BrokeredSandboxRunner` with no Cloud and no container:

```python
import asyncio
import io
import tarfile

import pytest

from cayu.runners import ExecCommand
from cayu.sandbox_broker import SandboxQuotaExceededError
from cayu.testing import FakeSandboxBroker


def test_the_report_is_counted_in_a_sandbox(tmp_path):
    (tmp_path / "report.txt").write_text("one\ntwo\n")

    async def scenario():
        broker = FakeSandboxBroker(tmp_path / "sandboxes")
        runner = await broker.runner()

        # Copy a tree in, run a command on it, and copy what it wrote out.
        tree = io.BytesIO()
        with tarfile.open(fileobj=tree, mode="w") as tar:
            tar.add(tmp_path / "report.txt", arcname="report.txt")
        await runner.copy_in(tree.getvalue(), path="input")
        counted = await runner.exec(
            ExecCommand.process("sh", "-c", "wc -l < input/report.txt > lines.txt"),
            timeout_s=30,
        )
        assert counted.exit_code == 0
        out = io.BytesIO()
        await runner.copy_out(out, paths=["lines.txt"])
        out.seek(0)
        with tarfile.open(fileobj=out) as tar:
            assert tar.extractfile("lines.txt").read().strip() == b"2"

        # Cloud moves the sandbox to another broker while a command runs.
        waiting = asyncio.create_task(
            runner.exec(ExecCommand.process("sleep", "30"), timeout_s=60)
        )
        while not broker.running() and not waiting.done():
            await asyncio.sleep(0.01)
        await broker.hand_over(runner.sandbox_id)
        assert (await waiting).cancelled

        # The Agent is at its limit of sandboxes.
        broker.agent_limit = 1
        with pytest.raises(SandboxQuotaExceededError):
            await broker.runner()

    asyncio.run(scenario())
```

**It isolates nothing.** Commands run as ordinary processes of the machine the test runs
on, as its user, with only the environment scrubbed. Use it with commands you trust; what
a real sandbox prevents can't be tested with it.

The broker's attributes set what it offers and how it fails (`agent_limit`, `egress_modes`,
`staged_copies`, `transient_copies`), and hold what it was asked (`started`, `requests`).
`max_memory_mib` is the most memory a create may ask for with `memory_mib`.
`broker.client()` is a client on its own, for code that opens its sandboxes itself.

## Use the parts on their own

The hardening and the egress are separate options:

- Egress without hardening: `VirtualEgressEnvironmentFactory(runner_kind="docker", ...)`
  or `DockerEgressAdapter()` with no `workload_restrictions`.
- Hardening without egress: `DockerRunner.create(name, image=...,
  workload_restrictions=DockerWorkloadRestrictions(), network="none")`.
- Hardening with your own network: pass any `network` to `DockerRunner.create`.
  The privilege controls are verified the same way; the network is yours to
  police.
- Strict, evidence-bearing Docker (image identity, executable probes and
  reconnect evidence, as used by `DockerCodingEnvironmentFactory`) still
  requires `network="none"`.

Docker egress reconnect (`reconnect_state_dir`) does not yet support
`workload_restrictions`; the adapter refuses that combination.
