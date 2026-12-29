# External agents: Claude Code and Codex as Cayu sessions

<!-- cayu-guide-discovery: {"names": ["linux_agent_launch", "local_agent_launch", "docker_agent_launch"], "readme_row": "Claude Code or Codex runs", "authoring_row": "Run Claude Code or Codex as a whole agent, visible in Cayu", "reference": "external-agents"} -->
Use this guide when you want to run a vendor's whole coding agent, such as
Claude Code or Codex, and still see each run in Cayu. Every run becomes a Cayu
session and task. Its token usage and estimated cost are recorded like any other
session, it stops at a deadline, a USD cap is checked after each model call, and
known secrets are scrubbed from the events and transcript Cayu stores.

If you want Cayu to run the model loop, tools and recovery itself, build a normal
Cayu agent instead (`cayu guide authoring`). These adapters are separate from
`ModelProvider`, which is one model step.

To queue many runs across workers, one at a time per login, and store each run's
archive and transcript as artifacts, see [Run many of them](#run-many-of-them).

## What you need

Required:

- The vendor SDK, `cayu[claude-agent-sdk]` or `cayu[codex]`, and the vendor's CLI.
  `cayu[claude-agent-sdk]` accepts `claude-agent-sdk>=0.2.199,<0.3`, and Cayu's
  package CI installs the newest version in that range and runs the adapter
  against it. `cayu[codex]` pins `openai-codex==0.179.0` exactly, because the
  Codex adapter's bounded transport depends on that SDK's internals. To hold
  `claude-agent-sdk` at one version, pin it in your own requirements, inside the
  range.
- A `CayuApp` with a task store. Use SQLite or Postgres stores to inspect runs
  after the process exits.
- A finite `execution_deadline` on the `RunRequest`.
- A launcher. It starts the CLI for one run and, when the run ends, stops it and
  everything it started. Cayu ships four, and you can [write your
  own](#write-your-own-launcher):

| Launcher | Where the CLI runs | Needs |
| --- | --- | --- |
| `local_agent_launch` | On this host, as the current user. Not a sandbox: use it for trusted code and tests. | Nothing else |
| `linux_agent_launch` | On this Linux host, with Landlock and seccomp confinement | Landlock ABI 6 and seccomp; no Docker, root or namespaces |
| `docker_agent_launch` | In a container on an internal Docker network | Docker, an image with the CLI, an internal network |
| `runner_agent_launch` | In a runner that can open interactive processes, such as `BrokeredSandboxRunner` or `LambdaMicroVMRunner` ([Run the CLI in a Cayu runner](#run-the-cli-in-a-cayu-runner)) | An Agent on a Cayu Cloud whose sandboxes support interactive commands, or another runner that does |

Choose the launcher for the host you actually have. `local_agent_launch` does
not confine untrusted code. If Docker and a suitable remote runner are unavailable,
use an existing sandbox through a [custom `ExternalAgentLaunch`](#write-your-own-launcher).
`LaunchedRunner` can apply your launcher to runner commands, but it only offers
interactive processes when the wrapped runner does; wrapping `LocalRunner` does
not add that capability. See `cayu guide references#environments`.

Optional:

- The credential gateway, `ExternalAgentGateway` in `cayu.external_agents.server`
  (needs `cayu[server]`). The CLI sends its model calls to the gateway, which adds
  the service's API key, records each call and refuses calls once a USD cap is
  reached.
- A sandbox. The launcher alone decides where the CLI and its built-in tools run.

Without the gateway:

- The CLI uses its own model credentials: its existing login, or an API key you
  pass in the launcher's `environment`. In a sandbox, the CLI and the tools it
  runs can read that key.
- Cayu records the usage the SDK reports. It checks USD caps after each reported
  model call and before each tool approval, but it can't refuse a model call
  before the CLI makes it. A call the SDK never reports, for example after a
  crash, is recorded as unknown usage.
- The CLI can reach whatever network its launcher allows.
- Native Cayu tools over MCP (`external_tool_scope`) need the gateway, which
  serves their MCP endpoint. Approving the CLI's built-in tools through Cayu
  policies (`CayuToolBridge.authorize`) works without it.

With or without the gateway, every run gets a Cayu session and task, recorded
events and usage, the deadline, tool authorization through `authorize`, and secret
scrubbing in what Cayu stores.

## Linux confinement without Docker

`linux_agent_launch` runs the CLI on a Linux x86_64 or aarch64 host using
Landlock and seccomp. It needs neither a Docker daemon nor user namespaces.
It grants write access to the checkout and a fresh private HOME/TMPDIR, read
access to system binaries/libraries and the CLI, and no network access by
default. Add installation directories with `read_only_paths` when the CLI
loads files next to its executable. A script whose interpreter is installed
outside system directories also needs that interpreter installation granted
(for example a Python installation under /opt). Host home directories and credentials are
not inherited. This is host-kernel confinement, not a VM boundary.

```python
from contextlib import asynccontextmanager
from cayu.external_agents import linux_agent_launch


@asynccontextmanager
async def confined_launch(context):
    async with linux_agent_launch(
        cli="/opt/vendor/bin/claude", cwd="/srv/review/checkout",
        read_only_paths=["/opt/vendor"],
    ) as prepared:
        yield prepared
```

Use this launcher with the same adapters and `run_external_agent` as any
other launcher. Stdio stays interactive, so approvals and usage observations
continue to work. Descendants inherit confinement and cannot escape cleanup
with `setsid`, signal the supervisor, or change another process's resource
limits or scheduling. TCP Fast Open is refused, so granted ports are the
only TCP destinations. Closing confirms no process in the
owned group can still execute, including when container PID 1 retains zombies.
File mode, ownership, timestamp and extended-attribute changes are blocked,
even inside writable grants. Filesystem ioctls are blocked too; only terminal
queries and nonblocking/close-on-exec descriptor controls are allowed.
Missing kernel support refuses the launch; it never falls back to an
unconfined local process. The launcher adds no CPU, memory, attempt or execution
time quotas; choose run deadlines and resource policy for the application.

For model access, keep real provider credentials in `ExternalAgentGateway`
and pass only its per-run token in `environment`. Grant its TCP port with
`allowed_tcp_ports=[port]` and use an IP literal such as `127.0.0.1` in the
gateway URL. **A port grant permits that destination port on any address**;
Landlock does not provide an IP/hostname allowlist. UDP/DNS and external UNIX
sockets are blocked. Use a host firewall or a network-isolated runner when
the application's contract requires host-based egress. Do not grant broad
filesystem paths containing host secrets or writable launcher/interpreter files.

## Quick start without Docker or a gateway

This example runs the `claude` CLI on your machine with your Claude Code login and
records the run in SQLite. `local_agent_launch` is not a sandbox. Claude Code and
the tools it runs can read and change anything your user can, and reach any
network. Use it for trusted code, local development and tests. For untrusted
repositories or production, use a sandboxed launcher, as in the
[production setup](#production-setup-docker-and-the-gateway).

```bash
pip install 'cayu[claude-agent-sdk]'
```

```python
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from cayu import CayuApp, Message, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import ClaudeAgentAdapter, local_agent_launch, run_external_agent
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore

CHECKOUT = Path.cwd()  # The directory Claude Code starts in.


@asynccontextmanager
async def launch(context):
    # Runs the `claude` on PATH as you, with your login. Not a sandbox.
    async with local_agent_launch(cli="claude", cwd=CHECKOUT) as prepared:
        yield prepared


async def allow_reads(name, arguments, call_id):
    return name in {"Read", "Grep", "Glob"}  # Without a callback every tool call is denied.


async def main():
    app = CayuApp(
        session_store=SQLiteSessionStore("sessions.db"),
        task_store=SQLiteTaskStore("tasks.db"),
    )
    prompt = "Review the code in the current directory and list the three riskiest problems."
    try:
        result = await run_external_agent(
            app,
            RunRequest(
                agent_name="claude-local",
                messages=[Message.text("user", prompt)],
                execution_deadline=ExecutionDeadline.after(600),  # Required. Ten minutes.
            ),
            ClaudeAgentAdapter(model="claude-sonnet-5-5", launch=launch),
            prompt=prompt,
            authorize=allow_reads,
        )
        usage = await app.get_session_usage(result.session_id)
        print(result.output)
        print(
            f"session {result.session_id}: {usage.usage.input_tokens} input and "
            f"{usage.usage.output_tokens} output tokens"
        )
    finally:
        await app.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

`cayu session usage SESSION_ID --sqlite sessions.db` shows the run's model calls
after the script exits. Use a `claude` CLI version that the installed
`claude-agent-sdk` supports. `sessions.db` keeps every run until something removes
it; for a long-lived service, schedule storage retention with
`run_storage_retention_worker` or `cayu storage prune --apply`
(`cayu guide docs/storage-retention`).

`local_agent_launch` gives the CLI `PATH`, `HOME` and the locale settings of this
process, so a CLI that is already logged in keeps using its login. No other host
variable reaches it. Pass more with `environment=`, for example
`{"ANTHROPIC_API_KEY": key}`. Values of variables whose names contain `KEY`,
`TOKEN` or `AUTHORIZATION` are scrubbed from what Cayu stores. When the run ends,
the launcher kills the CLI's process group and waits until it is empty. A process
that starts its own session leaves that group and is not stopped.

For Codex, run the `codex` CLI and leave out `base_url`, so Codex uses its own
login and provider settings:

```python
from cayu.external_agents import CodexAgentAdapter


@asynccontextmanager
async def launch_codex(context):
    async with local_agent_launch(cli="codex", cwd=CHECKOUT) as prepared:
        yield prepared


adapter = CodexAgentAdapter(model="gpt-6-sol", launch=launch_codex)
```

Codex asks `authorize` about `codex_command` and `codex_file_change` requests. Its
default `sandbox="read-only"` keeps Codex's own sandbox for the commands it runs,
where the host supports one.

## Production setup: Docker and the gateway

Install Cayu with the server extra and the vendor SDK you use:

```bash
pip install 'cayu[server,claude-agent-sdk]'   # Claude Code
pip install 'cayu[server,codex]'              # Codex
```

The example below runs Claude Code in a container that can reach only the Cayu
gateway. Before running it you need:

- Docker. `docker_agent_launch` starts the CLI in a container (see
  [Launchers](#launchers)). The example assumes a Linux host.
- An internal Docker network, created with
  `docker network create --internal --subnet 172.30.0.0/24 --gateway 172.30.0.1 agent-internal`.
  On Linux the network's gateway address, `172.30.0.1`, belongs to the host, so
  the container can reach the Cayu gateway there but has no route to the internet.
  In production, also firewall the host so the network reaches only the gateway
  (see [Sandbox and credential gateway](#sandbox-and-credential-gateway)).
- An image, here `claude-cli:local`, with the Claude Code CLI version that
  matches the installed `claude-agent-sdk` at `/usr/local/bin/claude`.
- `ANTHROPIC_API_KEY` set in the service's environment. It stays in the service:
  the container only gets a short-lived token for the Cayu gateway.
- `CAYU_ALIAS_KEY` set to a persistent secret: generate it once with
  `python -c "import secrets; print(secrets.token_urlsafe(32))"` and retain it
  across restarts alongside the database. It signs public authority aliases.

```python
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import SecretStr

from cayu import CayuApp, Message, RunRequest
from cayu.budgets import BudgetLimit, default_price_book
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import ClaudeAgentAdapter, docker_agent_launch, run_external_agent
from cayu.external_agents.server import ExternalAgentGateway, ExternalModelRoute
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.vaults import SecretRedactor

MODEL = "claude-sonnet-5-5"  # Priced in default_price_book(), so the USD cap applies.
GATEWAY_HOST = "172.30.0.1"  # The host's address on the internal network.
CHECKOUT = Path("checkout").resolve()  # The only host directory the container sees.


async def allow_reads(name, arguments, call_id):
    return name in {"Read", "Grep", "Glob"}  # Without a callback every tool call is denied.


async def review(app, adapter):
    prompt = "Review the code in the current directory and list the three riskiest problems."
    result = await run_external_agent(
        app,
        RunRequest(
            agent_name="claude-review",
            messages=[Message.text("user", prompt)],
            execution_deadline=ExecutionDeadline.after(600),  # Required. Ten minutes.
            budget_limits=(BudgetLimit.usd(2),),  # Checked after each model call.
        ),
        adapter,
        prompt=prompt,
        authorize=allow_reads,
    )
    usage = await app.get_session_usage(result.session_id)
    cost = await app.get_session_cost(result.session_id, default_price_book())
    print(result.output)
    print(
        f"session {result.session_id}: {usage.usage.input_tokens} input and "
        f"{usage.usage.output_tokens} output tokens, about ${cost.total_cost}"
    )
    return result


def build_app(api_key):
    keyring = PublicAuthorityAliasKeyring(
        active_key_id="service", keys={"service": SecretStr(os.environ["CAYU_ALIAS_KEY"])}
    )
    return CayuApp(
        session_store=SQLiteSessionStore(
            "sessions.db", public_authority_alias_codec=PublicAuthorityAliasCodec(keyring)
        ),
        public_authority_alias_keyring=keyring,
        task_store=SQLiteTaskStore("tasks.db"),
        secret_redactor=SecretRedactor(api_key),  # Scrubbed from what Cayu stores.
    )


async def main():
    api_key = os.environ["ANTHROPIC_API_KEY"]
    app = build_app(api_key)
    async with httpx.AsyncClient() as http_client:
        gateway = ExternalAgentGateway(
            client=http_client,
            public_base_url=f"http://{GATEWAY_HOST}:8766",
            routes={
                "anthropic": ExternalModelRoute(
                    base_url="https://api.anthropic.com",
                    headers={"x-api-key": api_key},
                    paths=("/v1/messages",),
                )
            },
        )
        surface = FastAPI()
        surface.include_router(gateway.router)
        server = uvicorn.Server(uvicorn.Config(surface, host=GATEWAY_HOST, port=8766))
        serving = asyncio.create_task(server.serve())

        @asynccontextmanager
        async def launch(context):
            async with gateway.grant(
                context, route="anthropic", models=frozenset({MODEL})
            ) as capability:
                async with docker_agent_launch(
                    image="claude-cli:local",
                    cli="/usr/local/bin/claude",
                    workspace=CHECKOUT,
                    network="agent-internal",
                    workspace_read_only=True,
                    environment={
                        "ANTHROPIC_BASE_URL": capability.model_base_url,
                        "ANTHROPIC_AUTH_TOKEN": capability.token,
                    },
                ) as prepared:
                    yield prepared

        try:
            while not server.started:
                await asyncio.sleep(0.05)
            await review(app, ClaudeAgentAdapter(model=MODEL, launch=launch))
        finally:
            server.should_exit = True
            await serving
            await app.aclose()


if __name__ == "__main__":
    asyncio.run(main())
```

What each part gives you:

- `run_external_agent` creates a fresh Cayu session and task for the run and
  returns an `ExternalAgentResult` with `session_id`, `task_id` and `output`.
  The run fails, and the task with it, when the deadline passes. A run without a
  finite `execution_deadline` is refused.
- The gateway calls the model with the service's key and records each call's
  tokens on the session, so `app.get_session_usage`, `app.get_session_cost`,
  `cayu session usage SESSION_ID --sqlite sessions.db` and the dashboard show
  them. Once the cap is reached the gateway refuses further model calls and the
  run fails with `ExternalAgentBudgetExceeded`. One call can still go over the
  cap, because the vendor CLI makes its own calls and Cayu cannot reserve them.
- `SecretRedactor(api_key)` scrubs the key from stored events, transcripts and
  request metadata. The gateway token, and any `docker_agent_launch` environment
  variable whose name contains `KEY`, `TOKEN` or `AUTHORIZATION`, are scrubbed too.
- The CLI only sees the checkout, mounted read-only here, and can only reach the
  gateway. `ClaudeAgentAdapter` offers Claude Code the `Read`, `Grep` and `Glob`
  tools by default, and every tool call goes through `authorize`. To run tool
  decisions through Cayu policies and approvals instead, see
  [Native tools and permission decisions](#native-tools-and-permission-decisions).

For Codex, change the route, the token variable and the adapter in the example
above:

```python
from cayu.external_agents import CodexAgentAdapter

CODEX_MODEL = "gpt-6-sol"  # Priced in default_price_book().
openai_api_key = os.environ["OPENAI_API_KEY"]  # Pass this one to SecretRedactor.
routes = {
    "openai": ExternalModelRoute(
        base_url="https://api.openai.com/v1",
        headers={"authorization": f"Bearer {openai_api_key}"},
        paths=("/responses",),
    )
}
# In launch(): route="openai", models=frozenset({CODEX_MODEL}), cli="/usr/local/bin/codex"
# and environment={"CAYU_MODEL_PROXY_TOKEN": capability.token}.
# Codex asks `authorize` about "codex_command" and "codex_file_change" requests.
adapter = CodexAgentAdapter(
    model=CODEX_MODEL,
    base_url=f"http://{GATEWAY_HOST}:8766/models/openai",
    launch=launch,
    sandbox="external",  # The container is the sandbox; don't nest Codex's own.
)
```

## Launchers

A launcher starts the vendor CLI for one run and stops it again. It is an async
context manager that takes the run's `ExternalAgentContext` and yields an
`ExternalAgentLaunch`. Pass it to either adapter as `launch=`.

Cayu ships `linux_agent_launch`, `local_agent_launch`, `docker_agent_launch` and
`runner_agent_launch`.
The local launcher runs the CLI on the host without a sandbox, as in the
[quick start](#quick-start-without-docker-or-a-gateway). The Docker launcher
starts one container per run on an existing `--internal` network (it refuses
`host`, `bridge` and `default`), mounts only the checkout, runs the CLI as the
checkout's owner, and removes the container when the run ends.

Without Docker, use `runner_agent_launch` with a runner that supports interactive
processes, or write your own launcher. See the examples under
[Launchers without Docker](#launchers-without-docker). Yield
`ExternalAgentLaunch(executable, cwd, close, environment, secret_values)`, where
`executable` is a local command that runs the CLI inside your sandbox over
stdin and stdout, and `close` stops and waits for every process the CLI started.
Put any token you hand to the CLI in `secret_values` so Cayu scrubs it.
`mcp_servers` (Claude) and `codex_config_overrides` (Codex) are optional
per-run settings.

## Run many of them

To run a queue of coding CLI runs across workers with at most one active run per
login, queue one `cli-run` task per run with `TaskCreate(concurrency_key=...)`
and pair it with a dependent `cli-collect` task in a `TaskGraphCreate`, worked
by `run_task_worker`. Name the login with a label such as `f"login:{login}"`,
never the credential itself, because the key is stored on the task. The key
holds for as long as a worker has the `cli-run` task, across all workers sharing
the task store. Do not set `retry_policy` on the `cli-run` task:
`run_external_agent` does not support retry series (see
[Sessions, tasks and deadlines](#sessions-tasks-and-deadlines)).

```python
import hashlib
import json
from datetime import UTC, datetime

from cayu import Message, RunRequest
from cayu.artifacts import ArtifactScope
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import ExternalAgentError, run_external_agent
from cayu.sessions import SessionQuery, SessionStatus
from cayu.tasks import (
    TaskCreate,
    TaskGraphCreate,
    TaskGraphNode,
    TaskQuery,
    complete_managed_task,
    run_task_worker,
)


def artifact_id(session_id, role):
    return "art_" + hashlib.sha256(f"{session_id}:{role}".encode()).hexdigest()[:32]


async def enqueue_run(app, *, run_id, login, prompt, attempt=1, available_at=None, labels=None):
    run_task_id = f"{run_id}-run-{attempt}"
    collect_task_id = f"{run_id}-collect-{attempt}"
    task_labels = dict(labels or {})
    return await app.create_task_graph(
        TaskGraphCreate(
            graph_id=f"{run_id}-attempt-{attempt}",
            nodes=(
                TaskGraphNode(
                    task=TaskCreate(
                        task_id=run_task_id,
                        type="cli-run",
                        concurrency_key=f"login:{login}",  # Label for the login, never the credential.
                        input={
                            "run_id": run_id,
                            "login": login,
                            "prompt": prompt,
                            "attempt": attempt,
                        },
                        available_at=available_at,
                        labels=task_labels,
                    )
                ),
                TaskGraphNode(
                    task=TaskCreate(
                        task_id=collect_task_id,
                        type="cli-collect",
                        input={"run_id": run_id},
                        labels=task_labels,
                    ),
                    prerequisite_task_ids=(run_task_id,),
                ),
            ),
        )
    )


async def finished_session_id(app, run_id):
    # Read all sessions for this run_id in one unfiltered listing so a run that
    # completes between two status queries cannot be missed and started twice.
    sessions = []
    query = SessionQuery(labels={"run_id": run_id})
    while True:
        page = await app.session_store.list_sessions(query)
        sessions.extend(page.sessions)
        if page.next_cursor is None:
            break
        query = query.model_copy(update={"cursor": page.next_cursor})

    completed = next(
        (session for session in sessions if session.status is SessionStatus.COMPLETED), None
    )
    if completed is not None:
        return completed.id

    open_statuses = {SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
    open_session = next((session for session in sessions if session.status in open_statuses), None)
    if open_session is not None:
        raise RuntimeError(
            f"Run {run_id} is still {open_session.status.value}; rejoin or recover it first."
        )

    interrupted = next(
        (session for session in sessions if session.status is SessionStatus.INTERRUPTED), None
    )
    if interrupted is not None:
        raise RuntimeError(
            f"Run {run_id} was interrupted; check session.interrupted before starting a new run ID."
        )
    return None


async def store_run_output(app, artifact_store, session_id, archive_bytes):
    transcript = await app.session_store.load_transcript(session_id)
    transcript_bytes = json.dumps(
        [message.model_dump(mode="json") for message in transcript],
        sort_keys=True,
    ).encode("utf-8")
    archive = await artifact_store.put_bytes(
        archive_bytes,
        artifact_id=artifact_id(session_id, "archive"),
        filename="workspace.tar",
        content_type="application/x-tar",
        scope=ArtifactScope.SESSION,
        session_id=session_id,
    )
    transcript_artifact = await artifact_store.put_bytes(
        transcript_bytes,
        artifact_id=artifact_id(session_id, "transcript"),
        filename="transcript.json",
        content_type="application/json",
        scope=ArtifactScope.SESSION,
        session_id=session_id,
    )
    return {
        "session_id": session_id,
        "archive_artifact_id": archive.id,
        "transcript_artifact_id": transcript_artifact.id,
    }


def build_handler(adapter_for_login, artifact_store, read_archive, save_record):
    async def handle(app, task, worker_id):
        run_id = task.input["run_id"]
        if task.type == "cli-collect":
            session_id = await finished_session_id(app, run_id)
            if session_id is None:
                raise RuntimeError(f"Run {run_id} has no completed session to collect.")
            archive_bytes = await read_archive(session_id)
            record = await store_run_output(app, artifact_store, session_id, archive_bytes)
            await save_record(run_id, record)
            await complete_managed_task(app.task_store, task, worker_id, record)
            return
        if task.type != "cli-run":
            raise ValueError(f"Unexpected task type: {task.type}")

        login = task.input["login"]
        prompt = task.input["prompt"]
        session_id = await finished_session_id(app, run_id)
        if session_id is not None:
            await complete_managed_task(app.task_store, task, worker_id, {"session_id": session_id})
            return

        try:
            await run_external_agent(
                app,
                RunRequest(
                    agent_name="external-cli",
                    task_id=task.id,
                    task_worker_id=worker_id,
                    task_lease_expires_at=task.lease_expires_at,
                    labels={**task.invocation.access_labels, "run_id": run_id},
                    messages=[Message.text("user", prompt)],
                    execution_deadline=ExecutionDeadline.after(600),
                ),
                adapter_for_login(login),
                prompt=prompt,
            )
        except ExternalAgentError as error:
            if error.retry_at is None or error.retry_at <= datetime.now(UTC):
                raise
            await enqueue_run(
                app,
                run_id=run_id,
                login=login,
                prompt=prompt,
                attempt=task.input["attempt"] + 1,
                available_at=error.retry_at,
                labels=dict(task.invocation.access_labels),
            )

    return handle


async def run_worker(
    app,
    adapter_for_login,
    artifact_store,
    read_archive,
    save_record,
    *,
    worker_id="cli-worker-1",
    concurrency=3,
    poll_interval_s=1.0,
    stop=None,
    max_tasks=None,
):
    handler = build_handler(adapter_for_login, artifact_store, read_archive, save_record)
    return await run_task_worker(
        app,
        app.task_store,
        handler,
        worker_id=worker_id,
        query=TaskQuery(types=("cli-run", "cli-collect")),
        concurrency=concurrency,
        poll_interval_s=poll_interval_s,
        stop=stop,
        max_tasks=max_tasks,
    )
```

How these parts fit together:

- **One run at a time per login.** While a worker holds a `cli-run` task with
  `concurrency_key="login:claude-a"`, every worker sharing the task store skips
  other pending tasks with that key and claims tasks for other logins instead.
  See `cayu guide docs/triggering-runs` for the full concurrency-key contract.
- **Quota resets.** When a login's quota window is used up,
  `ExternalAgentError.retry_at` gives the reset time. Check that `retry_at` is
  still in the future (so a stale timestamp cannot trigger an immediate retry
  loop), then queue the next attempt with `available_at=error.retry_at` and the
  same `concurrency_key` so the retry waits until the reset and still serializes
  with other runs on that login.
- **Artifacts, not blobs in your database.** Store the cleaned archive (see
  [Keep what the CLI built](#keep-what-the-cli-built)) and the transcript with
  `ArtifactStore.put_bytes` (`LocalArtifactStore` or `S3ArtifactStore` from
  `cayu.artifacts`), and keep only `session_id` and the artifact IDs in your
  application's own table. `put_bytes` takes the whole content as `bytes`, so
  the cleaned archive is read into memory before storing.
- **Deterministic artifact IDs.** Each ID has the form `art_` followed by 32
  hexadecimal digits, derived from `session_id` and the file's role
  (`"art_" + hashlib.sha256(f"{session_id}:archive".encode()).hexdigest()[:32]`).
  Storing the same run's output again after a crash finds the first copy instead
  of creating a duplicate. Derive the ID from the session and not from the task:
  a fresh run started for a retried task builds different files, and `put_bytes`
  refuses different content under an existing ID with
  `ArtifactIdentityConflictError`.
- **Collecting a run in its own task.** `run_external_agent` completes its
  session and `cli-run` task before returning, freeing `concurrency_key`.
  Because `cli-collect` is admitted in the same `TaskGraphCreate` with
  `prerequisite_task_ids=(run_task_id,)`, the task store promotes `cli-collect`
  to `pending` atomically when `cli-run` completes — so even if the worker dies
  right after `run_external_agent`, `cli-collect` still runs to store the
  artifacts and save the record. To add a `retry_policy` to `cli-collect`,
  change its handler to return a `TaskRetryAttemptReport` on success instead of
  calling `complete_managed_task`, and return a retryable failure report for
  transient storage errors. Checking `finished_session_id` before
  starting the CLI (keeping all attempts for a given `run_id` under one
  `concurrency_key`) avoids starting a second CLI if another attempt runs for
  the same `run_id`. See
  [The process died after the answer](#the-process-died-after-the-answer) for
  collecting a finished run's answer with `finished_run` and `run_or_collect`.

## Reference

The rest of this guide is the detailed contract.

`cayu.external_agents` exports a vendor-neutral `ExternalAgentAdapter` protocol,
`ExternalAgentEvent`, `ExternalAgentRecorder`, `run_external_agent`,
`ClaudeAgentAdapter`, `CodexAgentAdapter`, the local, Docker and runner launchers,
and the native tool bridge. SDK imports happen only when an adapter starts. The HTTP gateway lives in
`cayu.external_agents.server` and requires the server extra.

In an adapter of your own, expect the cleanup to be cancelled while it runs. A deadline
around an `asyncio.TaskGroup` with the run in it, for example, stops the run and then
cancels it once more, and an `await` in a plain `finally` ends there. What must finish,
such as stopping the CLI, belongs in `join_cleanup(operation)` from
`cayu.external_agents.environment`. It lets the operation finish and then raises the
operation's own error or, if there is none, the cancellation. Or run it in a task of its
own, shield it, and wait until it is done. The Claude and Codex adapters stop their CLI
with `join_cleanup`. It waits for as long as the operation takes, so give one that could
hang a time limit of its own.

## Sessions, tasks and deadlines

`run_external_agent(app, request, adapter, prompt=..., output_schema=...)` returns
an `ExternalAgentResult` with the session ID, task ID and protected output. The app
must have a task store. The request must have a finite `ExecutionDeadline`; an
ambient earlier deadline wins. Every invocation allocates a fresh session and a
fresh vendor thread. An omitted task ID creates an ordinary task automatically.
For durable queue work, supply the exact task ID and worker lease from
`run_task_worker`:

```python
from cayu import Message, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import run_external_agent

async def handle(app, task, worker_id):
    prompt = task.input["prompt"]
    result = await run_external_agent(
        app,
        RunRequest(
            agent_name="vendor-review",
            task_id=task.id,
            task_worker_id=worker_id,
            task_lease_expires_at=task.lease_expires_at,
            messages=[Message.text("user", prompt)],
            execution_deadline=ExecutionDeadline.after(600),
        ),
        adapter,
        prompt=prompt,
        output_schema={"type": "object"},
    )
```

External runs enforce the task subject's session access grant before creating the
session and recheck it during execution. A task grant alone cannot authorize a
session, and revocation stops the harness.

The adapter owns and joins its SDK transport and guest process tree before the
run settles. A failed sandbox removal retains the live task and execution presence
while cleanup retries. For an unleased run, the recovery helper can release that
wait only after its supervisor callback proves quiescence. Deadline expiry fails the task; operator interruption stops the
harness and cancels that task while its worker continues accepting other jobs.
Only cancelling your own call raises `CancelledError` from `run_external_agent`: it is raised
once, after the run has settled, also when the cleanup failed first. A run that its operator,
its task, its access or a recovery stopped raises `ExternalAgentError`. The adapter and event
sinks see the context variables of your call; what they set there stays inside the run.
A run whose task was asked to stop (`cayu task cancel`) launches no CLI. If the CLI is
already running, the gateway answers its next model call with a 403 and its next
native-tool call isn't run. The run then ends `interrupted` and raises
`ExternalAgentError`. A CLI that calls its model without the gateway is stopped
when the worker's heartbeat sees the request.
Managed worker shutdown remains owned by the worker. Create the
queue task with `TaskCreate(restartable=True)` to requeue it after graceful worker
shutdown: the worker joins adapter and sandbox cleanup, retires the old session,
and the next claim invokes this handler from the beginning. A process crash needs
supervisor evidence that the old process and sandbox are stopped before ordinary
task recovery; lease expiry alone is not that evidence. Queue restart policy is
separate from vendor session resumption; a new run never adopts an old CLI session. Only
[a run you kept](#go-on-with-a-run-after-a-restart) goes on with its own CLI; for a run
in a brokered sandbox, see
[Collect a command after a restart](#collect-a-command-after-a-restart). Ordinary
retry-series and verified-work execution are not supported.

When an adapter, a launcher or `runner_port_forward` can't confirm that a guest
process, sandbox or forward closed, it raises `ExternalCleanupIncomplete`, a
subclass of `ExternalAgentError`. Await its `retry()` to try the close again
before treating the guest as stopped.

For an implicitly created, unleased task abandoned by a crashed process,
`recover_external_agent_run(app, session_id, quiesce=..., evidence_id=...)`
records interruption and unknown in-flight usage, then settles that old task.
This includes a crash between session creation and task attachment: recovery
verifies the task and session invocation provenance before settling the task.
The asynchronous `quiesce(session)` callback must stop and join the old service,
sandbox and proxy work, or validate a positive supervisor receipt; it must fail
if this cannot be established. The helper refuses worker-owned tasks. A run started with `keep_in` takes that directory
in place of `quiesce`, also when a worker owned its task. After
recovery, schedule a fresh run. Unknown crash usage is recorded when discovered,
so rolling budgets include it; retries reuse the durable receipt timestamp.
Generic native-session recovery refuses external sessions because it cannot
recover vendor state or infer that a detached container is stopped.

To discover active external sessions on startup, list them with
`SessionQuery(runtime_name="external_agent", status=...)` for `SessionStatus.PENDING`,
`SessionStatus.RUNNING`, and `SessionStatus.INTERRUPTING`. A crash during settlement
can also leave a `COMPLETED`, `FAILED`, or `INTERRUPTED` session without its matching
terminal event or with an unfinished task. To find those runs too, omit the status
filter and check the terminal events and attached tasks. Follow the ownership and
quiescence requirements above before calling `recover_external_agent_run`.

Supported request controls are agent name, messages, metadata, labels, deadline,
budget limits and exact ordinary-task ownership. Native-loop settings such as
`max_steps`, structured-output tools, thinking and environment selection are
rejected; configure the adapter's model, effort, launcher and `output_schema`
instead. External runs cannot resume, fork or capture execution snapshots, and
are not replayable native trajectories.

### The process died after the answer

`run_external_agent` completes the session and then its task before it returns. If the
process dies right after the call, before your code saves its own summary or copies files
out, the run is already finished in Cayu and your application has no record of its session
ID.

Give the request a label with your application's own ID for the run, and look the session
up by that label before starting another run:

```python
from cayu import Message, RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import run_external_agent
from cayu.sessions import EventQuery, SessionQuery, SessionStatus


async def _result_output(app, session_id):
    events = await app.session_store.query_events(
        EventQuery(
            session_id=session_id,
            event_type="custom.external_agent.result",
            limit=1,
        )
    )
    if not events:
        return None
    return events[0].event.payload.get("output")


async def finished_run(app, run_id):
    page = await app.session_store.list_sessions(
        SessionQuery(labels={"run_id": run_id}, status=SessionStatus.COMPLETED, limit=1)
    )
    if not page.sessions:
        return None
    return await _result_output(app, page.sessions[0].id)


async def run_or_collect(app, adapter, run_id, prompt, *, labels=None, authorize=None):
    # Read all sessions for this run_id in one unfiltered listing so a run that
    # finishes between two status queries can't be missed and started twice.
    sessions = []
    query = SessionQuery(labels={"run_id": run_id})
    while True:
        page = await app.session_store.list_sessions(query)
        sessions.extend(page.sessions)
        if page.next_cursor is None:
            break
        query = query.model_copy(update={"cursor": page.next_cursor})

    completed = next(
        (session for session in sessions if session.status is SessionStatus.COMPLETED), None
    )
    if completed is not None:
        return await _result_output(app, completed.id)

    open_statuses = {SessionStatus.PENDING, SessionStatus.RUNNING, SessionStatus.INTERRUPTING}
    open_session = next((session for session in sessions if session.status in open_statuses), None)
    if open_session is not None:
        raise RuntimeError(
            f"Run {run_id} is still {open_session.status.value}; rejoin or recover it first."
        )

    interrupted = next(
        (session for session in sessions if session.status is SessionStatus.INTERRUPTED), None
    )
    if interrupted is not None:
        raise RuntimeError(
            f"Run {run_id} was interrupted; check session.interrupted before starting a new run ID."
        )

    result = await run_external_agent(
        app,
        RunRequest(
            agent_name="vendor-review",
            messages=[Message.text("user", prompt)],
            labels={**(labels or {}), "run_id": run_id},
            execution_deadline=ExecutionDeadline.after(600),
        ),
        adapter,
        prompt=prompt,
        authorize=authorize,
    )
    return result.output
```

This pattern assumes one caller owns a given `run_id` at a time, including during recovery.
Because the lookup and `run_external_agent` call are not atomic, serialize attempts for the
same `run_id` across workers (for example with a task `concurrency_key`) and wait for any
previous owner to stop before collecting or starting another attempt.

Labels set on `RunRequest` replace the ones a worker's task would otherwise give the
session, and labels also decide who may see the session. When starting from a worker's
task, pass the task's own labels along with the new one:
`labels={**task.invocation.access_labels, "run_id": run_id}`.

What each session status under that label means:

- **Completed (`SessionStatus.COMPLETED`).** The run finished. Read its answer from the
  session's stored `custom.external_agent.result` event, under `output`, and don't start
  the CLI again. The session transcript keeps the answer only as text, and the task's
  result holds only `session_id`.
- **Failed (`SessionStatus.FAILED`).** The run is settled too; its reason is in the
  session's `session.failed` event and in the task's `error`. A `custom.external_agent.result`
  event in a session that isn't `completed` doesn't prove success (the run can fail
  afterward on `output_schema` validation or a budget check), so `finished_run` ignores
  any session that isn't `completed`.
- **Interrupted (`SessionStatus.INTERRUPTED`).** The run was stopped or cancelled (for
  example by `cayu task cancel`, operator interruption, caller cancellation or
  `recover_external_agent_run`), and its reason is in the session's `session.interrupted`
  event. `finished_run` returns `None`, and `run_or_collect` refuses to start another CLI
  under the same `run_id` so a cancelled run isn't silently repeated; inspect why it stopped
  and use a new `run_id` if you want another run.
- **Still running (`pending`, `running` or `interrupting`).** A CLI may still be live.
  Don't start another run or reuse its login. For a run started with `keep_in`, go on with
  it as [the next section](#go-on-with-a-run-after-a-restart) says. Otherwise settle it
  first: with `recover_external_agent_run` for an unleased run, or for a worker's task
  (which that helper refuses without `keep_in`), through the recovery of lost tasks
  (`cayu guide lost-worker`).

With a worker's task (`task_id=task.id`), `run_external_agent` completes that task before
it returns. If the process dies in code that follows the call, that task is already
complete and won't run again, so its remaining steps are lost. Put work that follows the
run, such as copying files out or saving a summary, in a task of its own, or start it from
the finished session.

If the process dies between the session's completion and the task's completion, what
happens to the task depends on how it is recovered. For an unleased run (when `task_id`
was omitted) or a run started with `keep_in`, `recover_external_agent_run` completes the
outstanding task once it sees the completed session. For an ordinary worker-owned task
without `keep_in`, `recover_external_agent_run` refuses it and lost-worker task recovery
(`cayu guide lost-worker`) can't restart it even with `TaskCreate(restartable=True)`:
`restart_abandoned_task` refuses any task with an attached session, so reconciliation
settles it as `cancelled` although the run finished. Call `finished_run` with the run's
own ID wherever a run is queued or started, and don't read the task's status as the
run's.

### Go on with a run after a restart

By default the CLI is killed when the process that started it ends. With `keep_in`, the CLI
of a Claude Code run outlives that process, and the next one goes on with it:

```python
from cayu.external_agents import (
    ClaudeAgentAdapter,
    local_agent_launch,
    recover_external_agent_run,
    rejoin_external_agent_run,
)

KEEP_IN = "/var/lib/my-service/claude-runs"

adapter = ClaudeAgentAdapter(
    model="claude-sonnet-5-5",
    launch=lambda _context: local_agent_launch(cli="claude", cwd=checkout, keep_in=KEEP_IN),
)

async def after_restart(app, session_id):
    try:
        result = await rejoin_external_agent_run(
            app, session_id, adapter, keep_in=KEEP_IN, authorize=authorize
        )
        return result.output
    except ValueError as refused:
        # Another process may own the run, it may be over, or its CLI may be gone.
        print(refused)
```

Each kept run has a directory in `KEEP_IN` that is named after its session ID, so a service can
find its runs there when it starts. Directories named `state-...` belong to those runs.
**Nothing in Cayu looks there by itself**, so your service has to, each time it starts:

```python
import asyncio
from pathlib import Path

async def when_the_service_starts(app):
    kept = [run.name for run in Path(KEEP_IN).glob("*") if not run.name.startswith("state-")]
    # One run that ends in an error doesn't stop the others.
    return await asyncio.gather(
        *(after_restart(app, session_id) for session_id in kept), return_exceptions=True
    )
```

`linux_agent_launch` takes `keep_in` too. The directory is made for you, must be writable by
your user alone, and has to be on a disk that survives the restart.

A small keeper process holds the CLI's input and output, and writes both to a log before it
passes them on. `rejoin_external_agent_run` reads that log from the start, records what isn't
stored yet, and then follows the CLI live. The run ends as it would have without the restart.
Pass the same adapter settings, launcher, `output_schema` and `authorize` as before. Before
anything else, rejoining compares the settings, the `keep_in` and the protected secrets with
those of the start. If one differs it is refused by name, and the CLI goes on undisturbed. It
never starts a CLI.

After you changed a secret, the run can't be rejoined: its log may hold the old value, which
would no longer be redacted. That goes for the launcher's secrets and for your app's. Rejoin it
with the old value, or settle it with `recover_external_agent_run`.

What happens to each thing the CLI did, when the first process died at that moment:

| In the log | After rejoining |
| --- | --- |
| Text, a tool call or result, a model name, a raw event | Recorded once. What was stored already isn't stored again. |
| Token usage of a model step | Counted once, against the run's own budget limits. |
| A tool request that nobody answered | `authorize` is asked, again if it was asked before. The CLI waits until then. |
| A tool request with an answer | Not asked again. The CLI got the answer and went on; its result is in the log. |
| The final answer | Recorded, and the session and task are completed. |

So `authorize` may be called twice for one request, by one process after the other. Make what it
does safe to repeat.

**Only one process has a run**, for as long as that process lives. It holds a file lock in the
run's directory, which ends with the process. While the first one still exists, even if it hangs,
rejoining and recovering raise `ValueError` with its process ID. If it hangs, end it first. Two
services that share `KEEP_IN` can both try: one of them gets the run. `KEEP_IN` needs a file
system whose locks work, so prefer a local disk.

What time away means:

- **The deadline** goes on. The keeper stops the CLI when it passes, and rejoining then
  records what the CLI did until then and raises `ExecutionDeadlineExceeded`. If the CLI had
  given its final answer before that, you get the answer.
- **The budget** is checked when usage is recorded, so not while nobody is connected. The CLI
  can pass it by what it spends until it needs an answer, ends, or you rejoin. A rejoin first
  records everything in the log, also when it is stopped meanwhile or the deadline has passed,
  and only then judges the budget and goes on. A limit it crossed is reported however
  the run ends, and a run that ended for another reason keeps that reason.

`rejoin_external_agent_run` also raises `ValueError` and changes nothing when the store still
shows the old owner alive, which can take a moment after it died, or when the CLI never got its
prompt. If the keeper was killed with the CLI, for example by a service manager, the rejoin still
records what the log holds: a run that had its answer completes, and any other fails. When the
run can't go on, or is over and its files are still there, settle it with
`recover_external_agent_run(app, session_id, keep_in=KEEP_IN, evidence_id=...)`. It stops the
CLI, records the interruption with unknown usage, and deletes the run's files. If the process
died after the session completed but before the task did, it completes the task.

If something fails before your new process reached the CLI (the store is away, or the SDK isn't
installed), rejoining raises `ValueError` too. The CLI and its log are left alone, so you can try
again. Once it reached the CLI, a failure ends the run, as it does in the first process.

One failure can't end it: the session store fails just when the run's token usage or its budget
check is to be stored. Ending the run would lose what it spent. The CLI is stopped, the session
stays `running` and the log stays in `KEEP_IN`. A warning that starts with "A kept run couldn't be
settled" names the session. Nothing tries again by itself, also not once the store is back: the
run waits until somebody calls `rejoin_external_agent_run`, which can be the same process or the
next one when it starts. That call counts the usage and ends the run. The sweeps for orphaned
and abandoned sessions leave external sessions as they are. `recover_external_agent_run` ends the run too, but it
records the usage as unknown and deletes the log.

Cancelling the call always ends the run, once your process has taken it over. Before that (the call
is still comparing the setup, or waits for the store) a cancel changes nothing, and neither does
one that comes when the rejoin has just failed in this way.

#### Runs of a task worker

A handler that starts its run with `keep_in` leaves the CLI running when its worker's process
dies. Start `continue_kept_runs` beside the next worker, and it goes on with the run under the
same task:

```python
import asyncio

from cayu import RunRequest
from cayu.deadlines import ExecutionDeadline
from cayu.external_agents import (
    continue_kept_runs,
    rejoin_external_agent_run,
    run_external_agent,
)
from cayu.tasks import run_task_worker

async def start(app, task, worker_id):
    request = RunRequest(
        agent_name="reviewer",
        messages=[],
        execution_deadline=ExecutionDeadline.after(3600),
        task_id=task.id,
        task_worker_id=worker_id,
        task_lease_expires_at=task.lease_expires_at,
    )
    await run_external_agent(
        app, request, adapter, prompt=task.input["prompt"], authorize=authorize
    )

async def go_on(app, task, worker_id):
    await rejoin_external_agent_run(
        app, task.session_id, adapter, keep_in=KEEP_IN, authorize=authorize,
        task_worker_id=worker_id, task_lease_expires_at=task.lease_expires_at,
    )

async def work(app, worker_id, stop):
    async with asyncio.TaskGroup() as group:
        group.create_task(continue_kept_runs(
            app, go_on, keep_in=KEEP_IN, worker_id=f"{worker_id}-kept", stop=stop
        ))
        group.create_task(run_task_worker(
            app, app.task_store, start, worker_id=worker_id, stop=stop
        ))
```

For each run in `KEEP_IN` it waits until the process that had it has ended and the worker's
lease has expired. The shorter `lease_seconds` of the worker that starts the run, the sooner the
next one takes over; the default is five minutes. Until then the CLI works on, and waits when it
asks for a tool. No other worker gets the task meanwhile, also none without these files.

- **It looks into `KEEP_IN` once, when it starts.** So whatever supervises a worker has to start
  it again after it died. A run of another worker that starts later and dies is found by that
  worker's own restart, not by the ones that are still running.
- **A task that was cancelled while nobody had it** is settled as cancelled, and its CLI stopped.
- **After the deadline** the task fails with `ExecutionDeadlineExceeded`, as it would have.
- **A run that can't go on is left as it is, and the log names it**: when your handler didn't
  rejoin it, when its files are held in another container, or when another task has taken the
  task's concurrency key between the end of the lease and the takeover. Its CLI runs until the
  deadline, and its task belongs to no worker. Start `continue_kept_runs` again, for example by
  restarting the worker, or settle the run with `recover_external_agent_run(app, session_id,
  keep_in=KEEP_IN, evidence_id=...)`. That cancels the task.
- **After a reboot, or in a new container,** the CLI is gone, and a run can't be settled with its
  files. The log says so. Settle it with `quiesce=...` in place of `keep_in`, and delete its
  directory.
  This also settles a task whose cancellation was still pending, once its worker's lease expired.
- **A worker that is asked to stop** still ends its run and its CLI, as without `keep_in`, or
  finishes them first. Only a worker that is killed or crashes leaves its CLI running.
  [`keep_on_stop`](#leave-the-cli-running-when-the-worker-stops) changes that.
- **Without Linux** a process can't be waited for. A run that is still held at the start is left,
  and named in the log.

##### Leave the CLI running when the worker stops

A deploy or a restart asks the worker to stop, which ends a kept run like any other. To have the
next worker go on with it, start the CLI with
`local_agent_launch(..., keep_in=KEEP_IN, keep_on_stop=True)`, or `linux_agent_launch` with the
same two options, and create the task with `TaskCreate(restartable=True)`. The worker then leaves
the CLI alone, gives the task up at once, and the next worker's `continue_kept_runs` goes on with
the run without waiting for a lease.

- **The CLI must survive the stop of the service.** If the service manager ends it too, the next
  worker records what the CLI did until then. Unless it had finished its answer, the task fails
  with an error that says so and names this option. It isn't run again by itself, because the
  CLI may already have changed something. Read the paragraph on service managers below before you
  turn the option on.
- **Only the end of the process leaves a run.** A run that is cancelled, that passes its deadline or
  its budget, or whose session is interrupted ends with its CLI, also while the worker stops.
- **A run whose CLI has no prompt yet** ends, and its task goes back to the queue.
- **Without `restartable=True`** the worker goes on with the run until its grace time is over. A
  process that is killed then leaves the CLI as a crash does.
- **Call `run_external_agent` in the handler itself**, not in a task that the handler creates. From
  such a task the run ends as without the option.
- The option works for workers that `cayu worker` runs. A process of your own that only sets
  `stop` ends its runs as before.

Before you go back to a version of Cayu without `continue_kept_runs`, finish, recover or cancel
the kept runs of your workers: an older version can't read their tasks' handoffs.

**A service manager may kill the keeper too.** systemd ends every process of a service when it
stops or restarts it. That is `KillMode=control-group`, the default, and `KillMode=mixed` does
the same to every process but the main one. Only `KillMode=process` leaves the keeper running.
systemd advises against that setting, since it applies to everything else the service started. A
container that is stopped ends the keeper as well. And a shutdown that cancels the run still
stops the CLI, as without `keep_in`: only a process that ends without cancelling leaves it
running, or a worker's stop with `keep_on_stop`.

**The log holds the prompt, the tool output and anything secret in them**, unredacted, in a
directory only your user can read. The files are deleted when the run is settled: by
`run_external_agent`, by `rejoin_external_agent_run` or by `recover_external_agent_run`. Nothing
else deletes them. They stay when the store can't confirm at that moment that the session has
ended; recovering the run then deletes them. A run that nobody comes back to stays on disk after its deadline, so when your
service starts, rejoin or recover every run it finds in `KEEP_IN`.

#### Keep a run going inside its sandbox across controller replacement

`keep_in` keeps the keeper on the controller's own filesystem, so replacing the controller's
container ends the keeper and the CLI with it. When the CLI runs in a sandbox that outlives the
controller — a container on a persistent Docker host, a Cayu Cloud `BrokeredSandboxRunner`, or a
`SidecarProtocolRunner` (`KubernetesSandboxRunner` / `LambdaMicroVMRunner`) — pass `keep=True`
(and optionally `keep_on_stop=True` for restartable task workers) to `docker_agent_launch` or
`runner_agent_launch` instead:

```python
adapter = ClaudeAgentAdapter(
    model="claude-sonnet-4-6",
    launch=lambda _context: docker_agent_launch(
        image="my-claude-image",
        cli="/usr/local/bin/claude",
        workspace=checkout,
        network="my-internal-net",
        environment=env,
        keep=True,
        keep_on_stop=True,
    ),
)
```

- **No shared local directory.** The keeper runs inside the sandbox and the run's immutable
  locator, 32-byte HMAC-SHA256 signing key, settings digest, deadline, budget limits, and
  monotonic controller epoch live in `app.session_store` (`cayu_kept_external_runs`). Call
  `rejoin_external_agent_run`, `continue_kept_runs`, `recover_external_agent_run`,
  `list_kept_runs`, and `drop_kept_run` with `keep_in=None` (the default on rejoin/continue/list)
  from any replacement controller container sharing the store.
- **Docker (`docker_agent_launch(..., keep=True)`).** The container's PID 1 is bounded to
  `deadline + close_timeout_s` (never `sleep infinity`) and labeled with the session, instance,
  and expiry so even a crash before the store write cannot leak a running container forever. The
  keeper runs as container root inside `/run/cayu-keeper` (`0700`) and drops the CLI child to the
  workspace's `uid:gid`. Rejoin attaches by immutable container ID, verifies image, network,
  workspace mount, and labels, and removes the container once the session is settled (or reads the
  signed log via `docker cp` if the container already stopped after its deadline).
- **Brokered sandboxes (`runner_agent_launch(..., keep=True)` on `BrokeredSandboxRunner`).** The
  keeper runs as a long-running interactive command bounded by the remaining deadline, while each
  controller's stand-in connects through a separate relay command. A replacement controller passes
  `runner=None, sandbox_broker=broker_client, keep=True` (or its own reattached
  `BrokeredSandboxRunner`) so Cayu reattaches by `sandbox_id` and starts a fresh
  `SandboxLeaseKeeper` to keep renewing the sandbox lease. If no controller returns, the keeper
  stops the CLI at the deadline and the broker destroys the sandbox when its unrenewed lease
  lapses. A guest login home (`guest_secret_env` / `guest_secret_files`) stays intact when leaving
  on `keep_on_stop=True` and is removed on final settlement or explicit cancellation.
- **Sidecar runners (`KubernetesSandboxRunner`, `LambdaMicroVMRunner`).** Start the initial runner
  with a numbered `owner_epoch` (at least `1`) so the sidecar's owner fence enables carry-over.
  When creating the replacement runner, pass a strictly higher `owner_epoch` together with
  `carry_commands=(keeper_command_id,)` (from `list_kept_runs(session_store=...)`) so its owner
  claim carries the running keeper forward instead of cancelling it. Rejoin verifies `carry_commands`
  before claiming the sidecar. On `keep_on_stop=True`, the stopping controller calls
  `runner.detach_commands()` so closing its runner leaves the keeper running.
- **What cannot survive controller replacement.** In-process `ExternalAgentGateway` grants,
  in-process SDK MCP servers, and egress adapters with `supports_reconnect=False` die with the
  controller container and are rejected up front when `keep=True` is set. Use a model endpoint
  that outlives the controller (such as an external gateway or guest login).
- **Signed log verification and shared-UID trust note.** The keeper receives its 32-byte `mac_key`
  and `nonce` once over private stdin (never argv, environment, or disk) after calling Linux
  `prctl(PR_SET_DUMPABLE, 0)` and `prctl(PR_SET_CHILD_SUBREAPER, 1)`. Every log frame carries a
  sequence number and hash-chained HMAC-SHA256 tag verified strictly on the controller host; any
  truncation, modification, replay, or forged `END` frame fails verification, and a killed sandbox
  without a signed `END` fails cleanly rather than fabricating completion. On Docker, root-only
  `/run/cayu-keeper` (`0700`) separates the keeper from the non-root CLI. On shared-UID sandboxes
  such as `BrokeredSandboxRunner` (`system_execution_mode="shared"`), protecting the keeper's
  in-memory `mac_key` against same-UID `/proc/<pid>/mem` reads relies on the sandbox kernel
  enforcing `PR_SET_DUMPABLE=0` and dropping `CAP_SYS_PTRACE`.

#### List and drop kept directories nobody comes back to

When a service was removed or moved, stopped using `keep_in`, or its session was deleted, inspect
and clean up leftover directories on demand with `list_kept_runs` and `drop_kept_run` from
`cayu.external_agents`, or from the CLI:

```bash
cayu kept-runs list /var/lib/my-service/claude-runs --sqlite sessions.db
cayu kept-runs drop /var/lib/my-service/claude-runs SESSION_ID --sqlite sessions.db
```

- **Read-only listing.** `list_kept_runs(keep_in, session_store=...)` scans `keep_in` once without
  taking the controller lock, so live controllers, `rejoin_external_agent_run` and
  `continue_kept_runs` never contend with it. It reports each run's session ID, age, deadline,
  whether a CLI or controller still runs, whether the session still exists in the store, and
  whether it can be dropped. It never exposes prompts, tool outputs, log contents or control
  nonces.
- **Safe removal.** `drop_kept_run(keep_in, session_id, session_store=..., task_store=...)`
  removes the run directory and its companion `state-*` directory inside `keep_in`. Unrelated
  subdirectories with no kept-run files are ignored by listing and refused without modifying them.
  It refuses while a controller or keeper/guard holds the directory, while the matching session is
  still open in the store, or while `task_store` still has an unsettled worker task needing the
  kept run (settle those with `continue_kept_runs`, `rejoin_external_agent_run`, or
  `recover_external_agent_run` instead). There is no background timer or automatic sweep.
- **Orphaned volumes without a store.** When the database is gone, pass
  `allow_without_session_store=True` (or `--no-store` on the CLI). Both the controller lock and
  the keeper/guard lock must still be free.
- **Deleting a session.** `CayuApp.delete_session` and `cayu session delete` remove stored session
  records, not worker-local `keep_in` directories on disk. Once the session is deleted,
  `drop_kept_run` and `cayu kept-runs drop` allow dropping its leftover directory (provided no
  controller or keeper/guard still holds it).

Not covered:

- another machine, a rebooted one or a replaced container. The CLI is gone there;
- Codex. The launch is refused;
- `ExternalAgentGateway` and an MCP server inside your process. They end with it, so the launch
  is refused.

SDK text, tool observations and final results appear as `custom.external_agent.*`
events. Usage appears as normal `model.completed` events, so session inspection,
usage summaries, the budget store and the dashboard use the usual projections.
Repeated observation IDs are idempotent; conflicting payloads fail. What can't be stored, such as
text with a NUL byte, ends the run, and `custom.external_agent.not_stored` says in its place what
is missing (`observation`, its `id`) and why (`reason`); `session.failed` has both as `codes`. An observation
is limited to 8 MiB. A run has no limit on how many it makes: its deadline and its budget
end it, and an event its session store can't take is refused by the store. Secret redaction
handles text split across SDK chunks. An interrupted call records unknown usage
rather than implying that it was free.
SDK tool-call and result observations retain bounded names, IDs, type and status.
Arguments, commands, file changes and result content are published only by the
native permission/tool bridge under the tool's publication contract, including
MCP manifest admission and private-argument controls. Permission-only built-in
tools refuse approval argument edits: the SDK consumes permission for the
original invocation and cannot apply the edited arguments.
Guest stderr is discarded instead of entering service logs. The Codex transport rejects a
frame over 8 MiB, since a guest that never ends its line would otherwise be read into
memory without end. It reads the next frame once the run took the last, so a guest that
writes faster than its run is recorded waits on its own pipe. Notifications outside a turn
are not kept. Only what Codex sends for a turn before it answered the turn's start has to
be held, and that may be as large as one frame.

Budgets are **after-step checks**. The harness makes its own model calls, so Cayu
cannot reserve their spend. Reservation-based limits are refused before setup.
The gateway records final upstream token usage using the normal price book for
cost estimation. It serializes model calls across all capabilities for the same
run, commits each receipt, and checks the budget before admitting another call.
Direct guest HTTP requests follow the same accounting path. Each response is
buffered up to 64 MiB before delivery so provisional stream counters cannot admit
more work. SDK counters are ignored when the gateway owns accounting.
For custom launchers without this gateway, Claude consumes final per-message
stream usage and Codex converts cumulative SDK counters to deltas; these
observations cannot enforce admission of calls made independently by the guest.
Claude's final USD total enters the existing reported-cost projection,
which retains provider receipts separately from estimated budget authority and
does not add a second charge to the token-derived ledger. Missing or interrupted
upstream receipts remain unknown. A fully received non-success response records
zero usage, so a transient rejection does not prevent a budgeted retry. The
gateway declares the upstream usage dialect and persists normalized counters,
including authoritative zero counts. A single admitted call can exceed the budget;
the gateway refuses further model and native-tool calls after its receipt is
recorded. If receipt publication fails, every capability for that run stops
admitting work; the run cannot complete successfully with unsettled accounting.
Limits with
`action="notify"` report the threshold without interrupting the run.

## Let the CLI read the project's own instructions

By default a run gets its instructions from your application alone: neither CLI reads the
folder's instruction files or searches the web. To run one as a person would run it in that
folder, turn on what it needs:

```python
claude = ClaudeAgentAdapter(
    model=None,
    launch=launch,
    setting_sources=("project",),
    tools=("Read", "Grep", "Glob", "WebSearch", "WebFetch"),
)
codex = CodexAgentAdapter(model=None, launch=launch_codex, project_docs=True, web_search=True)
```

| | Claude Code | Codex |
| --- | --- | --- |
| The project's instructions | `setting_sources=("project",)` reads its `CLAUDE.md` | `project_docs=True` reads its `AGENTS.md` |
| Web search | name `WebSearch` and `WebFetch` in `tools` | `web_search=True` |

Codex's search runs at the model provider, and a Cayu gateway refuses a request that offers
a provider's own tools. So `web_search=True` needs Codex's own login: the adapter refuses
it with `base_url`, and a run whose launch passes `codex_proxy_overrides` fails before
Codex starts.

`setting_sources` takes the Agent SDK's names, `"project"`, `"user"` and `"local"`. With
`"project"` Claude Code also loads that folder's settings, and the hooks in them run
commands, so use it for a folder you trust or in a sandbox. Your `authorize` callback is
still asked about each tool call.

Both read the files in the folder, which the author of a change under review can edit. To
give either agent the instructions of a commit you trust instead, leave these options off,
read the text with `read_workspace_instructions(...)` from `cayu.environments`, and put its
`content` in the prompt. `cayu guide docs/runtime-contracts#instructions-from-a-commit` has an
example.

## Record a CLI's own behaviour

By default Cayu stores only what a session needs. To measure a CLI itself, for example
which model it picks, what it searched for or how much of a quota window is used, set
these options on either adapter:

```python
adapter = ClaudeAgentAdapter(model=None, launch=launch, raw_events=True)
```

- `model=None` passes no model, so the CLI uses its login's default. The model it
  reports is recorded in a `custom.external_agent.model` event, and the run's later
  events, usage and cost carry that name. The session itself is created before the CLI
  starts, so its `model` reads `cli-default`. A spend cap checks the model's price before
  the first call, so a run with a cap must name its model, unless the limit sets
  `allow_unpriced`.
- `raw_events=True` adds a `custom.external_agent.raw` event for each event the CLI
  wrote, unchanged under `payload["event"]`: Claude Code's `system`/`init`,
  `rate_limit_event`, `assistant`, `user` and `result` events, and Codex's app-server
  messages, including those the SDK doesn't know. Partial messages and deltas are left
  out: a complete event repeats their text, and a secret split across two pieces
  couldn't be recognized in either.

Codex's raw events are its app-server's messages, not the lines `codex exec --json`
prints, so a parser written for those finds nothing in them. Read `event.get("method")`,
and skip the replies to requests, which have none:

| What | `method` | Where |
| --- | --- | --- |
| The end of a turn | `turn/completed` | `params.turn` |
| A command | `item/completed` | `params.item`, its `type` is `commandExecution` |
| A web search | `item/completed` | `params.item`, its `type` is `webSearch` |
| Token usage | `thread/tokenUsage/updated` | `params.tokenUsage` |

The secrets Cayu knows (the app's redactor, the launcher's and the gateway's) are scrubbed
from each raw event, also where they are escaped inside JSON text. A credential only the
CLI knows, such as its own login, is not known to Cayu, and neither is a secret a model
spells out in pieces across separate events.
A login given to `runner_agent_launch` as `guest_secret_env` or `guest_secret_files` is
known, and is scrubbed like the others.
Everything else is stored: commands, file contents, tool arguments and results, including those of native
Cayu tools, without the tool's publication contract. Leave the option off when a tool's
arguments are private.

An event that can't be stored, because it is larger than a stored event may be or holds a
NUL byte, is recorded as `payload["omitted"]` with the reason and its size, and the run
goes on. There is no limit on how many a run records, so a long run with `raw_events`
stores as much as its CLI wrote. Those events also take memory: always with
`InMemorySessionStore`, the default, and with any store while a session or run spend limit
is checked, which reads the session's events. Leave `raw_events` off for a CLI you don't
trust.

When a run fails, `ExternalAgentError.codes` says why in the CLI's own codes, and the
session's `session.failed` event and the task's error carry the same `codes`:

| CLI | Codes |
| --- | --- |
| Claude Code | `subtype` (such as `error_max_turns`), `terminal_reason`, `api_error_status` |
| Codex | `status` (such as `failed` or `interrupted`), `error_info` (such as `usageLimitExceeded`), `http_status_code` |

`codes` is empty when the CLI gave none, for example because it crashed. When the
sandbox's host stopped the CLI, `codes["interrupted"]` names why (see
[Run the CLI in a Cayu runner](#run-the-cli-in-a-cayu-runner)). The error text
in the CLI's final event is content, so only `raw_events=True` keeps it. Text Claude Code
writes as an answer is recorded as text either way, and that can be an error message.

When a run ends because the login's quota window is used up, the codes also hold
`quota_window` and `quota_resets_at` (Unix seconds), read from the last quota report the
CLI wrote: Claude Code's `rate_limit_event` with `status` `rejected` and no overage
allowed, or, when Codex's `error_info` is `usageLimitExceeded`, its
`account/rateLimits/updated` windows at 100% (with several used up, the one that resets
last). A CLI that dies without a final event, after it reported such a window, gives the
same codes. They need no `raw_events`. `ExternalAgentError.retry_at` gives the same time as a
`datetime`, and is `None` for any other failure. A run's task is an ordinary task, so
to try again then, create the next one for that time:

```python
from datetime import UTC, datetime

from cayu.tasks import TaskCreate

try:
    await run_external_agent(app, request, adapter, prompt=prompt)
except ExternalAgentError as error:
    if error.retry_at is None or error.retry_at <= datetime.now(UTC):
        raise
    await app.create_task(
        TaskCreate(
            type="cli-run",
            concurrency_key=f"login:{login}",
            input=run_input,
            available_at=error.retry_at,
        )
    )
```

A worker that stops before it creates that task can read the time from the failed task's
`error["codes"]`.

## Sandbox and credential gateway

To contain the CLI, run the whole CLI in a sandbox, because its built-in tools
run beside it. `local_agent_launch` does not do this. The SDK client stays in the
service and talks to the CLI over tunneled stdio.
For Codex inside an isolated container, select `sandbox="external"` so its
app-server uses that existing boundary instead of starting a nested bubblewrap
sandbox. Native approval callbacks still apply. Set `workspace_read_only=True`
on the Docker launcher when the guest must not modify the checkout; the mount
is then enforced read-only by Docker. The launcher remains responsible for
filesystem and network containment in external sandbox mode.

`docker_agent_launch` allocates a container, mounts only the prepared checkout,
executes the CLI as the checkout's numeric owner, and removes the whole container
on exit. It verifies that the selected Docker network is `--internal`; host,
bridge and default networks are refused. The application owns the image, network,
and the service endpoint reachable from that network. An internal network blocks
external routing but does not by itself restrict host services or peer containers:
deploy a host firewall allowing only the gateway and disable inter-container
communication. Treat Docker access as privileged service authority.

The image must contain the exact SDK-compatible CLI at the configured absolute
path, plus the tools needed by the workload. Do not mount a host home, Docker
socket, credentials or shared repository mirrors. The launcher's environment is
explicit, and both adapters blank inherited host variables. The Docker and runner
launchers refuse guest API keys and subscription tokens; `local_agent_launch`
accepts them, because there is no guest boundary to keep them behind.
`runner_agent_launch` takes a CLI's own login by reference instead; see
[The CLI's own login in a runner](#the-clis-own-login-in-a-runner).
A custom sandbox launcher must provide the same isolation
and process-tree cleanup contract through `ExternalAgentLaunch.close`.

The gateway forwards only configured paths and models, refuses redirects, adds
service-owned authentication headers and issues a short-lived bearer capability
per run. Revocation cancels and joins active model and MCP requests. It also
closes idle upstream streams, and deadlines cover the entire request and stream.
Mount the router only on the private sandbox interface; it is not a general proxy.
It supports stateless Messages and Responses requests with client-executed tools
and inline attachments. Anthropic inline text/PDF citations can be carried into
later requests. Prompt-cache writes support the five-minute lifetime; one-hour
writes are rejected because their distinct price is not yet accounted for.
Provider-hosted tools, remote attachment URLs, stored
response/file references, background execution and unknown request fields are
refused. Guest beta headers are discarded; any required beta header belongs in
the trusted route configuration. Codex hosted web search is disabled. Guest
capability values travel through the launcher's environment, not host command
arguments.

The [production setup](#production-setup-docker-and-the-gateway) shows the
gateway and the Docker launcher wired together, including the uvicorn server that mounts `gateway.router` on the
internal network's host address.

For Codex, pass the fixed capability route base URL to `CodexAgentAdapter` and put
its token in `CAYU_MODEL_PROXY_TOKEN`. The adapter configures an OpenAI Responses
provider requiring only that scoped proxy token. `ExternalAgentLaunch` can also
supply per-run `mcp_servers` for Claude and `codex_config_overrides` for Codex.
Use service-side API credentials. Products should not expose subscription login
flows without the provider's required authorization. Consult the current
[Claude Agent SDK documentation](https://platform.claude.com/docs/en/agent-sdk/overview)
and [Codex app-server documentation](https://developers.openai.com/codex/app-server/).

## Launchers without Docker

A launcher is an async context manager that receives the run's
`ExternalAgentContext` and yields an `ExternalAgentLaunch`; pass it to an adapter as
`launch=`. `docker_agent_launch` is one launcher. Where there is no Docker daemon,
use `runner_agent_launch`, `local_agent_launch` for trusted code and tests, or
write your own.

### Run the CLI in a Cayu runner

`runner_agent_launch(runner=..., cli=..., environment=..., cwd=None, timeout_s=None)`
runs the CLI inside any runner whose `interactive_process_capability()` returns a
`RunnerInteractiveProcessCapability`. `LambdaMicroVMRunner` provides one through
its sidecar. Each CLI process runs in its own PID namespace in the MicroVM,
so closing it confirms that every process the CLI started has exited, including
processes that left its process group. `BrokeredSandboxRunner` provides one
through Cayu Cloud's sandbox broker, so a Cloud Agent can run the CLI in a
sandbox it gets from Cloud, with no cloud-provider credential. That needs a Cayu
Cloud whose broker supports interactive commands, which its sandbox records say
(`interactive_commands`); with any other, the runner offers no capability and
`runner_agent_launch` refuses it before starting anything. A brokered sandbox
has no port forwarding (see
[Model access from a runner](#model-access-from-a-runner)), so the CLI there
reaches the model over the sandbox's own egress. Another sandbox plugs in
by implementing the capability on its runner; the launcher and the adapters stay
the same.

Cayu Cloud can hand a sandbox to another broker, for example while it is updated. That
stops the commands running in it and keeps the sandbox and its files. A run whose CLI was
stopped this way raises `ExternalAgentError` with `codes["interrupted"]` set to
`broker_handover`, which the failed task's `error["codes"]` holds too. Nothing went wrong
with the CLI or its work, so a task handler can start the run again, in the same sandbox;
the CLI starts from the prompt, with whatever files the first run left. A CLI that crashed
has no such code. A runner of your own reports it through
`RunnerInteractiveProcess.interrupted`, and a launcher of your own through
`ExternalAgentLaunch.interrupted`.

If a failed start cannot confirm process cleanup, the capability must call
`retain_failed_start(error, process)` before re-raising the original error.
Callers recover the handle with `failed_start_process(error)` and retry `close()`
before treating the guest as stopped; this also preserves cancellation identity.

The runner is borrowed: you create it, put the CLI in its image, and close it.
The SDK starts a local stand-in that relays the CLI's arguments and stdio to the
runner over a private Unix socket. The launch's `cwd` is a host directory, because
the SDK starts the stand-in there; in the guest the same path links to the
runner's working directory. `timeout_s` bounds each guest process if the service
disappears without closing it, so derive it from the run's deadline. As with the
Docker launcher, model keys are refused in `environment`. The CLI reaches the
model through the gateway over a port forward; see
[Model access from a runner](#model-access-from-a-runner). The adapters
install a secret protector before starting the CLI; the launcher registers each
process's newly issued secrets before forwarding output. Direct launcher users
that publish output must call `prepared.protect_secrets(protector)` first.

```python
import math
from contextlib import asynccontextmanager

from cayu.external_agents import ClaudeAgentAdapter, runner_agent_launch

@asynccontextmanager
async def launch(context):
    # runner: a runner you own, such as a LambdaMicroVMRunner whose image has the CLI.
    async with runner_agent_launch(
        runner=runner,
        cli="/usr/local/bin/claude",
        environment=model_route_environment,
        timeout_s=(None if (remaining := context.execution_deadline.remaining_seconds()) is None
                   else math.ceil(remaining) + 60),
    ) as prepared:
        yield prepared

adapter = ClaudeAgentAdapter(model=model, launch=launch)
```

To open a brokered sandbox on Cayu Cloud for your own code, use
`open_brokered_sandbox` with `SandboxBrokerClient.from_env()`. It creates the
sandbox, waits until it is ready, renews its lease while the block runs, and
destroys the sandbox when the block ends:

```python
from cayu.sandbox_broker import SandboxBrokerClient, open_brokered_sandbox


async def run_in_brokered_sandbox(work):
    async with (
        SandboxBrokerClient.from_env() as client,
        open_brokered_sandbox(
            client,
            egress_mode="public_web",  # or "allowlist" with egress_hosts=[...], or "none"
            image="coding-agents",
        ) as runner,
    ):
        # Pass `runner` to `runner_agent_launch`, or run commands with `runner.exec(...)`.
        return await work(runner)
```

#### Collect a command after a restart

To keep a non-interactive run (such as `claude -p` or `codex exec`) going in a
brokered sandbox across a worker restart, name the command with
`runner.exec(..., command_id=..., timeout_s=...)`:

- Calling `exec` again with the same `command_id` and the same command waits for
  the first run and returns its result, from this process or another; it never
  runs twice. The same command means the same argv, `cwd`, environment, `stdin`
  and `timeout_s`, and `timeout_s` is required. Keep `output_limit_bytes` the
  same too: changing the limit sent to the broker or any other command field
  under a used id is refused (`SandboxBrokerRefusedError`, code
  `command_id_conflict`).
- Store `runner.sandbox_id` and the command id before starting the command.
  Cancelling the caller of a named command leaves it running in the sandbox. The
  next process opens the sandbox with `sandbox = await client.get(sandbox_id)`
  and `BrokeredSandboxRunner(client, sandbox, lease_keeper=...)`, with a started
  `SandboxLeaseKeeper`, and calls `exec` again.
- Nobody renews the lease while no process is there. The sandbox and the command
  are gone if the lease (`lease_seconds`, 15 minutes by default) runs out before
  the next process takes over, so choose `lease_seconds` to outlast a restart. A
  worker that is stopped in an orderly way calls `runner.detach()` inside the
  block (and stops the returned lease keeper), or leaving the block destroys the
  sandbox.
- A command that a broker handover stopped stays stopped: run it again under
  another id.
- Such a run is an ordinary command. It has none of the adapter's session, usage
  records, approvals or budget checks.

```python
import asyncio

from cayu.runners import ExecCommand
from cayu.sandbox_broker import (
    BrokeredSandboxRunner,
    SandboxBrokerClient,
    SandboxLeaseKeeper,
    open_brokered_sandbox,
)


async def start_command(
    client: SandboxBrokerClient,
    command: ExecCommand,
    command_id: str,
    *,
    save_ref,
    timeout_s: int = 600,
    lease_seconds: int = 900,
):
    async with open_brokered_sandbox(
        client,
        egress_mode="public_web",
        image="coding-agents",
        lease_seconds=lease_seconds,
    ) as runner:
        await save_ref(runner.sandbox_id, command_id)
        try:
            return await runner.exec(command, command_id=command_id, timeout_s=timeout_s)
        except asyncio.CancelledError:
            # Orderly stop: leave the sandbox and running command for the next process.
            keeper = runner.detach()
            if keeper is not None:
                await keeper.stop()
            raise


async def collect_command(
    client: SandboxBrokerClient,
    sandbox_id: str,
    command: ExecCommand,
    command_id: str,
    *,
    timeout_s: int = 600,
    lease_seconds: int = 900,
):
    sandbox = await client.get(sandbox_id)
    keeper = SandboxLeaseKeeper(client, sandbox, lease_seconds=lease_seconds)
    runner = BrokeredSandboxRunner(client, sandbox, lease_keeper=keeper)
    keeper.start()
    try:
        return await runner.exec(command, command_id=command_id, timeout_s=timeout_s)
    except asyncio.CancelledError:
        detached = runner.detach()
        if detached is not None:
            await detached.stop()
        raise
    finally:
        await runner.close()
```

### Run the CLI from a tool

A session's own sandbox, such as one made by `VirtualEgressEnvironmentFactory`, is
created and closed by its environment, so only a tool in that session can use it.
Pass the tool's `ctx.runner` to the launcher:

```python
from cayu.external_agents import CodexAgentAdapter, run_external_agent, runner_agent_launch
from cayu.tools import Tool, ToolResult

class ReviewTool(Tool):
    spec = review_spec

    async def run(self, ctx, args):
        def launch(context):
            return runner_agent_launch(
                runner=ctx.runner,
                cli="/usr/local/bin/codex",
                environment={},
                timeout_s=guest_timeout_s,  # from the run's deadline, as above
            )

        adapter = CodexAgentAdapter(model=model, launch=launch)
        result = await run_external_agent(app, request, adapter, prompt=args["prompt"])
        return ToolResult(content=str(result.output))
```

- `ctx.runner.interactive_process_capability()` is `None` when the sandbox can't open
  interactive processes; the launch then raises `ValueError` before starting anything.
- Every process ends with the tool call, also when the call is cancelled or times out,
  and `ctx.runner` starts no more after it. If the runner can't confirm a stop, the
  call fails; with `ToolSpec(workspace_mutation=True)` the environment also stays
  unusable until a stop is confirmed.
- `CayuApp.drain_environment_cleanups()` and shutdown try an unconfirmed stop again, once
  per call, and don't report the application as settled while a process may still run.
- Each process is recorded as `runner.exec.started` and `runner.exec.completed`. Its
  arguments are left out, because they hold the CLI's prompt and per-run tokens.
- The sandbox's virtual credentials are declared as secrets of the CLI's output, and the
  adapters scrub them from what they record. A tool that reads a process itself gets the
  raw bytes and must remove the process's `secret_values` before returning them.
- Start the session on the app itself. In a run started through `app.access(subject)`,
  `ctx.runner` refuses commands and processes, and a tool can't call `run_external_agent`.

### The CLI's own login in a runner

Where the CLI should run on its own login (a Claude subscription token, a Codex
ChatGPT sign-in) rather than through the gateway, give `runner_agent_launch` the
login by reference. `environment` still refuses model credentials, so a login never
travels in a task's input or a launch's plain settings:

- `guest_secret_env` maps a guest variable, such as `CLAUDE_CODE_OAUTH_TOKEN`, to a
  `SecretRef` or to a host file `Path` holding the value. A line ending after the
  value is dropped.
- `guest_secret_files` maps a path under the guest's `HOME`, such as
  `.codex/auth.json`, to a `SecretRef` or a host file `Path`. The first start writes
  the file, readable only by its owner; later starts of the same launch keep it, because
  the CLI may have refreshed the login there.
- `secret_resolver` (a `Vault`) resolves the `SecretRef`s.

A launch with a login gets a guest `HOME` of its own, so another launch in the same
runner can't run on its account, and setting `HOME` with a login is refused. Closing the
launch removes that directory. If the runner can't run the removal, a warning is logged,
and the login stays there until the runner is destroyed. A login the CLI refreshed goes
with the directory: the next launch starts from your reference again. A runner that
passes environment values as command arguments (`LaunchedRunner`) is refused, since other
processes can read those.

The values are resolved when the launch starts and reach only the guest's processes,
never the SDK's host environment. Each value is a protected secret, and so is each
string under a key naming a key, token or authorization in a JSON login file, so the
recorder scrubs them from every event, raw ones included. A login file that isn't JSON
is protected only as a whole, so a token quoted from inside it is not recognized. A value the CLI makes from
its login later, such as a refreshed token, is not known to Cayu. A login is its
holder's: use one only as the provider's terms allow for that account.

```python
from pathlib import Path

from cayu.vaults import SecretRef

async with runner_agent_launch(
    runner=runner,
    cli="/usr/local/bin/claude",
    environment={},
    guest_secret_env={"CLAUDE_CODE_OAUTH_TOKEN": SecretRef(name="claude-login")},
    secret_resolver=vault,
    timeout_s=timeout_s,
) as prepared:
    ...

# Codex keeps its ChatGPT sign-in in a file.
runner_agent_launch(
    runner=runner,
    cli="/usr/local/bin/codex",
    environment={},
    guest_secret_files={".codex/auth.json": Path("/run/secrets/codex-auth.json")},
)
```

The CLI then reaches its provider over the runner's own egress, which must allow
the provider's hosts.

### Keep what the CLI built

The workspace comes back through the runner's workspace, not raw archives.
`BrokeredSandboxWorkspace` moves a tree as staged copies, both ways, so you don't chunk
it yourself. Its listing and per-file limits are yours to set
for the project, and one file must fit in one of the sandbox's staged copies.

Before you store the tree or hand it on, pass it through `redact_tar_stream` from
`cayu.vaults`. Each secret in a text file becomes `[REDACTED_SECRET]`. The archive is
refused when a binary file, name or link target holds one, when a member is not a file,
directory or link, and when it is damaged or cut short: cutting bytes out of a binary
would break it without saying so. Extended attributes are left out. A secret is known
with other line endings or accents composed another way, escaped as JSON or Python text
does it, and in common encodings. With `.with_base64_forms()`, it is also known in
standard and URL-safe base64 (up to one character at each edge may stay inside a longer
encoded value). Base64 broken across lines, hex, compressed or encrypted content, a
secret encoded twice, or one otherwise rewritten can't be recognized, so leave out what
you don't need, such as archives and caches the CLI made.

```python
import asyncio
import hashlib
import tempfile

from cayu.artifacts import ArtifactScope
from cayu.sandbox_broker import BrokeredSandboxWorkspace
from cayu.vaults import SecretRedactor, redact_tar_stream

workspace = BrokeredSandboxWorkspace(runner)
listing = await workspace.list(limit=max_files)
if listing.truncated:
    raise RuntimeError("The workspace has more files than max_files.")
with tempfile.TemporaryFile() as tree, tempfile.TemporaryFile() as clean:
    await workspace.read_tar_stream(listing.paths, tree, max_file_bytes=max_file_bytes)
    tree.seek(0)
    redactor = SecretRedactor([*prepared.secret_values, *other_secrets]).with_base64_forms()
    # It reads the whole tree, so keep it off the event loop.
    result = await asyncio.to_thread(redact_tar_stream, tree, clean, redactor)
    clean.seek(0)
    # `put_bytes` takes the archive as bytes in memory.
    archive_bytes = await asyncio.to_thread(clean.read)
    archive_id = "art_" + hashlib.sha256(f"{session_id}:archive".encode()).hexdigest()[:32]
    archive = await artifact_store.put_bytes(
        archive_bytes,
        artifact_id=archive_id,
        filename="workspace.tar",
        content_type="application/x-tar",
        scope=ArtifactScope.SESSION,
        session_id=session_id,
    )
```

`result.redacted_paths` lists the files that changed. `prepared.secret_values` holds what
the launch knows. It doesn't include credentials you gave a brokered runner in its
`env_overlay`, so name those in `other_secrets`.

`artifact_store` is a `LocalArtifactStore` or `S3ArtifactStore` from `cayu.artifacts`;
`put_bytes` takes the whole archive in memory as `bytes`. To hand `clean` straight to
another sandbox without reading it into memory, record `size = clean.tell()` before
`clean.seek(0)` and stream it with
`BrokeredSandboxWorkspace(next_runner).write_tar_stream(clean, archive_bytes=size)`
instead. See [Run many of them](#run-many-of-them) for storing both the archive and the
transcript with deterministic session-based IDs.

### Model access from a runner

A CLI in a MicroVM has no route to your service, and you don't need to give it
one. `runner_port_forward(runner, host=..., port=..., timeout_s=None)` opens a
listening address inside the guest and relays each connection to `host`:`port` on
your host, over the same owner-fenced channel the CLI's stdio uses. Serve
`gateway.router` on this host's loopback only, open a forward to it, and grant
with `public_base_url=forward.guest_url` so the capability's URLs name the guest
address. The real model key stays in the gateway; the guest gets only the run's
token. No public gateway URL, no inbound route to the guest and no extra Lambda
egress connector are needed.

The forward is a provider-neutral runner capability:
`Runner.port_forward_capability()` returns a `RunnerPortForwardCapability` whose
`open_port_forward(host=..., port=..., timeout_s=None)` returns a
`RunnerPortForward` with `guest_host`, `guest_port`, `guest_url` and `close()`.
`LambdaMicroVMRunner` provides it through sidecar protocol 7: the guest listens on
its agent network's gateway address, `192.0.2.1`, at a port from 18500 to 18563,
reachable only from processes in the MicroVM. Another sandbox plugs in by
implementing the capability on its runner. `BrokeredSandboxRunner` doesn't:
Cayu Cloud's broker relays no connections into its sandboxes, so
`runner_port_forward` refuses a brokered sandbox, and a CLI there needs a
gateway URL it can reach through the sandbox's `public_web` egress.

Put the per-run URL in the CLI's configuration. Claude Code takes it from the
environment. Codex takes it from `codex_config_overrides`, which replaces the
adapter's `base_url`, and native tools over MCP take `capability.mcp_url` through
`mcp_servers`:

```python
import math
from contextlib import asynccontextmanager

from cayu.external_agents import (
    ClaudeAgentAdapter,
    CodexAgentAdapter,
    codex_proxy_overrides,
    runner_agent_launch,
    runner_port_forward,
)

GATEWAY_PORT = 8766  # uvicorn serves gateway.router on 127.0.0.1:8766 only.


def guest_timeout(context):
    remaining = context.execution_deadline.remaining_seconds()
    return None if remaining is None else math.ceil(remaining) + 60


@asynccontextmanager
async def claude_launch(context):
    async with (
        runner_port_forward(
            runner, host="127.0.0.1", port=GATEWAY_PORT, timeout_s=guest_timeout(context)
        ) as forward,
        gateway.grant(
            context,
            route="anthropic",
            models=frozenset({MODEL}),
            public_base_url=forward.guest_url,
        ) as capability,
        runner_agent_launch(
            runner=runner,
            cli="/usr/local/bin/claude",
            environment={
                "ANTHROPIC_BASE_URL": capability.model_base_url,
                "ANTHROPIC_AUTH_TOKEN": capability.token,
            },
            timeout_s=guest_timeout(context),
        ) as prepared,
    ):
        yield prepared


@asynccontextmanager
async def codex_launch(context):
    async with (
        runner_port_forward(
            runner, host="127.0.0.1", port=GATEWAY_PORT, timeout_s=guest_timeout(context)
        ) as forward,
        gateway.grant(
            context,
            route="openai",
            models=frozenset({CODEX_MODEL}),
            public_base_url=forward.guest_url,
        ) as capability,
        runner_agent_launch(
            runner=runner,
            cli="/usr/local/bin/codex",
            environment={"CAYU_MODEL_PROXY_TOKEN": capability.token},
            codex_config_overrides=codex_proxy_overrides(capability.model_base_url),
            timeout_s=guest_timeout(context),
        ) as prepared,
    ):
        yield prepared


claude = ClaudeAgentAdapter(model=MODEL, launch=claude_launch)
# The launch's overrides replace this placeholder base URL for each run.
codex = CodexAgentAdapter(
    model=CODEX_MODEL,
    base_url="http://127.0.0.1/models/openai",
    launch=codex_launch,
    sandbox="external",
)
```

Leaving the block closes the CLI, revokes the token and closes the guest listener,
in that order. `timeout_s` bounds the listener if the service disappears first.

What to know about this route:

- **No TLS inside the guest.** The CLI talks plain HTTP to the guest address, the
  bytes cross to your host inside the runner's authenticated HTTPS channel, and the
  host connects to the gateway on loopback. The image needs no Cayu CA. The relay
  passes bytes unchanged, so an HTTPS target would stay end to end.
- **A leaked token is limited to the run.** Anything in the guest can read the
  token, because the CLI must. It works only for the granted route and models, only
  on the Messages or Responses path, only within the run's budget checks, and only
  until the run's deadline or the end of the grant, whichever comes first. It never
  reveals the provider key, which the gateway adds upstream. It is also scrubbed
  from what Cayu stores.
- **Budgets hold.** The gateway checks the run's budget before every model call, so
  a call that would go over a reached cap is refused before it is sent.
- **Streaming.** The relay forwards each chunk as soon as the gateway writes it.
  Measured with a fake streaming upstream and a simulated 50 ms round trip to the
  MicroVM endpoint, events reached the guest a median of about 50 ms after the
  upstream sent them, 80 ms at worst; with no added round trip the median was about
  1 ms. Expect roughly one endpoint round trip per chunk. The gateway itself buffers each model
  response until it ends, so it can commit usage before the CLI sees a finished
  response; the CLI receives the whole stream then.
- **Claude Code** (observed with 2.1.306, the CLI bundled with `claude-agent-sdk` 0.2.170)
  uses `ANTHROPIC_BASE_URL` with `ANTHROPIC_AUTH_TOKEN` and sends the token as
  `Authorization: Bearer`, which the gateway accepts. It may substitute a newer
  model for a retired name (for example it sent `claude-opus-5-5` when asked for
  `claude-opus-4-1`), so grant the model name the CLI actually sends.
- **Codex** (observed with 0.163.0, the version `openai-codex` was then pinned to) reads the token
  from `CAYU_MODEL_PROXY_TOKEN`, as `codex_proxy_overrides` configures, and sends it
  as `Authorization: Bearer` to the overridden `base_url`. Leave `CODEX_HOME` unset
  or point it at an existing directory; Codex exits if it is missing.
- **Proxies.** If the runner's environment sets `HTTP_PROXY`, add the forward's
  `guest_host` to `NO_PROXY` in `environment` so the CLI connects to it directly.

To check this on real AWS, build a MicroVM image from this release's sidecar with
the CLIs at the versions this release's extras pin, for example by adding
`RUN python3.11 -m pip install claude-agent-sdk==0.2.199 openai-codex-cli-bin==0.179.0`
to the exported Dockerfile and linking the bundled `claude` and `codex` binaries
into `/usr/local/bin`. Then run the quick start with the launches above, a small
prompt and `BudgetLimit.usd(0.05)`, and confirm that:

- the run completes and `app.get_session_usage` shows the call's tokens;
- with a cap already reached, the next model call returns HTTP 403 from the
  gateway and the run fails with `ExternalAgentBudgetExceeded`;
- the session's events and the guest's environment contain no provider key;
- after the run, a request with the old token to the gateway returns 401, and
  `runner.exec(ExecCommand.shell("curl -sS http://192.0.2.1:18500/"))` fails to
  connect.

### Write your own launcher

Yield `ExternalAgentLaunch(executable, cwd, close, environment, secret_values)`:

- `executable` is a local command that runs the whole CLI inside your sandbox and
  relays its stdin and stdout. The SDK starts it with `environment` (inherited host
  variables are blanked) and the CLI's arguments.
- `cwd` must exist on the host, where the SDK starts `executable`, and name the
  checkout in the sandbox, because Codex also uses it as its working directory.
- `close` stops every process the CLI started and returns only once they have all
  exited. Removing a container or ending a PID namespace gives that guarantee;
  killing one process does not. It may be called more than once. If it raises,
  Cayu keeps the run's task live and retries it.
- `secret_values` lists every token you hand to the CLI, so Cayu redacts them.
- `mcp_servers` (Claude) and `codex_config_overrides` (Codex) are optional
  per-run settings.

This launcher uses Podman, which needs no daemon. It runs one container per run on
an existing internal network whose only reachable service is the gateway, mounts
only the checkout at the same path, and removes the container on close:

```python
import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from cayu.external_agents import ExternalAgentLaunch

async def podman(*args: str) -> str:
    process = await asyncio.create_subprocess_exec(
        "podman", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
    )
    stdout, _ = await process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"podman {args[0]} failed")
    return stdout.decode().strip()

@asynccontextmanager
async def podman_launch(checkout: Path, environment: dict[str, str]):
    container = await podman(
        "run", "--detach", "--network", "agent-internal", "--userns", "keep-id",
        "--volume", f"{checkout}:{checkout}", "--workdir", str(checkout),
        "my-agent-image:version", "sleep", "infinity",
    )

    async def close() -> None:
        # Removal kills and waits for every process in the container, and
        # --force tolerates a container that is already gone.
        await podman("rm", "--force", "--time", "0", container)

    try:
        with TemporaryDirectory() as state:
            cli = Path(state) / "cli"
            flags = " ".join(f"--env {key}" for key in environment)
            cli.write_text(
                "#!/bin/sh\n"
                f'exec podman exec --interactive {flags} {container} '
                '/usr/local/bin/claude "$@"\n'
            )
            cli.chmod(0o700)
            yield ExternalAgentLaunch(
                executable=str(cli),
                cwd=str(checkout),
                close=close,
                # Rootless Podman needs its own home and runtime directory.
                environment={
                    "PATH": "/usr/bin:/bin",
                    "HOME": os.environ["HOME"],
                    "XDG_RUNTIME_DIR": os.environ.get("XDG_RUNTIME_DIR", ""),
                    **environment,
                },
                secret_values=(environment["ANTHROPIC_AUTH_TOKEN"],),
            )
    finally:
        await close()
```

Use it inside a per-run `launch(context)` like the Docker example above, passing
the gateway capability's `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN`.

## Native tools and permission decisions

`CayuToolBridge(app, name=..., tools=..., policy=..., environment_name=...)` must be
registered before app startup. Each call enters a native child session using a
deterministic tool dispatcher: there is no model request. Native tool policy,
argument validation, approvals, effects, environments and deadlines still apply.
Child calls inherit the parent's request budget limits. Process-isolated tools
retain the native process supervisor, and MCP discovery validates the registered
manifest policy before exposing descriptions or schemas to the vendor harness.
These control steps have a runtime-owned zero price under every budget book, and
the dispatcher records authoritative zero-token usage with its canonical billing
identity. `external_tool_price_book(book)` can also include that explicit price
in an application-owned book for inspection.

For built-in permissions, register `ExternalPermissionTool("Read",
requested_effect=...)` or the vendor-specific names you offer. Pass an `authorize`
callback to `run_external_agent` that calls `bridge.authorize` with the active
external session and deadline. Policy sees the declared external effect and exact
arguments. The permission tool itself records only an authorization receipt:
Cayu does not execute, roll back or attest completion of a vendor built-in tool.
The Claude adapter gates both `PreToolUse` and `can_use_tool`; Codex gates command
and file approvals and denies unknown requests. Requests containing known secrets,
including the run's gateway capabilities, are refused before native tool records
are created. Without an authorization callback, permission requests are denied.
Vendor-internal tools that never request approval
remain subject to the guest sandbox, not native tool execution guarantees.

For native tools over MCP, bind `external_tool_scope(bridge, session_id=...,
execution_deadline=...)` and pass its endpoint to `gateway.grant(..., tools=...)`.
Configure the vendor MCP client with `capability.mcp_url` and the bearer token.
The endpoint supports initialize, ping, tools/list and tools/call over HTTP JSON-RPC.
An approval can be resolved through Cayu's normal dashboard/API while the live
SDK waits. Revocation joins in-flight calls; later approvals cannot execute a
native tool once the run has ended, its access was revoked or the service has
restarted.

**How long a decision may take.** `authorize` may wait as long as the run's deadline allows,
with both CLIs. Cayu tells Claude Code so, which would otherwise refuse a call after ten
minutes. If a CLI gives up on a request by itself, `authorize` is cancelled, and a decision
that comes later runs nothing.

A tool that the CLI calls over MCP is different: the CLI has a time limit for the whole call,
and the wait for an approval counts. By default Claude Code gives up after 60 seconds without a
response from an HTTP server. Codex documents 60 seconds too; the version we tried waited five
minutes. If a person approves your native tools, raise the limit in the CLI's MCP
configuration, for example to the run's deadline:

```python
seconds = math.ceil(context.execution_deadline.remaining_seconds())

# Claude Code: milliseconds, in the server's entry in mcp_servers.
mcp_servers = {
    "native": {
        "type": "http",
        "url": capability.mcp_url,
        "headers": {"Authorization": f"Bearer {capability.token}"},
        "timeout": seconds * 1000,
    }
}

# Codex: seconds, beside the server's other codex_config_overrides.
timeout_override = f"mcp_servers.native.tool_timeout_sec={seconds}"
```

What becomes of a call to a native tool that the CLI stops waiting for:

| The CLI | The approval is still open | The tool runs already |
| --- | --- | --- |
| cancels the call (`notifications/cancelled`), as both CLIs do when their limit passes | it is closed, and a late decision is refused | a tool with `effect=NONE` or `IDEMPOTENT` is stopped and its call recorded as failed; an `EXTERNAL` one, or one that a person approved, runs to its end |
| only closes the connection | it is closed, and a late decision is refused | it runs to its end |

A tool that has started is broken off only if that leaves nothing to settle. An `EXTERNAL` tool
that is stopped halfway leaves a call whose outcome a person has to find out, so it goes on and
its result is recorded in the call's session. So does any tool that a person approved, since it
runs in that person's decision, which would be cut off with it. The model was told that the call timed out: it
gets no result, and it may call the tool again. If a person approves that second call, its reason
says that the first one was still running and names its session, so the person can wait for it or
deny the second. As with any policy's reason, the inbox leaves it out for a tool whose arguments
aren't published or whose secrets aren't known beforehand. The reason a call was closed for is in its
session's `session.failed` event. The run doesn't stand still meanwhile, its next model or tool
call goes through at once. When the run itself ends, a tool that still runs is stopped, whatever
its effect; an `EXTERNAL` one, or one that was approved, then waits for a person to say what
came of it.

## CLI exit after the answer

Both adapters give the CLI transport 0.25 seconds to exit naturally after its
result, then perform their normal owned cleanup. The session records
`custom.external_agent.process_exit` with `exit_code` (an integer, or `None` when
unavailable) and `disposition`: `exited` for a natural exit, or `closed_by_cayu`
when Cayu initiated shutdown. A long-lived Codex app server normally needs the
latter. With a remote launcher, this is the local launcher transport's exit;
its exit code represents the guest only if the launcher propagates it.

A nonzero exit after the answer preserves the result by default. Set
`fail_on_nonzero_exit=True` on `ClaudeAgentAdapter` or `CodexAgentAdapter` to raise
`ExternalAgentError` and fail the session for a natural nonzero exit. The result
and exit observation remain recorded. Cayu-initiated shutdown is not a natural
nonzero exit and does not trigger that option. Cleanup failures and execution
deadlines continue to fail the run independently.
