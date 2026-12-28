"""An in-memory Cayu Cloud sandbox broker (contract ``cayu.cloud.sandbox`` v1) for tests.

It isolates nothing: commands run on this machine as the current user, so give it only
code you trust. ``FakeSandboxBroker(tmp_path)`` keeps its sandboxes under that directory,
``client()`` is a ``SandboxBrokerClient`` of it and ``runner()`` a ``BrokeredSandboxRunner``
over a new sandbox. See "Test code that uses a sandbox" in ``cayu guide untrusted-code``.

Each sandbox's ``/workspace`` is a host directory. Commands run there as real
processes with a scrubbed environment, so Runtime code runs unchanged against
the fake. Arguments naming ``/workspace`` are mapped to that directory, and the
directory in a command's output back to ``/workspace``, as the guest's mount would.
``guarantees_version = 2`` reports guarantees as Cloud does since ``allowlist`` egress:
``egress_deny_by_default`` on ``none`` and ``allowlist`` sandboxes, never on ``public_web``.
``egress_modes`` is what the install offers; ``allowlist`` hosts are validated and returned
in canonical form as Cloud does.
A create may name ``git`` repositories that ``git_bindings`` holds and ``npm`` packages that
``npm_bindings`` holds; nothing authenticates them. ``git_credentials = False`` and
``npm_credentials = False`` are an install that brokers none.
``guest_paths`` maps further guest path prefixes (an image's ``/opt/...`` toolchain)
to host directories the same way, and ``image_identities`` gives a catalog image
the identity a broker reports for an image it built.
``GET /sandboxes/capacity`` answers in Cloud's shape from ``agent_limit``,
``organization_limit``, ``install_limit`` and the sandboxes not yet destroyed.
A create while one of them is full answers 429 ``sandbox_quota_exceeded``; one with
``queue_seconds`` waits in the queue until a place is free, oldest first, and
``/capacity`` lists the queued ones in order.
A create may ask for ``memory_mib`` from ``DEFAULT_MEMORY_MIB`` to ``max_memory_mib``, which
``/capacity`` reports; more answers 422 ``sandbox_memory_unsupported``. Nothing holds a
command to it. ``sizes_memory = False`` is a Cloud that predates the field.
``hand_over`` moves a sandbox to another broker owner as Cloud does when its broker goes
away: running commands end ``failed`` with ``interrupted: "broker_handover"``, operations
answer 503 ``sandbox_handover`` a given number of times, then the new owner serves it with
the next ``owner_epoch``. ``lose_worker`` destroys a sandbox with ``worker_lost`` instead.
A sandbox runs ``MAX_RUNNING_COMMANDS`` commands at once, as its record says, and answers
409 ``sandbox_busy`` to one more.
Files move only as staged copies: ``staged_copies`` is what new sandboxes offer, at most
``MAX_OPEN_COPIES`` are unfinished at once in a sandbox, and any other file route is a 404.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import os
import signal
import tarfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from cayu._task_wait import await_process_launch
from cayu.sandbox_broker import (
    BrokeredSandboxRunner,
    SandboxBrokerClient,
    SandboxBrokerSettings,
    SandboxEgressMode,
    validate_egress_hosts,
    validate_git_repositories,
    validate_npm_packages,
)

TOKEN = "cayu_sbx_test_token"
APPLICATION = "compound"
API_URL = "https://cloud.example.test"
GUARANTEES_V1 = (
    "untrusted_code_isolation",
    "no_provider_credentials",
    "unprivileged_commands",
    "egress_only_via_broker",
)
EGRESS_DENY_BY_DEFAULT = "egress_deny_by_default"
MAX_OPEN_COPIES = 4
MAX_RUNNING_COMMANDS = 4
#: The memory of a sandbox whose create asked for none, and the least one may ask for.
DEFAULT_MEMORY_MIB = 4096
STAGED_COPIES = {"max_bytes": 5 * 1024 * 1024 * 1024, "sandbox_max_bytes": 20 * 1024 * 1024 * 1024}
STORAGE_URL = "https://storage.example.test"


# Names the broker owns in a command's environment; it refuses them.
CLOUD_ENVIRONMENT_NAMES = frozenset({"PATH", "HOME", "HTTPS_PROXY", "https_proxy"})


@dataclass
class FakeCommand:
    body: dict[str, Any]
    root: Path
    status: str = "running"
    exit_code: int | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    process: asyncio.subprocess.Process | None = None
    task: asyncio.Task | None = None
    # An interactive command's streams: stdin written so far, and stdout from stdout_start.
    stdin_offset: int = 0
    stdin_closed: bool = False
    stdout_start: int = 0
    stdout_eof: bool = False
    stdout_changed: asyncio.Event = field(default_factory=asyncio.Event)
    interrupted: str | None = None
    # Fields a newer broker adds to the command once it has finished, such as ``ended_by``.
    finished_fields: dict[str, Any] = field(default_factory=dict)

    @property
    def interactive(self) -> bool:
        return self.body.get("interactive") is True

    def view(self) -> dict[str, Any]:
        limit = self.body.get("output_limit_bytes", 1024 * 1024)
        stdout, stdout_truncated = _json_capped(b"" if self.interactive else self.stdout, limit)
        stderr, stderr_truncated = _json_capped(self.stderr, limit)
        return {
            "command_id": self.body["command_id"],
            "status": self.status,
            "exit_code": self.exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
            "started_at": "2026-10-18T12:00:00Z",
            "dispatched_at": "2026-10-18T12:00:00.250000Z",
            "finished_at": None if self.status == "running" else "2026-10-18T12:00:01Z",
            "duration_ms": 1,
            "interactive": self.interactive,
            "interrupted": self.interrupted,
            **({} if self.status == "running" else self.finished_fields),
        }


@dataclass
class FakeSandbox:
    id: str
    body: dict[str, Any]
    root: Path
    guarantees: tuple[str, ...]
    guarantees_version: int = 1
    status: str = "provisioning"
    polls_until_ready: int = 1
    lease_expires_at: datetime | None = None
    max_expires_at: datetime | None = None
    destroy_reason: str | None = None
    failure: dict[str, str] | None = None
    commands: dict[str, FakeCommand] = field(default_factory=dict)
    starting: asyncio.Lock = field(default_factory=asyncio.Lock)
    copies: dict[str, dict[str, Any]] = field(default_factory=dict)
    staged_copies: dict[str, int] | None = None
    interactive_commands: bool = True
    max_running_commands: int = MAX_RUNNING_COMMANDS
    # Whether its record says how much memory it has.
    reports_memory: bool = True
    image_identity: dict[str, Any] | None = None
    # Set while the sandbox waits in the queue for a place under the Agent's limit.
    queued_until: datetime | None = None
    owner_epoch: int = 1
    # Operations still to answer 503 sandbox_handover before the new owner serves them.
    handover_answers: int = 0
    created_at: str = "2026-10-18T12:00:00Z"
    # The application whose routes serve it.
    application: str = APPLICATION

    def record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "application_id": self.application,
            "image": self.body["image"],
            "egress": self.body["egress"],
            "status": self.status,
            "failure": self.failure,
            "labels": self.body.get("labels", {}),
            "provider": "aws-lambda-microvm",
            "created_at": self.created_at,
            "ready_at": None,
            "lease_expires_at": None
            if self.lease_expires_at is None
            else self.lease_expires_at.isoformat(),
            "max_expires_at": None
            if self.max_expires_at is None
            else self.max_expires_at.isoformat(),
            "destroyed_at": None,
            "destroy_reason": self.destroy_reason,
            "owner_epoch": self.owner_epoch,
            "queued_until": None if self.queued_until is None else self.queued_until.isoformat(),
            "staged_copies": self.staged_copies,
            "interactive_commands": self.interactive_commands,
            "max_running_commands": self.max_running_commands,
            **(
                {"memory_mib": self.body.get("memory_mib", DEFAULT_MEMORY_MIB)}
                if self.reports_memory
                else {}
            ),
            "guarantees": {"version": self.guarantees_version, "items": list(self.guarantees)},
            "git": self.body.get("git"),
            "npm": self.body.get("npm"),
            "provenance": None
            if self.body.get("provenance") is None
            else {
                name: self.body["provenance"].get(name)
                for name in ("release_id", "session_id", "task_id")
            },
            **({} if self.image_identity is None else {"image_identity": self.image_identity}),
        }


class FakeSandboxBroker:
    """The broker and its sandboxes, kept under ``base``. Its attributes set what it offers
    and how it fails, and hold what it was asked; the module's docstring names them."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.by_key: dict[str, str] = {}
        self.requests: list[httpx.Request] = []
        self.calls: list[tuple[str, str]] = []
        self.started: list[list[str]] = []
        self.renewals = 0
        self.refuse_create: tuple[int, str] | None = None
        self.fail_allocation = False
        self.fail_destroy = False
        self.busy_responses = 0
        self.drop_start_responses = 0
        self.unknown_errors = 0
        # Responses without a contract code, as authentication, a proxy or the ingress send.
        self.bare_statuses: list[int] = []
        self.cancel_confirms = True
        # How far the broker's clock runs ahead of the Agent's, and how many
        # command timeouts it refused for passing the remaining lifetime.
        self.clock_ahead_seconds = 0.0
        self.lifetime_refusals = 0
        # Seconds a start takes to register, so a cancel can overtake it.
        self.start_delay = 0.0
        self.guarantees = GUARANTEES_V1
        # 2 reports Cloud's version 2 guarantees: the egress item on none and allowlist.
        self.guarantees_version = 1
        self.egress_modes = {"none", "public_web", "allowlist"}
        # Whether the install brokers git credentials, and the repositories the Agent's
        # bindings cover.
        self.git_credentials = True
        self.git_bindings: set[str] = set()
        # Likewise the npm packages (``host/@scope/name``).
        self.npm_credentials = True
        self.npm_bindings: set[str] = set()
        self.catalog = {"coding-python"}
        # What new sandboxes offer for staged copies; None offers none.
        self.staged_copies: dict[str, int] | None = dict(STAGED_COPIES)
        # Staged copy-ins that fail after extracting part of their archive.
        self.fail_copy_ins = 0
        # Copies, either way, that end ``copy_transient`` when they would run.
        self.transient_copies = 0
        # Downloads the storage refuses with 403, as it does a signed URL past its time.
        self.refuse_downloads = 0
        # Downloads whose connection breaks off part-way.
        self.break_downloads = 0
        # How many copies out were asked for.
        self.copy_outs = 0
        # Whether new sandboxes run interactive commands; Cloud before them refuses the field.
        self.interactive_commands = True
        # Whether creates may name their provenance; Cloud before it refuses the field.
        self.provenance = True
        # Whether creates may ask places to stay free; Cloud before it refuses the field.
        self.keeps_free = True
        # Whether creates may ask for memory; Cloud before it refuses the field and reports none.
        self.sizes_memory = True
        # The most memory a create may ask for. Like Cloud's default, no more than every
        # sandbox gets, until a test offers more.
        self.max_memory_mib = DEFAULT_MEMORY_MIB
        # Whether the list applies and echoes its filters; Cloud before them ignores them.
        self.list_filters = True
        # Staged objects by key, and every request the storage received.
        self.objects: dict[str, bytes] = {}
        self.storage_requests: list[httpx.Request] = []
        # Stdio requests whose answer is lost after the broker applied them.
        self.drop_stdio_responses = 0
        # Guest path prefixes mapped to host directories, beyond /workspace.
        self.guest_paths: dict[str, Path] = {}
        # The image identity reported for sandboxes of each image name.
        self.image_identities: dict[str, dict[str, Any]] = {}
        # Concurrency limits ``/capacity`` reports, as Cloud's defaults; no install
        # limit unless set. Only a create with ``queue_seconds`` over the Agent's
        # limit queues.
        self.agent_limit = 8
        self.organization_limit = 32
        self.install_limit: int | None = None
        self.organization_id = "org_test"
        # Organizations a hosting Agent may read capacity for with ``?organization=``.
        self.hosted_organizations: set[str] = set()
        # Sandboxes of other Agents holding places under the install limit.
        self.install_in_use_elsewhere = 0
        # A body ``/capacity`` returns as is, in place of the computed one.
        self.capacity_body: Any = None
        # Applications whose routes the broker serves; each sees only its own sandboxes.
        self.applications = {APPLICATION}
        # Fields each new command reports once finished; brokers before ``ended_by`` add none.
        self.command_finished_fields: dict[str, Any] = {}

    def client(self, **settings: Any) -> SandboxBrokerClient:
        """A client of this broker; ``settings`` are ``SandboxBrokerSettings`` fields."""

        fields: dict[str, Any] = {
            "api_url": API_URL,
            "application_id": APPLICATION,
            "token": TOKEN,
            **settings,
        }
        return SandboxBrokerClient(
            SandboxBrokerSettings(**fields), transport=httpx.MockTransport(self.transport)
        )

    async def runner(
        self,
        *,
        image: str = "coding-python",
        egress_mode: SandboxEgressMode = "none",
        lease_seconds: int = 900,
        **create: Any,
    ) -> BrokeredSandboxRunner:
        """A runner over a new sandbox that is ready; ``create`` goes to the client's create.

        Nothing renews its lease: give the runner a ``SandboxLeaseKeeper`` of your own to
        test that."""

        client = self.client()
        create.setdefault("idempotency_key", f"fake-{os.urandom(16).hex()}")
        created = await client.create(
            image=image, egress_mode=egress_mode, lease_seconds=lease_seconds, **create
        )
        queue_seconds = create.get("queue_seconds") or 0
        sandbox = await client.wait_until_ready(
            created.id,
            timeout_s=queue_seconds + 5,
            poll_interval_s=0.05 if queue_seconds else 0,
        )
        return BrokeredSandboxRunner(client, sandbox, poll_wait_seconds=1)

    def live(self) -> list[FakeSandbox]:
        return [sandbox for sandbox in self.sandboxes.values() if sandbox.status != "destroyed"]

    def running(self) -> list[FakeCommand]:
        return [
            command
            for sandbox in self.sandboxes.values()
            for command in sandbox.commands.values()
            if command.status == "running"
        ]

    def expire(self, sandbox_id: str) -> None:
        sandbox = self.sandboxes[sandbox_id]
        sandbox.status = "destroyed"
        sandbox.destroy_reason = "lease_expired"

    def expire_copy(self, sandbox_id: str, copy_id: str) -> None:
        """Remove a finished copy's staged object, as Cloud does when its time is up."""

        copy = self.sandboxes[sandbox_id].copies[copy_id]
        self.objects.pop(copy["key"], None)
        copy["status"] = "expired"

    async def hand_over(self, sandbox_id: str, *, answers: int = 1) -> None:
        """Move the sandbox to another broker owner, which stops every running command."""

        sandbox = self.sandboxes[sandbox_id]
        async with sandbox.starting:
            for command in sandbox.commands.values():
                if command.status == "running":
                    command.interrupted = "broker_handover"
                    await self._kill(command, "failed")
        sandbox.handover_answers = answers
        sandbox.owner_epoch += 1

    async def lose_worker(self, sandbox_id: str, *, never_started: tuple[str, ...] = ()) -> None:
        """Destroy the sandbox as Cloud does when no broker adopts it in time."""

        sandbox = self.sandboxes[sandbox_id]
        async with sandbox.starting:
            for command_id, command in sandbox.commands.items():
                if command.status == "running":
                    if command_id in never_started:
                        command.interrupted = "never_started"
                    await self._kill(command, "failed")
            sandbox.status = "destroyed"
            sandbox.destroy_reason = "worker_lost"

    async def transport(self, request: httpx.Request) -> httpx.Response:
        if self.unknown_errors:
            self.unknown_errors -= 1
            return httpx.Response(502, text="<html>bad gateway</html>")
        if self.bare_statuses:
            self.requests.append(request)
            return httpx.Response(self.bare_statuses.pop(0), text="")
        response = await self.handle(request)
        if (
            self.drop_start_responses
            and request.method == "POST"
            and request.url.path.endswith("/commands")
        ):
            # The broker applied the start, but the answer was lost.
            self.drop_start_responses -= 1
            raise httpx.ReadError("connection reset", request=request)
        if self.drop_stdio_responses and request.url.path.endswith(("/stdin", "/stdout")):
            self.drop_stdio_responses -= 1
            raise httpx.ReadError("connection reset", request=request)
        return response

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage.example.test":
            return self._storage(request)
        self.requests.append(request)
        if request.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": {"code": "x", "message": "", "detail": {}}})
        path = request.url.path
        application = next(
            (
                name
                for name in self.applications
                if path.startswith(f"/v1/applications/{name}/sandboxes")
            ),
            APPLICATION,
        )
        prefix = f"/v1/applications/{application}/sandboxes"
        self.calls.append((request.method, path.removeprefix(prefix) or "/"))
        if path == "/v1/sandbox-images":
            return httpx.Response(
                200,
                json={
                    "images": [
                        {
                            "name": "coding-python",
                            "guarantees": {"version": 1, "items": list(GUARANTEES_V1)},
                        }
                    ]
                },
            )
        if not path.startswith(prefix):
            return httpx.Response(404, json={"error": {"code": "x", "message": "", "detail": {}}})
        parts = path.removeprefix(prefix).strip("/").split("/") if path != prefix else []
        self._settle_queue()
        # Before the read by id, as Cloud routes it.
        if parts == ["capacity"] and request.method == "GET":
            return self._capacity(request, application)
        if not parts or parts == [""]:
            if request.method == "POST":
                return self._create(json.loads(request.content), application)
            return self._list(request, application)
        sandbox = self.sandboxes.get(parts[0])
        if sandbox is None or sandbox.application != application:
            return httpx.Response(404, json={"error": {"code": "x", "message": "", "detail": {}}})
        action = parts[1:]
        if request.method == "GET" and not action:
            if sandbox.status == "provisioning" and sandbox.queued_until is None:
                sandbox.polls_until_ready -= 1
                if sandbox.polls_until_ready <= 0:
                    if self.fail_allocation:
                        sandbox.status = "failed"
                        sandbox.failure = {"code": "allocation_failed", "message": "no capacity"}
                    else:
                        now = datetime.now(UTC)
                        sandbox.status = "ready"
                        sandbox.lease_expires_at = now + timedelta(
                            seconds=sandbox.body["lease_seconds"]
                        )
                        sandbox.max_expires_at = now + timedelta(hours=8)
            return httpx.Response(200, json=sandbox.record())
        if request.method == "DELETE" and not action:
            if self.fail_destroy:
                return _error(503, "internal")
            async with sandbox.starting:  # A command that starts right now is stopped too.
                if sandbox.status != "destroyed":
                    for command in sandbox.commands.values():
                        await self._kill(command, "failed")
                    sandbox.status = "destroyed"
                    sandbox.destroy_reason = "requested"
            return httpx.Response(202, json=sandbox.record())
        if action == ["events"]:
            return httpx.Response(200, json={"items": []})
        if sandbox.handover_answers and sandbox.status == "ready":
            # Between owners: nothing is done, and the caller is asked to come back.
            sandbox.handover_answers -= 1
            return _error(503, "sandbox_handover", headers={"Retry-After": "0"})
        if action[:1] == ["commands"] and len(action) >= 2 and request.method == "GET":
            command = sandbox.commands.get(action[1])
            if command is None:
                return httpx.Response(
                    404, json={"error": {"code": "x", "message": "", "detail": {}}}
                )
            if action[2:] == ["stdout"]:
                return await self._read_stdout(command, request)
            wait = int(request.url.params.get("wait_seconds", "0"))
            if command.task is not None and wait:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(command.task), wait)
            return httpx.Response(200, json=command.view())
        if sandbox.status != "ready":
            return self._not_ready(sandbox)
        if action == ["renew"]:
            seconds = json.loads(request.content)["lease_seconds"]
            sandbox.lease_expires_at = datetime.now(UTC) + timedelta(seconds=seconds)
            self.renewals += 1
            return httpx.Response(200, json=sandbox.record())
        if action == ["commands"] and request.method == "POST":
            if self.start_delay:
                await asyncio.sleep(self.start_delay)
            # One at a time, so two starts under one id can't both find it unused.
            async with sandbox.starting:
                if sandbox.status != "ready":
                    return self._not_ready(sandbox)
                return await self._start(sandbox, json.loads(request.content))
        if action[:1] == ["commands"] and action[2:] == ["cancel"]:
            command = sandbox.commands.get(action[1])
            if command is None:
                return httpx.Response(
                    404, json={"error": {"code": "x", "message": "", "detail": {}}}
                )
            if self.cancel_confirms:
                await self._kill(command, "cancelled")
            return httpx.Response(202, json=command.view())
        if action[:1] == ["commands"] and action[2:] == ["stdin"]:
            command = sandbox.commands.get(action[1])
            if command is None:
                return httpx.Response(
                    404, json={"error": {"code": "x", "message": "", "detail": {}}}
                )
            return await self._write_stdin(command, json.loads(request.content))
        if action[:1] == ["copies"]:
            return self._copy(sandbox, request, action[1:])
        return httpx.Response(404, json={"error": {"code": "x", "message": "", "detail": {}}})

    def _list(self, request: httpx.Request, application: str) -> httpx.Response:
        query = request.url.params
        labels = dict(item.split("=", 1) for item in query.get_list("label"))
        since = datetime.fromisoformat(query["since"]) if "since" in query else None
        asked = {name: query.get(name) for name in ("status", "session", "task")}

        def matches(record: dict[str, Any]) -> bool:
            provenance = record["provenance"] or {}
            return (
                asked["status"] in (None, record["status"])
                and asked["session"] in (None, provenance.get("session_id"))
                and asked["task"] in (None, provenance.get("task_id"))
                and labels.items() <= record["labels"].items()
                and (since is None or datetime.fromisoformat(record["created_at"]) >= since)
            )

        records = [
            sandbox.record()
            for sandbox in self.sandboxes.values()
            if sandbox.application == application
        ]
        if not self.list_filters:
            return httpx.Response(200, json={"items": records, "next_cursor": None})
        filters = {
            **asked,
            "labels": labels,
            "since": None if since is None else since.astimezone(UTC).isoformat(),
        }
        items = [record for record in records if matches(record)]
        return httpx.Response(200, json={"items": items, "next_cursor": None, "filters": filters})

    def _capacity(self, request: httpx.Request, application: str) -> httpx.Response:
        """``GET /sandboxes/capacity`` in Cloud's shape (``SandboxOccupancy.capacity``)."""

        if self.capacity_body is not None:
            return httpx.Response(200, json=self.capacity_body)
        organization = request.url.params.get("organization")
        if organization is not None and organization not in self.hosted_organizations:
            return _error(403, "on_behalf_of_not_allowed")
        queued = self._queued(application)
        scopes: dict[str, dict[str, Any]] = {
            name: {
                "limit": limit,
                "in_use": in_use,
                "queued": len(self._queued(application if name == "agent" else None)),
                "available": max(0, limit - in_use),
            }
            for name, (limit, in_use) in self._places(application).items()
        }
        scopes["organization"]["id"] = organization or self.organization_id

        def place(sandbox: FakeSandbox) -> dict[str, Any]:
            """The first limit that holds a queued create back, and how many places have to
            free up there, or no number when another limit holds it back too."""

            needed = {}
            for name, scope in scopes.items():
                line = queued if name == "agent" else self._queued()
                if (places := line.index(sandbox) + 1 - (scope["limit"] - scope["in_use"])) > 0:
                    needed[name] = places
            waiting_for = next(iter(needed), None)
            position = needed[waiting_for] if waiting_for and len(needed) == 1 else None
            return {"waiting_for": waiting_for, "position": position}

        # The first of the tightest, in the order a create checks them.
        limited_by = min(scopes, key=lambda name: scopes[name]["available"])
        return httpx.Response(
            200,
            json={
                "available": scopes[limited_by]["available"],
                "limited_by": limited_by,
                "agent": scopes["agent"],
                "organization": scopes["organization"],
                "install": scopes.get("install"),
                **({"max_memory_mib": self.max_memory_mib} if self.sizes_memory else {}),
                "queue": {
                    "available": max(0, self.agent_limit - len(queued)),
                    "max_seconds": 3600,
                    "requests": [
                        {
                            "id": sandbox.id,
                            "queued_until": sandbox.record()["queued_until"],
                            **place(sandbox),
                        }
                        for sandbox in queued
                    ],
                },
            },
        )

    def _places(self, application: str) -> dict[str, tuple[int, int]]:
        """Each limit and the sandboxes that count toward it, in the order a create checks."""

        everyone = self._in_use()
        places = {
            "agent": (self.agent_limit, self._in_use(application)),
            "organization": (self.organization_limit, everyone),
        }
        if self.install_limit is not None:
            places["install"] = (self.install_limit, everyone + self.install_in_use_elsewhere)
        return places

    def _full_limits(self, application: str) -> list[str]:
        return [name for name, (limit, used) in self._places(application).items() if used >= limit]

    def _in_use(self, application: str | None = None) -> int:
        """Every sandbox not yet destroyed or failed, and out of the queue, holds a place."""

        return sum(
            1
            for sandbox in self.sandboxes.values()
            if sandbox.status not in {"destroyed", "failed"}
            and sandbox.queued_until is None
            and application in (None, sandbox.application)
        )

    def _queued(self, application: str | None = None) -> list[FakeSandbox]:
        return [
            sandbox
            for sandbox in self.sandboxes.values()
            if sandbox.status == "provisioning"
            and sandbox.queued_until is not None
            and application in (None, sandbox.application)
        ]

    def _settle_queue(self) -> None:
        """Fail each queued create whose ``queue_seconds`` are over, whatever is free by then,
        and give the free places to the others, oldest first."""

        for sandbox in self._queued():
            if sandbox.queued_until is not None and sandbox.queued_until <= datetime.now(UTC):
                sandbox.queued_until = None
                sandbox.status = "failed"
                sandbox.failure = {
                    "code": "capacity_unavailable",
                    "message": "No capacity freed up while the sandbox waited in the queue.",
                }
            elif not self._full_limits(sandbox.application):
                sandbox.queued_until = None

    def _create(self, body: dict[str, Any], application: str) -> httpx.Response:
        if self.refuse_create is not None:
            status, code = self.refuse_create
            detail = {"scope": "agent", "limit": 8} if code == "sandbox_quota_exceeded" else {}
            return _error(status, code, detail)
        # Cloud names the first unknown field in sorted order, so keep_free before provenance.
        # memory_mib comes between them.
        if "keep_free" in body and not self.keeps_free:
            return _error(422, "sandbox_invalid", message="Unknown field: keep_free.")
        if "memory_mib" in body and not self.sizes_memory:
            return _error(422, "sandbox_invalid", message="Unknown field: memory_mib.")
        if "provenance" in body and not self.provenance:
            return _error(422, "sandbox_invalid", message="Unknown field: provenance.")
        memory_mib = body.get("memory_mib", DEFAULT_MEMORY_MIB)
        if type(memory_mib) is not int or memory_mib < DEFAULT_MEMORY_MIB:
            return _error(422, "sandbox_invalid")
        if memory_mib == DEFAULT_MEMORY_MIB:
            # Asking for the default is the same request as leaving it out.
            body = {name: value for name, value in body.items() if name != "memory_mib"}
        if body["image"] not in self.catalog:
            return _error(422, "image_unknown")
        egress = body.get("egress")
        if not isinstance(egress, dict) or egress.get("mode") not in {
            "none",
            "public_web",
            "allowlist",
        }:
            return _error(400, "sandbox_invalid")
        mode = egress["mode"]
        if mode == "allowlist":
            try:
                hosts = validate_egress_hosts(egress.get("hosts"))
            except (TypeError, ValueError):
                return _error(400, "sandbox_invalid")
            # The same hosts in another order are the same request.
            body = {**body, "egress": {"mode": mode, "hosts": list(hosts)}}
        elif set(egress) != {"mode"}:
            return _error(400, "sandbox_invalid")
        if mode not in self.egress_modes:
            return _error(422, "egress_mode_unsupported")
        if body.get("git") is not None:
            if not self.git_credentials:
                return _error(422, "git_credentials_unsupported")
            try:
                repositories = validate_git_repositories(body["git"]["repositories"])
            except (KeyError, TypeError, ValueError):
                return _error(400, "sandbox_invalid")
            unbound = [item for item in repositories if item not in self.git_bindings]
            if unbound:
                return _error(422, "git_repositories_unbound", {"repositories": unbound})
            body = {**body, "git": {"repositories": list(repositories)}}
        if body.get("npm") is not None:
            if not self.npm_credentials:
                return _error(422, "npm_packages_unsupported")
            try:
                packages = validate_npm_packages(body["npm"]["packages"])
            except (KeyError, TypeError, ValueError):
                return _error(400, "sandbox_invalid")
            unbound = [item for item in packages if item not in self.npm_bindings]
            if unbound:
                return _error(
                    422,
                    "npm_packages_unbound",
                    {"packages": unbound},
                    message=f"No credential of this Agent covers {unbound[0]}.",
                )
            body = {**body, "npm": {"packages": list(packages)}}
        key = body["idempotency_key"]
        if key in self.by_key:
            existing = self.sandboxes[self.by_key[key]]
            if existing.body != body:
                return _error(409, "sandbox_idempotency_conflict")
            return httpx.Response(200, json=existing.record())
        # A replay above returns its sandbox even once the maximum went down.
        if memory_mib > self.max_memory_mib:
            return _error(
                422,
                "sandbox_memory_unsupported",
                {"memory_mib": memory_mib, "max_memory_mib": self.max_memory_mib},
            )
        # A replay above returns its sandbox whatever is free now; a new create keeps its places.
        keep_free = body.get("keep_free", 0)
        places = self._places(application)
        available, limited_by = min(
            ((limit - used, name) for name, (limit, used) in places.items()),
            key=lambda item: item[0],
        )
        if keep_free and available - 1 < keep_free:
            return _error(
                409,
                "sandbox_places_kept_free",
                {
                    "keep_free": keep_free,
                    "available": max(0, available),
                    "limited_by": limited_by,
                },
            )
        queue_seconds = body.get("queue_seconds", 0)
        full = self._full_limits(application)
        if full and not queue_seconds:
            detail = {"scope": full[0], "limit": places[full[0]][0]}
            return _error(429, "sandbox_quota_exceeded", detail)
        queued_until = datetime.now(UTC) + timedelta(seconds=queue_seconds) if full else None
        sandbox_id = f"sbx_{len(self.sandboxes) + 1:04d}"
        root = self.base / sandbox_id
        root.mkdir(parents=True)
        sandbox = FakeSandbox(
            id=sandbox_id,
            body=body,
            root=root,
            guarantees=(
                (*self.guarantees, EGRESS_DENY_BY_DEFAULT)
                if self.guarantees_version >= 2 and mode != "public_web"
                else self.guarantees
            ),
            guarantees_version=self.guarantees_version,
            staged_copies=self.staged_copies,
            interactive_commands=self.interactive_commands,
            reports_memory=self.sizes_memory,
            image_identity=self.image_identities.get(body["image"]),
            queued_until=queued_until,
            application=application,
        )
        self.sandboxes[sandbox_id] = sandbox
        self.by_key[key] = sandbox_id
        return httpx.Response(202, json=sandbox.record())

    @staticmethod
    def _not_ready(sandbox: FakeSandbox) -> httpx.Response:
        """As Cloud answers: the status, and why it ended when it has."""

        detail: dict[str, Any] = {"status": sandbox.status}
        if sandbox.destroy_reason is not None:
            detail["destroy_reason"] = sandbox.destroy_reason
        return _error(409, "sandbox_not_ready", detail)

    async def _start(self, sandbox: FakeSandbox, body: dict[str, Any]) -> httpx.Response:
        existing = sandbox.commands.get(body["command_id"])
        if existing is not None:
            if existing.body != body:
                return _error(409, "command_id_conflict")
            return httpx.Response(200, json=existing.view())
        if sandbox.max_expires_at is not None:
            # Cloud checks a new command's timeout against its own clock.
            now = datetime.now(UTC) + timedelta(seconds=self.clock_ahead_seconds)
            remaining = max(1, int((sandbox.max_expires_at - now).total_seconds()))
            if body["timeout_seconds"] > remaining:
                self.lifetime_refusals += 1
                return _error(
                    422,
                    "sandbox_invalid",
                    message=(
                        "timeout_seconds must be at most the sandbox's remaining lifetime "
                        f"({remaining} seconds)."
                    ),
                )
        if "interactive" in body and not sandbox.interactive_commands:
            # A broker without interactive commands rejects the unknown field.
            return _error(422, "sandbox_invalid")
        sizes = [len(item.encode()) for item in body["argv"]]
        if max(sizes) > 131_071 or sum(sizes) > 256 * 1024:
            return _error(422, "sandbox_invalid")
        added_env = body.get("env") or {}
        env_sizes = [len(f"{name}={value}".encode()) for name, value in added_env.items()]
        if (
            len(env_sizes) > 1_000
            or sum(env_sizes) > 256 * 1024
            or max(env_sizes, default=0) > 131_071
            or CLOUD_ENVIRONMENT_NAMES & set(added_env)
        ):
            return _error(422, "sandbox_invalid")
        if body.get("interactive") and ("stdin" in body or "output_limit_bytes" in body):
            return _error(422, "sandbox_invalid")
        if self.busy_responses:
            self.busy_responses -= 1
            return _error(409, "sandbox_busy")
        running = sum(item.status == "running" for item in sandbox.commands.values())
        if running >= sandbox.max_running_commands:
            return _error(409, "sandbox_busy")
        self.started.append(body["argv"])
        argv = [self._host_path(sandbox, item) for item in body["argv"]]
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(sandbox.root)}
        env.update(body.get("env") or {})
        command = FakeCommand(
            body=body, root=sandbox.root, finished_fields=dict(self.command_finished_fields)
        )
        launch = asyncio.ensure_future(
            asyncio.create_subprocess_exec(
                *argv,
                cwd=sandbox.root / body.get("cwd", "."),
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        )
        # A caller that stops waiting doesn't stop the command. It is listed, so it can be.
        cancellation = await await_process_launch(
            launch, cancelled_timeout_s=body["timeout_seconds"]
        )
        if cancellation is not None and (not launch.done() or launch.exception() is not None):
            raise cancellation
        command.process = launch.result()
        command.task = asyncio.create_task(
            self._relay(command) if command.interactive else self._wait(command)
        )
        sandbox.commands[body["command_id"]] = command
        if cancellation is not None:
            raise cancellation
        return httpx.Response(202, json=command.view())

    def _host_path(self, sandbox: FakeSandbox, value: str) -> str:
        prefixes = {"/workspace": sandbox.root, **self.guest_paths}
        for prefix in sorted(prefixes, key=len, reverse=True):
            if value == prefix or value.startswith(prefix + "/"):
                return str(prefixes[prefix]) + value.removeprefix(prefix)
        return value

    async def _relay(self, command: FakeCommand) -> None:
        """Hold an interactive command's stdout until it is read; it exits after its output."""

        process = command.process
        assert process is not None and process.stdout is not None
        try:
            async with asyncio.timeout(command.body["timeout_seconds"]):
                while chunk := await process.stdout.read(65536):
                    command.stdout += chunk
                    command.stdout_changed.set()
                exit_code = await process.wait()
        except TimeoutError:
            await self._kill(command, "timed_out")
            return
        command.stdout_eof = True
        command.stdout_changed.set()
        if command.status == "running":
            command.status = "exited"
            command.exit_code = exit_code

    async def _write_stdin(self, command: FakeCommand, body: dict[str, Any]) -> httpx.Response:
        if not command.interactive:
            return _error(409, "command_not_interactive")
        offset = body["offset"]
        if offset > command.stdin_offset:
            return _error(409, "stdin_offset_mismatch", {"offset": command.stdin_offset})
        if command.stdin_closed or command.status != "running":
            return httpx.Response(200, json={"offset": command.stdin_offset, "closed": True})
        process = command.process
        assert process is not None and process.stdin is not None
        pending = base64.b64decode(body["data"])[command.stdin_offset - offset :]
        try:
            if pending:
                process.stdin.write(pending)
                await process.stdin.drain()
            if body.get("eof"):
                process.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            command.stdin_closed = True
            return httpx.Response(200, json={"offset": command.stdin_offset, "closed": True})
        command.stdin_offset += len(pending)
        command.stdin_closed = bool(body.get("eof"))
        return httpx.Response(200, json={"offset": command.stdin_offset, "closed": False})

    async def _read_stdout(self, command: FakeCommand, request: httpx.Request) -> httpx.Response:
        if not command.interactive:
            return _error(409, "command_not_interactive")
        offset = int(request.url.params["offset"])
        wait = int(request.url.params.get("wait_seconds", "0"))
        max_bytes = int(request.url.params.get("max_bytes", str(1024 * 1024)))
        if command.status not in {"running", "exited"}:
            # Cancelled, timed out or lost: nothing more will be delivered.
            return httpx.Response(200, json={"offset": offset, "data": "", "eof": True})
        end = command.stdout_start + len(command.stdout)
        if not command.stdout_start <= offset <= end:
            return _error(
                409, "stdout_offset_mismatch", {"start": command.stdout_start, "end": end}
            )
        command.stdout = command.stdout[offset - command.stdout_start :]
        command.stdout_start = offset
        if not command.stdout and not command.stdout_eof and wait:
            command.stdout_changed.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(command.stdout_changed.wait(), wait)
        data = command.stdout[:max_bytes]
        eof = command.stdout_eof and len(data) == len(command.stdout)
        return httpx.Response(
            200,
            json={"offset": offset, "data": base64.b64encode(data).decode(), "eof": eof},
        )

    async def _wait(self, command: FakeCommand) -> None:
        process = command.process
        assert process is not None
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate((command.body.get("stdin") or "").encode()),
                command.body["timeout_seconds"],
            )
        except TimeoutError:
            await self._kill(command, "timed_out")
            return
        if command.status == "running":
            command.stdout = _as_guest(stdout, command.root)
            command.stderr = _as_guest(stderr, command.root)
            command.status = "exited"
            command.exit_code = process.returncode

    async def _kill(self, command: FakeCommand, status: str) -> None:
        if command.status != "running":
            return
        command.status = status
        process = command.process
        if process is not None:
            # The whole group, also when the command itself is gone: what it started may run.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()

    def _storage(self, request: httpx.Request) -> httpx.Response:
        self.storage_requests.append(request)
        key = request.url.path.lstrip("/")
        if request.method == "PUT":
            if request.headers.get("content-length") != str(len(request.content)):
                return httpx.Response(400)
            self.objects[key] = request.content
            return httpx.Response(200)
        if self.refuse_downloads:
            self.refuse_downloads -= 1
            return httpx.Response(403)
        if key not in self.objects:
            return httpx.Response(404)
        if self.break_downloads:
            self.break_downloads -= 1
            return httpx.Response(200, stream=_BrokenStream(self.objects[key][:100]))
        return httpx.Response(200, content=self.objects[key])

    def _copy(
        self, sandbox: FakeSandbox, request: httpx.Request, action: list[str]
    ) -> httpx.Response:
        if sandbox.staged_copies is None:
            return _error(503, "copies_unavailable")
        if not action and request.method == "POST":
            body = json.loads(request.content)
            existing = sandbox.copies.get(body["copy_id"])
            if existing is not None:
                return httpx.Response(200, json=_copy_view(existing))
            unfinished = {"awaiting_upload", "pending", "running"}
            if sum(copy["status"] in unfinished for copy in sandbox.copies.values()) >= (
                MAX_OPEN_COPIES
            ):
                return _error(409, "sandbox_busy")
            key = f"{sandbox.id}/{body['copy_id']}.tar"
            copy = {**body, "key": key, "status": "awaiting_upload", "missing": []}
            if body["direction"] == "in" and body["bytes"] > sandbox.staged_copies["max_bytes"]:
                return _error(413, "copy_too_large", {"bytes": body["bytes"]})
            sandbox.copies[body["copy_id"]] = copy
            if body["direction"] == "out":
                self.copy_outs += 1
                if not self._ends_transient(copy):
                    self._copy_out(sandbox, copy)
            return httpx.Response(202, json=_copy_view(copy))
        copy = sandbox.copies.get(action[0]) if action else None
        if copy is None:
            return httpx.Response(404, json={"error": {"code": "x", "message": "", "detail": {}}})
        committed = action[1:] == ["commit"] and copy["status"] == "awaiting_upload"
        if committed and not self._ends_transient(copy):
            self._copy_in(sandbox, copy)
        return httpx.Response(200, json=_copy_view(copy))

    def _ends_transient(self, copy: dict[str, Any]) -> bool:
        if not self.transient_copies:
            return False
        self.transient_copies -= 1
        self.objects.pop(copy["key"], None)
        copy.update(status="failed", error={"code": "copy_transient", "message": "moved"})
        return True

    def _copy_in(self, sandbox: FakeSandbox, copy: dict[str, Any]) -> None:
        data = self.objects.pop(copy["key"], None)
        if data is None:
            copy.update(status="failed", error={"code": "copy_upload_missing", "message": ""})
            return
        if len(data) != copy["bytes"] or hashlib.sha256(data).hexdigest() != copy["sha256"]:
            copy.update(status="failed", error={"code": "copy_digest_mismatch", "message": ""})
            return
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            members = archive.getmembers()
            if self.fail_copy_ins:
                # Fail part-way, leaving the first member extracted.
                self.fail_copy_ins -= 1
                archive.extractall(
                    sandbox.root / copy.get("path", "."), members=members[:1], filter="data"
                )
                copy.update(
                    status="failed",
                    error={
                        "code": "copy_disk_full",
                        "message": "The staged copy failed: Extracting the archive failed: "
                        "the sandbox ran out of disk space (exit 6).",
                    },
                )
                return
            archive.extractall(sandbox.root / copy.get("path", "."), filter="data")
        copy.update(status="done", files=len(members))

    def _copy_out(self, sandbox: FakeSandbox, copy: dict[str, Any]) -> None:
        buffer = io.BytesIO()
        excludes = set(copy["excludes"])
        with tarfile.open(fileobj=buffer, mode="w:") as archive:
            for path in copy["paths"] or ["."]:
                source = sandbox.root / path
                if not source.exists():
                    copy["missing"].append(path)
                    continue
                archive.add(
                    source,
                    arcname=path,
                    filter=lambda info: None if set(Path(info.name).parts) & excludes else info,
                )
        data = buffer.getvalue()
        copy["bytes"] = len(data)
        assert sandbox.staged_copies is not None
        if len(data) > sandbox.staged_copies["max_bytes"]:
            copy.update(status="failed", error={"code": "copy_too_large", "message": ""})
            return
        self.objects[copy["key"]] = data
        copy.update(status="done", sha256=hashlib.sha256(data).hexdigest())


class _BrokenStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._data
        raise httpx.ReadError("connection reset")


def _copy_view(copy: dict[str, Any]) -> dict[str, Any]:
    # Each read signs a fresh URL.
    copy["signed"] = copy.get("signed", 0) + 1
    signed = {
        "url": f"{STORAGE_URL}/{copy['key']}?signature={copy['signed']}",
        "expires_at": "2026-10-18T12:15:00Z",
    }
    view = {
        "copy_id": copy["copy_id"],
        "direction": copy["direction"],
        "status": copy["status"],
        "bytes": copy.get("bytes"),
        "sha256": copy.get("sha256"),
        "missing": copy["missing"],
        "files": copy.get("files"),
        "error": copy.get("error"),
        "upload": None,
        "download": None,
    }
    if copy["status"] == "awaiting_upload":
        view["upload"] = {
            **signed,
            "method": "PUT",
            "headers": {"Content-Type": "application/x-tar", "Content-Length": str(copy["bytes"])},
        }
    if copy["status"] == "done" and copy["direction"] == "out":
        view["download"] = {**signed, "method": "GET", "headers": {}}
    return view


def _as_guest(output: bytes, root: Path) -> bytes:
    """Name the sandbox's directory as the guest does, ``/workspace``."""

    # The longer name first: one may end with the other (/private/var and /var).
    for host in sorted({str(root.resolve()), str(root)}, key=len, reverse=True):
        output = output.replace(host.encode(), b"/workspace")
    return output


def _json_capped(raw: bytes, limit: int) -> tuple[str, bool]:
    """Cap a stream at ``limit`` bytes as it is encoded in the response JSON."""

    text = raw.decode("utf-8", "replace")

    def encoded(value: str) -> int:
        return len(json.dumps(value, ensure_ascii=False).encode()) - 2

    if encoded(text) <= limit:
        return text, False
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if encoded(text[:middle]) <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low], True


def _error(
    status: int,
    code: str,
    detail: dict[str, Any] | None = None,
    *,
    message: str | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"code": code, "message": message or code, "detail": detail or {}}},
        headers=headers,
    )
