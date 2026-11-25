"""HTTP interface for the Cayu Lambda MicroVM command sidecar."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import ssl
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar, cast

from fastapi import Depends, FastAPI, HTTPException, Request

from .executor_protocol import (
    DEFAULT_EXECUTOR_SOCKET,
    EXECUTOR_SOCKET_ENV,
    ExecutorClient,
    ExecutorError,
)
from .forwards import FORWARD_PORTS, MAX_FORWARD_CONNECTIONS, PortForwardRegistry
from .remote_processes import RemoteProcesses
from .supervisor import (
    MAX_CARRIED_COMMANDS,
    CommandConflictError,
    CommandExecutionBoundary,
    CommandNotFoundError,
    CommandRequestError,
    CommandSupervisor,
    LocalProcesses,
    OwnerFence,
    OwnerLifecycleLeasedError,
    OwnerSupersededError,
    StaleOwnerEpochError,
)
from .token_auth import BearerToken, TokenFileError, check_private_key_file
from .watchdog import SpawnedCommands, Watchdog, WatchdogLimits

LAMBDA_MODE = "lambda"
# Supervises a workspace in a Kubernetes sandbox pod, whose network policy
# isolates the agent instead of a network namespace.
KUBERNETES_MODE = "kubernetes"
SIDECAR_MODE = os.environ.get("CAYU_SIDECAR_MODE", LAMBDA_MODE)
if SIDECAR_MODE not in (LAMBDA_MODE, KUBERNETES_MODE):
    raise RuntimeError(f"CAYU_SIDECAR_MODE must be {LAMBDA_MODE!r} or {KUBERNETES_MODE!r}")
KUBERNETES = SIDECAR_MODE == KUBERNETES_MODE


def _host_token() -> BearerToken:
    # Never from the environment, which other processes in the pod may read.
    path = os.environ.get("CAYU_SIDECAR_TOKEN_FILE")
    if not path:
        raise RuntimeError("Kubernetes mode requires CAYU_SIDECAR_TOKEN_FILE")
    return BearerToken(path)


def _host_tls() -> tuple[str, str]:
    """The certificate and key the sidecar serves HTTPS with (entrypoint.sh hands them to
    Uvicorn), so the host's token never crosses the pod network in clear."""
    certificate = os.environ.get("CAYU_SIDECAR_TLS_CERT_FILE")
    key = os.environ.get("CAYU_SIDECAR_TLS_KEY_FILE")
    if not certificate or not key:
        raise RuntimeError(
            "Kubernetes mode requires CAYU_SIDECAR_TLS_CERT_FILE and CAYU_SIDECAR_TLS_KEY_FILE"
        )
    check_private_key_file(key)
    try:
        ssl.create_default_context(ssl.Purpose.CLIENT_AUTH).load_cert_chain(certificate, key)
    except (OSError, ssl.SSLError) as exc:
        raise TokenFileError(
            f"sidecar TLS certificate {certificate} and key {key} do not load as a pair: {exc}"
        ) from exc
    return certificate, key


# Read before anything starts, so a bad token or TLS file stops the sidecar.
HOST_TOKEN = _host_token() if KUBERNETES else None
HOST_TLS = _host_tls() if KUBERNETES else None
ROOT = os.environ.get("CAYU_MICROVM_WORKSPACE_ROOT", "/workspace")
PROTOCOL_VERSION = "8"
# Optional protocol 8 features a host checks for before using them.
CAPABILITIES = ["owner_epoch", "carry_commands"]
if KUBERNETES:
    # egress_relay: a command's proxy settings and transport token are relayed
    # from the pod's loopback, so the token stays in this container.
    CAPABILITIES.extend(["bearer_auth", "boot_id", "egress_relay"])
# Changes whenever the sidecar process starts. Health combines it with the
# executor's, so a host sees either container restart, which loses every command.
BOOT_ID = str(uuid.uuid4()) if KUBERNETES else None
AGENT_UID = int(os.environ.get("CAYU_MICROVM_AGENT_UID", "1000"))
AGENT_GID = int(os.environ.get("CAYU_MICROVM_AGENT_GID", "1000"))
AGENT_NETNS = None if KUBERNETES else os.environ.get("CAYU_MICROVM_AGENT_NETNS", "cayu-agent")
# In Lambda mode commands run in this MicroVM, so this process's sandbox watchdog
# watches them; in Kubernetes mode the agent container's executor runs its own.
# The limits are read now, so a malformed one stops the sidecar.
WATCHDOG_LIMITS = None if KUBERNETES else WatchdogLimits.from_environment()
SPAWNED = None if WATCHDOG_LIMITS is None else SpawnedCommands()
# In Kubernetes mode commands run in the agent container, as its own user,
# through its executor; this container has no workspace and no agent UID to drop to.
PROCESSES = (
    RemoteProcesses(
        ExecutorClient(
            os.environ.get(EXECUTOR_SOCKET_ENV, DEFAULT_EXECUTOR_SOCKET),
            session=cast("str", BOOT_ID),
            on_restart=lambda: _executor_restarted(),
        )
    )
    if KUBERNETES
    else None
)
EXECUTION_BOUNDARY = CommandExecutionBoundary(
    agent_uid=None if KUBERNETES else AGENT_UID,
    agent_gid=None if KUBERNETES else AGENT_GID,
    agent_netns=AGENT_NETNS,
    loopback_relay=KUBERNETES,
)
SUPERVISOR = CommandSupervisor(
    root=ROOT,
    execution_boundary=EXECUTION_BOUNDARY,
    # In Lambda mode commands run here, and each spawn is reported to the watchdog.
    processes=PROCESSES if PROCESSES is not None else LocalProcesses(spawned=SPAWNED),
)
OWNER = OwnerFence()
# Without an agent veth gateway, forwards listen on the pod's loopback.
FORWARDS = PortForwardRegistry(listen_host="127.0.0.1") if KUBERNETES else PortForwardRegistry()
# 409 on claims rejects stale epochs, 412 rejects superseded owners, and 423
# reports a lifecycle lease held by the current owner; hosts need not parse bodies.
OWNER_SUPERSEDED_STATUS = 412
STALE_OWNER_EPOCH_STATUS = 409
OWNER_LIFECYCLE_LEASED_STATUS = 423
OWNER_SUPERSEDED_REASON = "owner_superseded"
# Interactive stdio blocks on pipes and long polls. Its own pool keeps that
# waiting from starving the default pool that serves every other endpoint.
INTERACTIVE_IO = ThreadPoolExecutor(max_workers=32, thread_name_prefix="cayu-interactive")
# Each relayed connection keeps one read long poll open, and each forward one
# accept long poll, so forwards get their own pools too. The poll pool fits every
# poll the forward limits allow. Writes and connection closes have a separate pool
# sized to the connection limit, since a write can block while a guest stops
# reading, so host bytes never queue behind a long poll. Threads start on demand.
FORWARD_POLL_IO = ThreadPoolExecutor(
    max_workers=len(FORWARD_PORTS) * (MAX_FORWARD_CONNECTIONS + 1),
    thread_name_prefix="cayu-forward-poll",
)
FORWARD_IO = ThreadPoolExecutor(
    max_workers=len(FORWARD_PORTS) * MAX_FORWARD_CONNECTIONS,
    thread_name_prefix="cayu-forward",
)


async def _require_host_token(request: Request) -> None:
    scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
    if (
        HOST_TOKEN is None
        # Only over the TLS entrypoint.sh serves; a sidecar started without it serves nothing.
        or request.url.scheme != "https"
        or scheme.lower() != "bearer"
        or not credentials
        or not HOST_TOKEN.accepts(credentials.encode())
    ):
        raise HTTPException(
            status_code=401,
            detail="a valid sidecar bearer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    watchdog = (
        None
        if WATCHDOG_LIMITS is None or SPAWNED is None
        else Watchdog.for_this_sandbox(WATCHDOG_LIMITS, SPAWNED).start()
    )
    try:
        yield
    finally:
        if watchdog is not None:
            watchdog.stop()


if KUBERNETES:
    # Every route, /health included, needs the host's token; the schema is not served.
    app = FastAPI(
        title="Cayu Lambda MicroVM sidecar",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        dependencies=[Depends(_require_host_token)],
    )
else:
    app = FastAPI(
        title="Cayu Lambda MicroVM sidecar", docs_url=None, redoc_url=None, lifespan=_lifespan
    )

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., Any])


def _lambda_route(path: str) -> Callable[[_Endpoint], _Endpoint]:
    """Register a POST route only in Lambda mode; the endpoint stays importable."""

    def register(endpoint: _Endpoint) -> _Endpoint:
        if KUBERNETES:
            return endpoint
        return app.post(path)(endpoint)

    return register


def _executor_restarted() -> None:
    """The agent container's processes are gone: lose the owner and guest work as a restart would.

    The changed boot ID in health tells the host; a stale owner's next fenced
    call is refused, and a new claim cancels whatever records remain.
    """
    OWNER.reset()
    SUPERVISOR.cancel_all()
    FORWARDS.close_all()


def _close_guest_relays() -> None:
    EXECUTION_BOUNDARY.close()
    FORWARDS.close_all()


@app.get("/health")
async def health() -> dict[str, Any]:
    response: dict[str, Any] = {
        "status": "ok",
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": list(CAPABILITIES),
    }
    if PROCESSES is not None:
        # An unreachable executor fails health, so the pod stops being ready.
        try:
            response["boot_id"] = await asyncio.to_thread(PROCESSES.boot_id, cast("str", BOOT_ID))
        except ExecutorError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return response


@_lambda_route("/aws/lambda-microvms/runtime/v1/ready")
async def ready_hook() -> dict[str, str]:
    """Tell the image builder the command sidecar is ready to snapshot."""
    return {"status": "ok"}


@app.post("/v1/owner")
async def claim_owner(payload: dict[str, Any]) -> dict[str, Any]:
    """Make the caller the only host allowed to start commands.

    A claim that supersedes another resets the agent proxy relay (in Kubernetes
    mode the relay keeps its port and target until the new owner's first proxied
    command retargets it) and closes every port forward before the new owner can
    start anything, then cancels
    every command of earlier owners. The
    response is sent only after that cancellation, so a completed takeover
    leaves no earlier owner's command able to run. That holds for a retried
    claim too: a host whose takeover request failed in flight re-presents the
    same claim, which the fence treats as already current, so every accepted
    claim waits for earlier owners' commands to stop, not only the one that
    swapped the owner.

    With ``carry_commands`` (command IDs, which needs ``owner_epoch``) the
    listed commands of earlier owners are moved to the new owner instead of
    cancelled, when the fence grants it: the claim supersedes an owner with an
    epoch strictly above every accepted one. ``carried_commands`` in the
    response lists the ones the new owner now holds; every other command of an
    earlier owner is cancelled as without it.
    """
    try:
        carry = _carry_request(payload.get("carry_commands"))
        generation, superseded = await asyncio.to_thread(
            OWNER.claim,
            payload.get("claim_id"),
            on_supersede=_close_guest_relays,
            owner_epoch=payload.get("owner_epoch"),
            carry=carry is not None,
            on_carry=None if carry is None else functools.partial(_carry_listed, carry),
        )
    except StaleOwnerEpochError as exc:
        raise HTTPException(status_code=STALE_OWNER_EPOCH_STATUS, detail=str(exc)) from exc
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OwnerLifecycleLeasedError as exc:
        raise HTTPException(status_code=OWNER_LIFECYCLE_LEASED_STATUS, detail=str(exc)) from exc
    carried = None
    if carry is not None:
        carried = await asyncio.to_thread(_carry_granted, generation, carry)
    # Runs for every accepted claim, so a retried takeover also waits for the
    # first call's cancellations. Stopped commands are skipped, and the current
    # owner's own commands are never earlier than its generation. The first
    # owner has no earlier generation to stop.
    if generation > 1:
        await asyncio.to_thread(
            SUPERVISOR.cancel_all,
            reason=OWNER_SUPERSEDED_REASON,
            before_generation=generation,
        )
    response: dict[str, Any] = {"generation": generation, "superseded_previous": superseded}
    if carried is not None:
        response["carried_commands"] = carried
    return response


def _carry_request(value: object) -> list[str] | None:
    if value is None:
        return None
    if type(value) is not list or len(value) > MAX_CARRIED_COMMANDS:
        raise CommandRequestError(
            f"carry_commands must be a list of at most {MAX_CARRIED_COMMANDS} command IDs"
        )
    for command_id in value:
        if type(command_id) is not str or not command_id.strip() or "/" in command_id:
            raise CommandRequestError("carry_commands must list command IDs")
    return cast("list[str]", value)


def _carry_listed(command_ids: list[str], generation: int) -> list[str]:
    # Run by the claim under the fence, right after the swap: no other owner acts meanwhile.
    return SUPERVISOR.carry(command_ids, generation=generation)


def _carry_granted(generation: int, command_ids: list[str]) -> list[str]:
    # What the claim moved (and, for a repeated claim, still holds), read under the fence.
    with OWNER.carrying(generation) as granted:
        if not granted:
            return []
        return SUPERVISOR.carry(command_ids, generation=generation)


@app.post("/v1/owner/check")
async def check_owner(payload: dict[str, Any]) -> dict[str, bool]:
    return {"current": OWNER.is_current(payload.get("claim_id"))}


@_lambda_route("/v1/owner/lifecycle")
async def acquire_lifecycle(payload: dict[str, Any]) -> dict[str, Any]:
    """Confirm the caller still owns the MicroVM and block takeover until it acts.

    The host calls this immediately before the provider's suspend or terminate.
    The lease ends only when the guest's hook for the leased action runs or the
    host releases it after its attempt was refused or definitively rejected;
    it never expires by time.
    """
    try:
        return await asyncio.to_thread(
            OWNER.acquire_lifecycle, payload.get("claim_id"), payload.get("action")
        )
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc


@_lambda_route("/v1/owner/lifecycle/release")
async def release_lifecycle(payload: dict[str, Any]) -> dict[str, str]:
    try:
        await asyncio.to_thread(OWNER.release_lifecycle, payload.get("claim_id"))
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    return {"status": "released"}


def _start_admitted(
    owner_claim: object, command_id: str, payload: dict[str, Any]
) -> dict[str, Any]:
    # Validation, which may install the agent proxy relay, and registration run
    # while the fence is held, so a takeover either precedes them (and this
    # start is refused) or follows them (and cancels this command).
    with OWNER.admitted(owner_claim) as generation:
        return SUPERVISOR.start(command_id, payload, owner_generation=generation)


@app.post("/v1/commands", status_code=202)
async def start_command(payload: dict[str, Any]) -> dict[str, Any]:
    command_id = payload.get("command_id")
    if not isinstance(command_id, str):
        raise HTTPException(status_code=400, detail="command_id must be a string")
    command_payload = dict(payload)
    command_payload.pop("command_id", None)
    owner_claim = command_payload.pop("owner_claim", None)
    try:
        return await asyncio.to_thread(_start_admitted, owner_claim, command_id, command_payload)
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    except OwnerLifecycleLeasedError as exc:
        raise HTTPException(status_code=OWNER_LIFECYCLE_LEASED_STATUS, detail=str(exc)) from exc
    except CommandConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ExecutorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _configure_control_relay_admitted(
    owner_claim: object, host: object, port: object
) -> dict[str, Any]:
    # Like command admission, the relay is configured while the fence is held,
    # so a takeover (which closes the execution boundary) either precedes this
    # and refuses it, or follows it and clears the relay.
    with OWNER.admitted(owner_claim):
        return EXECUTION_BOUNDARY.configure_control_relay(host, port)


@app.post("/v1/control-relay")
async def configure_control_relay(payload: dict[str, Any]) -> dict[str, Any]:
    """Relay the agent namespace's ``cayu-control`` name to one private control server.

    Only the current owner may configure it. The relay forwards TCP only; the
    guest verifies the control server's TLS certificate end to end.
    """
    try:
        return await asyncio.to_thread(
            _configure_control_relay_admitted,
            payload.get("owner_claim"),
            payload.get("host"),
            payload.get("port"),
        )
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    except OwnerLifecycleLeasedError as exc:
        raise HTTPException(status_code=OWNER_LIFECYCLE_LEASED_STATUS, detail=str(exc)) from exc
    except CommandConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _open_forward_admitted(payload: dict[str, Any]) -> dict[str, Any]:
    # Opened while the fence is held, like a command start, so a takeover
    # either refuses this open or closes the forward it created.
    with OWNER.admitted(payload.get("owner_claim")) as generation:
        return FORWARDS.open(
            payload.get("forward_id"),
            owner_generation=generation,
            timeout_s=payload.get("timeout_s"),
        )


@app.post("/v1/forwards")
async def open_forward(payload: dict[str, Any]) -> dict[str, Any]:
    """Listen on the agent veth gateway and hold its connections for the owner to relay.

    The owner long-polls for accepted connections and moves their bytes; the
    guest never gets a route to the host.
    """
    return await _forward_call(lambda: _open_forward_admitted(payload), executor=None)


@app.post("/v1/forwards/{forward_id}/accept")
async def accept_forward(forward_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Long-poll for connections accepted after the ``after`` connection number."""
    return await _owned_forward_call(
        FORWARD_POLL_IO,
        payload,
        FORWARDS.accept,
        forward_id,
        after=payload.get("after"),
        wait_s=payload.get("wait_s", 0),
    )


@app.post("/v1/forwards/{forward_id}/connections/{connection}/read")
async def read_forward(forward_id: str, connection: int, payload: dict[str, Any]) -> dict[str, Any]:
    """Long-poll a connection's guest bytes from ``offset``, acknowledging earlier ones."""
    return await _owned_forward_call(
        FORWARD_POLL_IO,
        payload,
        FORWARDS.read,
        forward_id,
        connection,
        offset=payload.get("offset"),
        max_bytes=payload.get("max_bytes"),
        wait_s=payload.get("wait_s", 0),
    )


@app.post("/v1/forwards/{forward_id}/connections/{connection}/write")
async def write_forward(
    forward_id: str, connection: int, payload: dict[str, Any]
) -> dict[str, Any]:
    """Send host bytes to a connection; ``offset`` makes a retry idempotent."""
    return await _owned_forward_call(
        FORWARD_IO,
        payload,
        FORWARDS.write,
        forward_id,
        connection,
        offset=payload.get("offset"),
        data_base64=payload.get("data_base64", ""),
        eof=payload.get("eof", False),
    )


@app.post("/v1/forwards/{forward_id}/connections/{connection}/close")
async def close_forward_connection(
    forward_id: str, connection: int, payload: dict[str, Any]
) -> dict[str, Any]:
    return await _owned_forward_call(
        FORWARD_IO, payload, FORWARDS.close_connection, forward_id, connection
    )


@app.post("/v1/forwards/{forward_id}/close")
async def close_forward(forward_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Close a forward and its connections; an unknown ID leaves a tombstone.

    A superseded owner cannot close anything. It learns instead whether the
    takeover's teardown of the forward finished: ``closed`` is true only once
    the forward is neither admitted nor retained, and ``owner_superseded``
    tells it a newer owner exists.
    """

    def close() -> dict[str, Any]:
        try:
            OWNER.require(payload.get("owner_claim"))
        except OwnerSupersededError:
            return FORWARDS.superseded_close(forward_id)
        return FORWARDS.close(forward_id)

    return await _forward_call(close, executor=None)


async def _owned_forward_call(
    executor: ThreadPoolExecutor,
    payload: dict[str, Any],
    operation: Any,
    *arguments: Any,
    **keywords: Any,
) -> dict[str, Any]:
    # The fence is checked, not held: a takeover closes every forward itself.
    def call() -> dict[str, Any]:
        generation = OWNER.require(payload.get("owner_claim"))
        return operation(*arguments, owner_generation=generation, **keywords)

    return await _forward_call(call, executor=executor)


async def _forward_call(call: Any, *, executor: ThreadPoolExecutor | None) -> dict[str, Any]:
    try:
        return await asyncio.get_running_loop().run_in_executor(executor, call)
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    except OwnerLifecycleLeasedError as exc:
        raise HTTPException(status_code=OWNER_LIFECYCLE_LEASED_STATUS, detail=str(exc)) from exc
    except CommandNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CommandConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/v1/commands/{command_id}")
async def get_command(command_id: str) -> dict[str, Any]:
    try:
        result = await asyncio.to_thread(SUPERVISOR.get, command_id)
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if result["state"] == "not_found":
        raise HTTPException(status_code=404, detail="command not found")
    return result


@app.post("/v1/commands/{command_id}/stdin")
async def write_command_stdin(command_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Write stdin of an interactive command; ``offset`` makes a retry idempotent."""
    return await _interactive_call(
        payload,
        SUPERVISOR.write_stdin,
        command_id,
        offset=payload.get("offset"),
        data_base64=payload.get("data_base64", ""),
        eof=payload.get("eof", False),
    )


@app.post("/v1/commands/{command_id}/stdout")
async def read_command_stdout(command_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Long-poll stdout of an interactive command from ``offset``.

    Reading at an offset acknowledges every earlier byte, so the sidecar holds
    only output the host has not yet confirmed.
    """
    return await _interactive_call(
        payload,
        SUPERVISOR.read_stdout,
        command_id,
        offset=payload.get("offset"),
        max_bytes=payload.get("max_bytes"),
        wait_s=payload.get("wait_s", 0),
    )


async def _interactive_call(
    payload: dict[str, Any], operation: Any, command_id: str, **arguments: Any
) -> dict[str, Any]:
    # Only the current owner moves a command's stdio. The fence is checked, not
    # held: a takeover cancels the earlier owner's commands itself.
    try:
        await asyncio.to_thread(OWNER.require, payload.get("owner_claim"))
        return await asyncio.get_running_loop().run_in_executor(
            INTERACTIVE_IO, functools.partial(operation, command_id, **arguments)
        )
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    except OwnerLifecycleLeasedError as exc:
        raise HTTPException(status_code=OWNER_LIFECYCLE_LEASED_STATUS, detail=str(exc)) from exc
    except CommandNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/commands/{command_id}/release")
async def release_command(command_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Drop a read result; a carried command needs its current owner's ``owner_claim``."""
    try:
        result = await asyncio.to_thread(
            SUPERVISOR.release, command_id, owner_generation=_caller_generation(payload)
        )
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc
    if result["state"] == "not_found":
        raise HTTPException(status_code=404, detail="command not found")
    return result


@app.delete("/v1/commands/{command_id}")
async def cancel_command(command_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Cancel a command; a carried command needs its current owner's ``owner_claim``."""
    try:
        return await asyncio.to_thread(
            SUPERVISOR.cancel, command_id, owner_generation=_caller_generation(payload)
        )
    except CommandRequestError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OwnerSupersededError as exc:
        raise HTTPException(status_code=OWNER_SUPERSEDED_STATUS, detail=str(exc)) from exc


def _caller_generation(payload: dict[str, Any] | None) -> int | None:
    claim = None if payload is None else payload.get("owner_claim")
    return None if claim is None else OWNER.current_generation(claim)


@_lambda_route("/aws/lambda-microvms/runtime/v1/run")
async def run_hook(payload: Any = None) -> dict[str, str]:
    del payload
    return {"status": "ok"}


@_lambda_route("/aws/lambda-microvms/runtime/v1/resume")
async def resume_hook(payload: dict[str, Any] | None = None) -> dict[str, str]:
    del payload
    OWNER.settle_lifecycle("resume")
    return {"status": "ok"}


async def _stop_guest_work() -> None:
    """Cancel every command and close every forward, attempting both.

    A failed cancellation must not leave forwards admitted, so the forward
    teardown runs regardless and the first failure is reported.
    """
    failure: Exception | None = None
    try:
        await asyncio.to_thread(SUPERVISOR.cancel_all)
    except Exception as exc:
        failure = exc
    try:
        await asyncio.to_thread(FORWARDS.close_all)
    except Exception as exc:
        failure = failure or exc
    if failure is not None:
        raise failure


@_lambda_route("/aws/lambda-microvms/runtime/v1/suspend")
async def suspend_hook(payload: dict[str, Any] | None = None) -> dict[str, str]:
    del payload
    try:
        await _stop_guest_work()
    finally:
        # The provider applied the leased suspend even if cleanup failed.
        # Retained forward custody is settled separately by its next close.
        OWNER.settle_lifecycle("suspend")
    return {"status": "ok"}


@_lambda_route("/aws/lambda-microvms/runtime/v1/terminate")
async def terminate_hook(payload: dict[str, Any] | None = None) -> dict[str, str]:
    del payload
    try:
        await _stop_guest_work()
    finally:
        OWNER.settle_lifecycle("terminate")
    return {"status": "ok"}
