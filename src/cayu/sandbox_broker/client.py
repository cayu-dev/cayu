"""HTTPS client for Cayu Cloud's sandbox broker contract (``cayu.cloud.sandbox`` v1).

The client knows only the wire contract: it creates a sandbox from a catalog
image, polls it, renews its lease, starts, polls and cancels commands (including interactive stdio), copies
files in and out as staged copies, and destroys it. It
holds a broker credential (the Agent's sandbox token or an Organization API
key), never a cloud-provider credential, endpoint or image identity, and it
imports no provider SDK. A staged copy's signed storage URL is sent only the
archive and the headers the broker signed, never the broker credential.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import secrets
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from typing import Annotated, Any, BinaryIO, Literal, get_args
from urllib.parse import quote, urlsplit

import certifi
import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from cayu._signed_links import open_signed, signed
from cayu._task_wait import run_thread_to_completion
from cayu._version import __version__
from cayu.releases import RELEASE_ID_ENV
from cayu.runners.base import CommandEndedBy

__all__ = [
    "BROKER_API_URL_ENV",
    "BROKER_APPLICATION_ID_ENV",
    "BROKER_REQUEST_TIMEOUT_ENV",
    "BROKER_TOKEN_ENV",
    "MAX_COMMAND_ARGUMENT_BYTES",
    "MAX_COMMAND_ARGV_BYTES",
    "MAX_COMMAND_ENV_BYTES",
    "MAX_COMMAND_OUTPUT_BYTES",
    "MAX_COMMAND_STDIN_BYTES",
    "MAX_EGRESS_HOSTS",
    "MAX_GIT_REPOSITORIES",
    "MAX_LEASE_SECONDS",
    "MAX_NPM_PACKAGES",
    "MAX_PROVENANCE_ID_CHARS",
    "MAX_QUEUE_SECONDS",
    "MAX_STDIO_CHUNK_BYTES",
    "MAX_WAIT_SECONDS",
    "MIN_COMMAND_OUTPUT_BYTES",
    "MIN_LEASE_SECONDS",
    "SandboxAgentBrokerListener",
    "SandboxAllocationFailedError",
    "SandboxArchiveTooLargeError",
    "SandboxBrokerClient",
    "SandboxBrokerError",
    "SandboxBrokerRefusedError",
    "SandboxBrokerSettings",
    "SandboxBrokerUnavailableError",
    "SandboxBusyError",
    "SandboxCapacity",
    "SandboxCapacityScope",
    "SandboxCommand",
    "SandboxCopy",
    "SandboxCopyFailedError",
    "SandboxEgress",
    "SandboxEgressMode",
    "SandboxFailure",
    "SandboxGit",
    "SandboxGuarantees",
    "SandboxImage",
    "SandboxKeepFreeUnsupportedError",
    "SandboxLeaseLostError",
    "SandboxLimitCapacity",
    "SandboxMemoryTooLargeError",
    "SandboxMemoryUnsupportedError",
    "SandboxNotFoundError",
    "SandboxNotReadyError",
    "SandboxNpm",
    "SandboxOrganizationCapacity",
    "SandboxPlacesKeptFreeError",
    "SandboxProvenance",
    "SandboxQueueCapacity",
    "SandboxQueuedRequest",
    "SandboxQuotaExceededError",
    "SandboxRecord",
    "SandboxSignedTransfer",
    "SandboxStagedCopies",
    "SandboxStdinWrite",
    "SandboxStdoutChunk",
    "validate_egress",
    "validate_egress_hosts",
    "validate_git_egress",
    "validate_git_repositories",
    "validate_npm_egress",
    "validate_npm_packages",
]

_LOGGER = logging.getLogger(__name__)

#: Base URL of the Cloud API, for example ``https://cloud.cayu.ai``. Cloud injects it.
BROKER_API_URL_ENV = "CAYU_CLOUD_API_URL"
#: Per-Agent sandbox credential (Cloud injects it), or an Organization API key with
#: the ``sandboxes`` scope.
BROKER_TOKEN_ENV = "CAYU_CLOUD_SANDBOX_TOKEN"
#: The Agent (Cloud application) whose ``/sandboxes`` routes the client uses. Cloud injects it.
BROKER_APPLICATION_ID_ENV = "CAYU_CLOUD_APPLICATION_ID"
#: Optional per-request timeout for broker calls.
BROKER_REQUEST_TIMEOUT_ENV = "CAYU_CLOUD_SANDBOX_REQUEST_TIMEOUT_SECONDS"

MIN_LEASE_SECONDS = 60
MAX_LEASE_SECONDS = 3_600
#: The longest a create may wait in Cloud's queue for capacity (``queue_seconds``).
MAX_QUEUE_SECONDS = 3_600
#: The most places a create may ask Cloud to keep free beside it (``keep_free``).
MAX_KEEP_FREE = 100
MAX_WAIT_SECONDS = 20
MAX_COMMAND_STDIN_BYTES = 1024 * 1024
MIN_COMMAND_OUTPUT_BYTES = 1024
MAX_COMMAND_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_COMMAND_ARGV_ITEMS = 1_024
MAX_COMMAND_ARGV_BYTES = 256 * 1024
#: Linux's per-argument limit (MAX_ARG_STRLEN - 1); larger programs go through stdin.
MAX_COMMAND_ARGUMENT_BYTES = 131_071
#: Cayu Cloud's limits on a command's added environment; keep them identical to Cloud.
#: Each ``NAME=value`` counts its UTF-8 bytes (no terminator) and is also held to
#: ``MAX_COMMAND_ARGUMENT_BYTES``, as Linux holds each environment string.
MAX_COMMAND_ENV_ITEMS = 1_000
MAX_COMMAND_ENV_BYTES = 256 * 1024
MAX_ARCHIVE_PATHS = 1_000
MAX_ARCHIVE_EXCLUDES = 50
#: The most one interactive stdin write carries, or one stdout read returns.
MAX_STDIO_CHUNK_BYTES = 1024 * 1024
#: The most hosts one ``allowlist`` egress names.
MAX_EGRESS_HOSTS = 50
#: The most repositories one sandbox fetches with the Agent's brokered git credentials.
MAX_GIT_REPOSITORIES = 50
#: The most npm packages one sandbox reads with the Agent's brokered npm credentials.
MAX_NPM_PACKAGES = 50
#: How long one broker request may take. On Cayu Cloud a request crosses the portal
#: (35 s), API Gateway (30 s) and the broker's own wait (up to 20 s, inside the gateway's
#: bound), so the client waits longer than the slowest hop and gets that hop's answer
#: instead of timing out first. The broker contract advertises no wait to derive it from.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 45.0
#: Worst-case growth of one output byte in the response JSON: a control byte
#: becomes a six-byte ``\u00XX`` escape. The broker measures each stream's
#: ``output_limit_bytes`` on that encoded form.
JSON_OUTPUT_EXPANSION = 6
# Each stream's limit is measured as it appears in the JSON, so two full
# streams plus the command's other fields bound a response.
_MAX_RESPONSE_BYTES = 2 * MAX_COMMAND_OUTPUT_BYTES + 64 * 1024
#: A capacity answer is a few small numbers and one Organization id.
_MAX_CAPACITY_RESPONSE_BYTES = 64 * 1024
#: Cloud's bound on an Organization id a hosting Agent names (``on_behalf_of``).
_MAX_ORGANIZATION_ID = 200
_MAX_ERROR_TEXT = 300
#: How often ``wait_until_ready`` asks about a starting sandbox at first. A warm start is
#: ready a second or two after its create, so a short poll lets the caller see it sooner.
_STARTING_POLL_SECONDS = 0.25
#: How long the short poll lasts. A start still going after it is cold (about 15 s), so
#: the poll falls back to ``_READY_POLL_SECONDS`` and a cold start costs about 30 reads.
_STARTING_POLL_WINDOW_SECONDS = 5.0
_READY_POLL_SECONDS = 1.0
_LABEL_KEY = re.compile(r"[a-z0-9_.-]{1,63}")
_COMMAND_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")
#: The longest id ``_COMMAND_ID`` takes, for a command or a copy.
_MAX_ID_CHARS = 128
_MAX_LABELS = 10
_MAX_LABEL_VALUE = 200
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_EGRESS_HOST_LENGTH = 253
_EGRESS_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_EGRESS_HOST_NAME = re.compile(rf"{_EGRESS_HOST_LABEL}(?:\.{_EGRESS_HOST_LABEL})*")
# Special-use top-level names never name a public host, so an allowlist can't hold them.
_SPECIAL_USE_LABELS = frozenset(
    {"alt", "arpa", "home", "internal", "invalid", "local", "localhost", "onion", "test"}
)
_GIT_PATH_SEGMENT = re.compile(r"[A-Za-z0-9._-]{1,100}")
_MAX_GIT_PATH_SEGMENTS = 10
_NPM_PACKAGE = re.compile(r"@[a-z0-9][a-z0-9._-]{0,99}/[a-z0-9][a-z0-9._-]{0,99}")
_RETRY_DELAYS_SECONDS = (0.5, 1.0, 2.0)
#: The pause between attempts once a call retries a broker outage past its quick retries.
_OUTAGE_RETRY_SECONDS = 1.0
#: How long a command or a staged copy the sandbox has no free slot for waits for one, and
#: the pauses between its attempts: the first, doubled each time up to the last.
_BUSY_RETRY_SECONDS = 120.0
_BUSY_RETRY_PAUSES = (0.25, 2.0)
#: The product each broker request names, so the broker can tell Runtime versions apart.
_USER_AGENT = f"cayu/{__version__} python-httpx/{httpx.__version__}"
#: How long a call waits out a sandbox moving between broker owners. A broker that stops
#: hands its sandboxes over at once; one that is lost lets its hold lapse after a minute,
#: and another broker adopts the sandbox on its next pass.
_HANDOVER_WAIT_SECONDS = 150.0
#: The pause before asking again during a handover when the answer names none, and the
#: bounds on one it names.
_HANDOVER_RETRY_SECONDS = 2.0
_HANDOVER_RETRY_BOUNDS = (0.5, 10.0)
#: Every code the contract names. A response without one is judged by its status.
_KNOWN_CODES = frozenset(
    {
        "scope_required",
        "sandbox_idempotency_conflict",
        "sandbox_invalid",
        "image_unknown",
        "egress_mode_unsupported",
        "sandbox_quota_exceeded",
        "sandbox_places_kept_free",
        "sandbox_memory_unsupported",
        "on_behalf_of_not_allowed",
        "sandboxes_unavailable",
        "sandbox_not_ready",
        "sandbox_handover",
        "sandbox_busy",
        "command_id_conflict",
        "archive_too_large",
        "copy_id_conflict",
        "copy_too_large",
        "copies_unavailable",
        "command_not_interactive",
        "stdin_offset_mismatch",
        "stdout_offset_mismatch",
        "git_credentials_unsupported",
        "git_repositories_unbound",
        "npm_packages_unsupported",
        "npm_packages_unbound",
    }
)

SandboxEgressMode = Literal["none", "public_web", "allowlist"]
_EGRESS_MODES = ("none", "public_web", "allowlist")
SandboxStatus = Literal["provisioning", "ready", "destroying", "destroyed", "failed"]
CommandStatus = Literal["running", "exited", "timed_out", "cancelled", "failed"]
CopyStatus = Literal["awaiting_upload", "pending", "running", "done", "failed", "expired"]
#: The limits a sandbox holds a place under, in the order a create checks them.
SandboxCapacityScope = Literal["agent", "organization", "install"]
# A count in a capacity answer: a JSON integer, never a bool, float or string.
_Count = Annotated[int, Field(strict=True, ge=0)]
_STAGED_CHUNK_BYTES = 1024 * 1024
#: Refusals of a copy's start that the broker gives only once it has looked for the copy_id
#: and found no copy this request started. It checks the credential, the body and whether
#: the install offers staged copies before that, and anything in front of the broker can
#: answer without a code, so no other refusal says what became of an earlier attempt.
_COPY_NOT_STARTED_CODES = frozenset(
    {"sandbox_busy", "sandbox_not_ready", "copy_too_large", "copy_id_conflict"}
)
#: Transport errors from before the request was sent: no connection was made or free.
_UNSENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
#: A staged copy waits at least this long, plus a second per MiB, to finish.
_COPY_TIMEOUT_FLOOR_SECONDS = 600.0
_COPY_BYTES_PER_SECOND = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")


class SandboxBrokerError(RuntimeError):
    """A broker call failed. ``code`` is the contract's error code when one was returned.

    ``outcome_unknown`` is true when the request may have been applied all the same: this
    answer, or an attempt before it that was sent and never answered, leaves that open.
    """

    outcome_unknown: bool = False

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.detail = dict(detail or {})


class SandboxBrokerRefusedError(SandboxBrokerError):
    """The broker or something before it refused the request; this attempt changed nothing."""


class SandboxQuotaExceededError(SandboxBrokerRefusedError):
    """The Agent or Organization is at its concurrent sandbox limit."""

    @property
    def scope(self) -> str | None:
        value = self.detail.get("scope")
        return value if type(value) is str else None

    @property
    def limit(self) -> int | None:
        value = self.detail.get("limit")
        return value if type(value) is int else None


class SandboxPlacesKeptFreeError(SandboxBrokerRefusedError):
    """The create fits, but fewer than its ``keep_free`` places would stay free beside it.

    Nothing was created. Ask again once a sandbox ends. ``available`` is the fewest places
    free under any limit before the create, and ``limited_by`` names that limit.
    """

    @property
    def keep_free(self) -> int | None:
        value = self.detail.get("keep_free")
        return value if type(value) is int else None

    @property
    def available(self) -> int | None:
        value = self.detail.get("available")
        return value if type(value) is int else None

    @property
    def limited_by(self) -> SandboxCapacityScope | None:
        value = self.detail.get("limited_by")
        return value if value in get_args(SandboxCapacityScope) else None


class SandboxKeepFreeUnsupportedError(SandboxBrokerRefusedError):
    """The Cloud predates ``keep_free`` and refused the create for naming it; nothing was created.

    The client doesn't send the create again without it, since that would give up the places
    the caller asked to keep. A caller that can do without them sends it with ``keep_free=0``.
    """


class SandboxMemoryTooLargeError(SandboxBrokerRefusedError):
    """The create's ``memory_mib`` is over what this Cloud gives a sandbox; nothing was created.

    ``max_memory_mib`` is the most a create may ask for, which ``capacity`` reports too. The
    contract's code is ``sandbox_memory_unsupported``.
    """

    @property
    def memory_mib(self) -> int | None:
        value = self.detail.get("memory_mib")
        return value if type(value) is int else None

    @property
    def max_memory_mib(self) -> int | None:
        value = self.detail.get("max_memory_mib")
        return value if type(value) is int else None


class SandboxMemoryUnsupportedError(SandboxBrokerRefusedError):
    """The Cloud predates ``memory_mib`` and refused the create for naming it; nothing was created.

    The client doesn't send the create again without it, since the sandbox would have less
    memory than the caller asked for. A caller that can do with Cloud's default leaves it out.
    """


class SandboxArchiveTooLargeError(SandboxBrokerRefusedError):
    """A staged copy is over the limit it was held to; ``bytes`` is what it would take."""

    @property
    def bytes(self) -> int | None:
        value = self.detail.get("bytes")
        return value if type(value) is int else None


class SandboxNotFoundError(SandboxBrokerRefusedError):
    """The sandbox or command does not exist for this caller."""


class SandboxNotReadyError(SandboxBrokerRefusedError):
    """The sandbox is not ``ready``, so it accepts no operation."""


class SandboxBusyError(SandboxBrokerRefusedError):
    """The sandbox has its maximum of commands or unfinished copies; this one did not start."""


class SandboxBrokerUnavailableError(SandboxBrokerError):
    """The broker could not be reached, or answered 408, 429 or 5xx without a contract code.

    These are retryable. ``outcome_unknown`` is true when the request may have
    been applied before it failed.
    """

    def __init__(self, message: str, *, outcome_unknown: bool = False, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.outcome_unknown = outcome_unknown


class SandboxHandoverError(SandboxBrokerUnavailableError):
    """The sandbox is moving to another broker owner; nothing was done, so ask again.

    It stays ``ready`` throughout. ``retry_after_s`` is the pause the broker asked for.
    """

    def __init__(self, message: str, *, retry_after_s: float, **kwargs: Any) -> None:
        super().__init__(message, outcome_unknown=False, **kwargs)
        self.retry_after_s = retry_after_s


class SandboxCopyFailedError(SandboxBrokerError):
    """A staged copy finished ``failed``; ``code`` is the copy's error code."""

    def __init__(self, message: str, *, copy: SandboxCopy, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.copy = copy


class SandboxAllocationFailedError(SandboxBrokerError):
    """The broker reported the sandbox ``failed`` before it became ready."""


class SandboxLeaseLostError(SandboxBrokerError):
    """The sandbox's lease lapsed or the sandbox was destroyed underneath its user."""


class SandboxFailure(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    code: str
    message: str = ""


class SandboxEgress(BaseModel):
    """A sandbox's egress as its record reports it.

    ``hosts`` is set only for ``allowlist``: the hosts Cloud's proxy lets the
    sandbox reach, in Cloud's canonical form (lowercased, deduplicated, sorted).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    mode: str
    hosts: tuple[str, ...] | None = None
    #: For ``agent_broker``: the listener's address (never its token), the SHA-256 of the
    #: CA the sandbox trusts (``sha256:<hex>``) and where Cloud wrote it in the sandbox.
    listener_host: str | None = None
    listener_port: int | None = None
    ca_certificate_sha256: str | None = None
    ca_path: str | None = None
    #: How many tunnels the sandbox may hold open at once through the broker serving it,
    #: once it is ready; ``None`` before then and from a broker that doesn't publish it.
    tunnel_limit: int | None = None

    @model_validator(mode="before")
    @classmethod
    def _listener_fields(cls, value: Any) -> Any:
        # The record nests the listener; a shape this client doesn't understand
        # reports no listener rather than invalidating the record.
        if not isinstance(value, Mapping):
            return value
        owned = dict(value)
        listener = owned.pop("listener", None)
        if isinstance(listener, Mapping):
            host, port = listener.get("host"), listener.get("port")
            if type(host) is str and type(port) is int:
                owned["listener_host"], owned["listener_port"] = host, port
        for name in ("ca_certificate_sha256", "ca_path"):
            if type(owned.get(name)) is not str:
                owned.pop(name, None)
        limit = owned.get("tunnel_limit")
        if type(limit) is not int or limit < 1:
            owned.pop("tunnel_limit", None)
        return owned

    @field_validator("hosts", mode="before")
    @classmethod
    def _hosts_or_none(cls, value: Any) -> Any:
        # A shape this client doesn't understand reports no hosts rather than
        # invalidating the record.
        if isinstance(value, list | tuple) and all(type(item) is str for item in value):
            return tuple(value)
        return None


@dataclass(frozen=True)
class SandboxAgentBrokerListener:
    """Where an ``agent_broker`` sandbox's connections go: a listener the Agent runs.

    ``host`` is the Agent pod's non-public IPv4 address and ``port`` one of the
    kernel's ephemeral ports. ``token`` (64 lowercase hex characters) is the secret
    Cloud presents to the listener, and ``ca_certificate`` the PEM CA the listener's
    certificate comes from, which the sandbox trusts. The token never appears in a
    repr; Cloud never returns it.
    """

    host: str
    port: int
    ca_certificate: str
    token: str = field(repr=False)

    def __post_init__(self) -> None:
        from cayu.egress import agent_broker

        agent_broker.non_public_ipv4(self.host)
        if type(self.port) is not int or self.port not in agent_broker.AGENT_BROKER_LISTENER_PORTS:
            raise ValueError("The agent broker listener port must be from 32768 to 60999.")
        if type(self.token) is not str or _SHA256.fullmatch(self.token) is None:
            raise ValueError("The agent broker listener token must be 64 lowercase hex characters.")
        if (
            type(self.ca_certificate) is not str
            or not self.ca_certificate.startswith("-----BEGIN CERTIFICATE-----")
            or len(self.ca_certificate) > _MAX_CA_CERTIFICATE_CHARS
        ):
            raise ValueError("The agent broker CA must be one PEM certificate of at most 8 KiB.")

    def wire(self) -> dict[str, Any]:
        return {
            "mode": "agent_broker",
            "listener": {"host": self.host, "port": self.port, "token": self.token},
            "ca_certificate": self.ca_certificate,
        }


# The contract's bound on an agent broker CA: one PEM certificate of at most 8 KiB.
_MAX_CA_CERTIFICATE_CHARS = 8 * 1024
#: Cloud's bound on each id a sandbox's ``provenance`` names.
MAX_PROVENANCE_ID_CHARS = 256


def _provenance_id(value: Any) -> str | None:
    """An id Cloud accepts in ``provenance`` (1 to 256 printable characters), else None."""

    if type(value) is not str or not 1 <= len(value) <= MAX_PROVENANCE_ID_CHARS:
        return None
    return value if value.isprintable() else None


class SandboxProvenance(BaseModel):
    """What a sandbox is created for: the Release its creator's process runs, and the session
    and task it works on, so a sandbox left behind can be traced to where it came from.

    Cayu Cloud records the ids as the create states them (the contract's ``provenance``) and
    returns them on the record. Provenance never fails a create: an id Cloud wouldn't take
    (empty, longer than ``MAX_PROVENANCE_ID_CHARS``, not printable) is left out.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    release_id: str | None = None
    session_id: str | None = None
    task_id: str | None = None

    @field_validator("release_id", "session_id", "task_id", mode="before")
    @classmethod
    def _id(cls, value: Any) -> Any:
        return _provenance_id(value)

    def wire(self) -> dict[str, str] | None:
        """The ids as a create sends them, or None when there are none."""

        return self.model_dump(exclude_none=True) or None


class SandboxNpm(BaseModel):
    """The npm packages a sandbox reads with the Agent's brokered npm credentials, as its
    record reports them (``host/@scope/name``)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    packages: tuple[str, ...] = ()

    @field_validator("packages", mode="before")
    @classmethod
    def _packages(cls, value: Any) -> Any:
        # As with git: a shape this client doesn't understand reports none.
        if isinstance(value, list | tuple) and all(type(item) is str for item in value):
            return tuple(value)
        return ()


class SandboxGit(BaseModel):
    """The repositories a sandbox fetches with the Agent's brokered git credentials, as its
    record reports them (``host/path``, the host lowercased, the path exactly as named)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    repositories: tuple[str, ...] = ()

    @field_validator("repositories", mode="before")
    @classmethod
    def _repositories(cls, value: Any) -> Any:
        # A shape this client doesn't understand reports none rather than invalidating
        # the record.
        if isinstance(value, list | tuple) and all(type(item) is str for item in value):
            return tuple(value)
        return ()


class SandboxGuarantees(BaseModel):
    """What Cloud enforces for a sandbox, as a versioned list of items.

    From version 3, ``boundary`` names what separates the sandbox's commands from the
    host (``virtual_machine`` or ``user_space_kernel``). It is descriptive only: the
    items alone back admission.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    version: int
    boundary: str | None = None
    items: tuple[str, ...] = ()

    @field_validator("boundary", mode="before")
    @classmethod
    def _boundary(cls, value: Any) -> Any:
        # A shape this client doesn't understand reports none rather than invalidating
        # the record.
        return value if type(value) is str else None

    def has(self, item: str) -> bool:
        # Version 1 items are never removed in later versions.
        return self.version >= 1 and item in self.items


class SandboxStagedCopies(BaseModel):
    """What the install offers for staged copies: one copy's bytes and a sandbox's."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    max_bytes: int
    sandbox_max_bytes: int


class SandboxImageIdentity(BaseModel):
    """The identity of the image a sandbox started from, when the broker reports one.

    A broker that builds an application's own coding image reports what it was
    built from, so a toolchain profile can be bound to the same build inputs
    locally and on Cloud. ``trusted_build_context_sha256`` is the digest of the
    reviewed build inputs; it doesn't depend on the architecture, unlike
    ``content_digest``. Older brokers report nothing.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str | None = None
    content_digest: str | None = None
    trusted_build_context_sha256: str | None = None
    platform_architecture: str | None = None

    @property
    def fingerprint(self) -> str:
        return (
            "sha256:"
            + hashlib.sha256(
                json.dumps(
                    self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            ).hexdigest()
        )


class SandboxRecord(BaseModel):
    """The broker's sandbox record. ``provider`` is informational only."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(min_length=1)
    pool_events: bool = False
    application_id: str | None = None
    image: str
    egress: SandboxEgress
    status: SandboxStatus
    failure: SandboxFailure | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    provider: str | None = None
    created_at: datetime | None = None
    ready_at: datetime | None = None
    lease_expires_at: datetime | None = None
    max_expires_at: datetime | None = None
    destroyed_at: datetime | None = None
    destroy_reason: str | None = None
    #: Increases each time another broker takes the sandbox over; ``None`` from a broker
    #: that doesn't report it.
    owner_epoch: int | None = None
    #: Set while a ``provisioning`` sandbox waits in Cloud's queue for capacity: when it
    #: gives up and fails with ``capacity_unavailable``. ``None`` once it is admitted.
    queued_until: datetime | None = None
    staged_copies: SandboxStagedCopies | None = None
    #: Whether the broker runs interactive commands in this sandbox. A broker that
    #: doesn't say so refuses them, so its absence means it doesn't.
    interactive_commands: bool = False
    #: How many commands the sandbox runs at once, interactive ones included; ``None`` from a
    #: broker that doesn't say.
    max_running_commands: int | None = None
    #: The most memory the sandbox may use in all, in MiB; ``None`` from a broker that
    #: doesn't say.
    memory_mib: int | None = None
    guarantees: SandboxGuarantees | None = None
    image_identity: SandboxImageIdentity | None = None
    #: The repositories the sandbox fetches with brokered git credentials; ``None`` without
    #: them, and from a broker that predates them.
    git: SandboxGit | None = None
    #: The npm packages the sandbox reads with brokered npm credentials; ``None`` without
    #: them, and from a broker that predates them.
    npm: SandboxNpm | None = None
    #: The Release, session and task its create named; ``None`` when it named none, and from
    #: a broker that predates them.
    provenance: SandboxProvenance | None = None

    @field_validator("owner_epoch", mode="before")
    @classmethod
    def _owner_epoch_or_none(cls, value: Any) -> Any:
        return value if type(value) is int and value >= 0 else None

    @field_validator("max_running_commands", "memory_mib", mode="before")
    @classmethod
    def _positive_or_none(cls, value: Any) -> Any:
        return value if type(value) is int and value > 0 else None

    @field_validator("provenance", mode="before")
    @classmethod
    def _provenance_or_none(cls, value: Any) -> Any:
        return value if isinstance(value, Mapping | SandboxProvenance) else None

    @field_validator("git", mode="before")
    @classmethod
    def _git_or_none(cls, value: Any) -> Any:
        if isinstance(value, SandboxGit) or value is None:
            return value
        return SandboxGit.model_validate(dict(value)) if isinstance(value, Mapping) else None

    @field_validator("npm", mode="before")
    @classmethod
    def _npm_or_none(cls, value: Any) -> Any:
        if isinstance(value, SandboxNpm) or value is None:
            return value
        return SandboxNpm.model_validate(dict(value)) if isinstance(value, Mapping) else None

    @field_validator("image_identity", mode="before")
    @classmethod
    def _image_identity_or_none(cls, value: Any) -> Any:
        # A shape this client doesn't understand reports no identity rather
        # than invalidating the record.
        if isinstance(value, SandboxImageIdentity):
            return value
        if not isinstance(value, Mapping):
            return None
        try:
            return SandboxImageIdentity.model_validate(dict(value))
        except ValidationError:
            return None

    @field_validator("pool_events", mode="before")
    @classmethod
    def _pool_events_offered(cls, value: Any) -> bool:
        return value is True

    @field_validator("interactive_commands", mode="before")
    @classmethod
    def _interactive_commands_offered(cls, value: Any) -> bool:
        # ``true``, or an object describing the offer as ``staged_copies`` does.
        # Any other shape offers nothing rather than invalidating the record.
        return value is True or isinstance(value, Mapping)


class SandboxImage(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str
    description: str = ""
    toolchain: Any = None
    guarantees: SandboxGuarantees | None = None


class SandboxCommand(BaseModel):
    """One command's state. Output is complete only once ``finished``."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    command_id: str
    status: CommandStatus
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    #: When the broker accepted the command.
    started_at: datetime | None = None
    #: When the broker handed it to the sandbox; brokers that don't report it leave it out.
    dispatched_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    interactive: bool = False
    #: Why a ``failed`` command ended without its own outcome: ``broker_handover`` when the
    #: broker serving the sandbox changed while it ran, so it may have run; ``never_started``
    #: when the sandbox was destroyed before any broker started it. ``None`` otherwise.
    interrupted: str | None = None
    #: Why the sandbox's watchdog ended an ``exited`` command to keep itself running;
    #: ``None`` otherwise, and from brokers that don't report it.
    ended_by: CommandEndedBy | None = None

    @field_validator("interrupted", mode="before")
    @classmethod
    def _interrupted_or_none(cls, value: Any) -> Any:
        return value if type(value) is str else None

    @field_validator("ended_by", mode="before")
    @classmethod
    def _ended_by_or_none(cls, value: Any) -> CommandEndedBy | None:
        # A malformed value is left out rather than invalidating the command's outcome.
        if value is None:
            return None
        try:
            return CommandEndedBy.model_validate(value)
        except ValidationError:
            _LOGGER.warning("The sandbox broker reported a malformed ended_by; ignoring it.")
            return None

    @property
    def finished(self) -> bool:
        return self.status != "running"


class SandboxSignedTransfer(BaseModel):
    """One request to the install's storage, signed by the broker for one staged object."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    url: str = Field(repr=False)
    method: Literal["PUT", "GET"]
    headers: dict[str, str] = Field(default_factory=dict)
    expires_at: datetime | None = None


class SandboxCopyError(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    code: str
    message: str = ""


class SandboxCopy(BaseModel):
    """One staged copy. ``size`` is the wire's ``bytes``."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    copy_id: str
    direction: Literal["in", "out"]
    status: CopyStatus
    size: int | None = Field(default=None, alias="bytes")
    sha256: str | None = None
    path: str | None = None
    files: int | None = None
    unpacked_bytes: int | None = None
    paths: tuple[str, ...] | None = None
    excludes: tuple[str, ...] | None = None
    missing: tuple[str, ...] = ()
    upload: SandboxSignedTransfer | None = None
    download: SandboxSignedTransfer | None = None
    error: SandboxCopyError | None = None
    created_at: datetime | None = None
    finished_at: datetime | None = None
    expires_at: datetime | None = None

    @property
    def finished(self) -> bool:
        return self.status in {"done", "failed", "expired"}


class SandboxLimitCapacity(BaseModel):
    """One concurrency limit as ``GET .../sandboxes/capacity`` reports it.

    ``limit`` is the most sandboxes it allows, ``in_use`` the sandboxes holding a
    place under it, ``queued`` the creates waiting in the queue for one, and
    ``available`` the places free (never below 0).
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    limit: _Count
    in_use: _Count
    queued: _Count
    available: _Count

    @model_validator(mode="after")
    def _free_places_fit_the_limit(self) -> SandboxLimitCapacity:
        if self.available > max(0, self.limit - self.in_use):
            raise ValueError("available exceeds the limit's free places")
        return self


class SandboxOrganizationCapacity(SandboxLimitCapacity):
    """The Organization limit, with the id of the Organization the numbers are for."""

    id: str = Field(strict=True, min_length=1, max_length=_MAX_ORGANIZATION_ID)


class SandboxQueuedRequest(BaseModel):
    """Where one of the Agent's queued creates stands.

    ``waiting_for`` names the limit that holds it back. ``position`` is how many
    places have to free up under that limit, if nothing else changes, before it
    is admitted: 1 means the next one. Cloud admits queued creates by fair
    share, so it is an estimate and can move back as well as forward.

    ``position`` is ``None`` whenever Cloud can't work it out exactly: when
    places freed under that limit alone would never admit the create, because
    another limit would hold it back too; when places are free but other
    creates could take them first; when the create is too far back for the
    fixed amount of work Cloud spends on each read; and for the second or so
    while another Agent's queued creates are being admitted. A position Cloud
    does report is always worked out in full.

    Both are ``None`` only when a free place is certainly this create's: under
    each of its limits, more places are free than all the other creates that
    could take one plus those of its own Agent queued ahead of it. Cloud's next
    admission pass, within a second or so, takes it.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str = Field(strict=True, min_length=1)
    queued_until: datetime
    waiting_for: SandboxCapacityScope | None
    position: Annotated[int, Field(strict=True, ge=1)] | None

    @model_validator(mode="after")
    def _position_needs_a_limit(self) -> SandboxQueuedRequest:
        if self.position is not None and self.waiting_for is None:
            raise ValueError("a queued request has a position but no limit it waits for")
        return self


class SandboxQueueCapacity(BaseModel):
    """How many more creates the Agent may queue, the longest ``queue_seconds``,
    and where each of the Agent's queued creates stands.

    ``requests`` lists the Agent's own creates still waiting in the queue, for
    any Organization, oldest first and at most 100. It is ``None`` from a Cloud
    that doesn't report queue positions yet.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    available: _Count
    max_seconds: _Count
    requests: tuple[SandboxQueuedRequest, ...] | None = None


class SandboxCapacity(BaseModel):
    """What one more of the Agent's sandboxes would find under each limit right now.

    ``available`` is the fewest free places under any limit: how many creates
    are admitted now without queueing, if nothing else changes. ``limited_by``
    names that limit, the ``scope`` a create over it is refused with
    (``SandboxQuotaExceededError.scope``). ``install`` is ``None`` when the
    install sets no install-wide limit. It is a snapshot, not a reservation:
    another Agent may take a free place first.

    ``max_memory_mib`` is the most memory a create may ask for with ``memory_mib``; ``None``
    from a Cloud that doesn't report it.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    available: _Count
    limited_by: SandboxCapacityScope
    agent: SandboxLimitCapacity
    organization: SandboxOrganizationCapacity
    install: SandboxLimitCapacity | None
    queue: SandboxQueueCapacity
    max_memory_mib: _Count | None = None

    def scope(self, name: SandboxCapacityScope) -> SandboxLimitCapacity | None:
        """The named limit; ``None`` only for ``install`` when the install sets none."""

        if name == "agent":
            return self.agent
        if name == "organization":
            return self.organization
        if name == "install":
            return self.install
        raise ValueError("Sandbox capacity scope must be 'agent', 'organization' or 'install'.")

    @model_validator(mode="after")
    def _consistent(self) -> SandboxCapacity:
        tightest = self.scope(self.limited_by)
        if tightest is None:
            raise ValueError("limited_by names a limit the install doesn't set")
        scopes = [self.agent, self.organization]
        if self.install is not None:
            scopes.append(self.install)
        if self.available != tightest.available or any(
            self.available > scope.available for scope in scopes
        ):
            raise ValueError("available isn't the fewest free places under any limit")
        if self.queue.available > self.agent.limit:
            raise ValueError("queue.available exceeds the Agent's limit")
        if self.queue.requests is not None and len(self.queue.requests) > self.agent.queued:
            raise ValueError("queue.requests lists more creates than the Agent has queued")
        return self

    def queued_request(self, sandbox_id: str) -> SandboxQueuedRequest | None:
        """Where the Agent's queued sandbox ``sandbox_id`` stands; ``None`` when it isn't
        listed as waiting (admitted, ended, another Agent's, or past the first 100)."""

        for request in self.queue.requests or ():
            if request.id == sandbox_id:
                return request
        return None


@dataclass(frozen=True)
class SandboxStdinWrite:
    """Where an interactive command's stdin ends after a write; ``closed`` when the command
    takes no more input and nothing was added."""

    offset: int
    closed: bool


@dataclass(frozen=True)
class SandboxStdoutChunk:
    """An interactive command's stdout from ``offset``; ``eof`` once ``data`` is the rest."""

    offset: int
    data: bytes = field(repr=False)
    eof: bool


@dataclass(frozen=True)
class SandboxBrokerSettings:
    """Where the broker is and how to authenticate to it.

    ``from_env`` reads ``CAYU_CLOUD_API_URL``, ``CAYU_CLOUD_APPLICATION_ID`` and
    ``CAYU_CLOUD_SANDBOX_TOKEN`` (all required; Cloud injects them into every
    Agent process) and the optional ``CAYU_CLOUD_SANDBOX_REQUEST_TIMEOUT_SECONDS``
    (default ``DEFAULT_REQUEST_TIMEOUT_SECONDS``, 45).
    The API URL must be HTTPS; plain HTTP is accepted only for a loopback host.

    ``release_id`` is the Release this process runs, which a create that names its
    provenance includes unless it names a Release itself; ``from_env`` reads
    ``CAYU_RELEASE_ID``, which Cloud states in every Agent process, and leaves it out when
    it isn't one Cloud would take.
    """

    api_url: str
    application_id: str
    token: str = field(repr=False)
    request_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    release_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("api_url", "application_id", "token"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip() or value != value.strip():
                raise ValueError(f"Sandbox broker {name} must be a nonblank string.")
        parts = urlsplit(self.api_url)
        if parts.scheme not in {"https", "http"} or not parts.hostname:
            raise ValueError("Sandbox broker api_url must be an absolute HTTPS URL.")
        if parts.scheme == "http" and parts.hostname not in _LOCAL_HOSTS:
            raise ValueError("Sandbox broker api_url must use HTTPS outside loopback.")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Sandbox broker api_url must not carry credentials or a query.")
        if "/" in self.application_id:
            raise ValueError("Sandbox broker application_id must not contain '/'.")
        if any(ord(character) < 0x21 or ord(character) > 0x7E for character in self.token):
            raise ValueError("Sandbox broker token must be printable ASCII without spaces.")
        timeout = self.request_timeout_s
        if type(timeout) not in {int, float} or not isfinite(timeout) or timeout <= 0:
            raise ValueError("Sandbox broker request_timeout_s must be a positive number.")
        if self.release_id is not None and _provenance_id(self.release_id) is None:
            raise ValueError(
                "Sandbox broker release_id must be 1 to "
                f"{MAX_PROVENANCE_ID_CHARS} printable characters."
            )
        object.__setattr__(self, "api_url", self.api_url.rstrip("/"))
        object.__setattr__(self, "request_timeout_s", float(timeout))

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> SandboxBrokerSettings:
        env = os.environ if environ is None else environ
        missing = [
            name
            for name in (BROKER_API_URL_ENV, BROKER_APPLICATION_ID_ENV, BROKER_TOKEN_ENV)
            if not env.get(name, "").strip()
        ]
        if missing:
            raise ValueError("Sandbox broker configuration is missing: " + ", ".join(missing) + ".")
        timeout_text = env.get(BROKER_REQUEST_TIMEOUT_ENV, "").strip()
        try:
            timeout = float(timeout_text) if timeout_text else DEFAULT_REQUEST_TIMEOUT_SECONDS
        except ValueError:
            raise ValueError(f"{BROKER_REQUEST_TIMEOUT_ENV} must be a number of seconds.") from None
        return cls(
            api_url=env[BROKER_API_URL_ENV].strip(),
            application_id=env[BROKER_APPLICATION_ID_ENV].strip(),
            token=env[BROKER_TOKEN_ENV].strip(),
            request_timeout_s=timeout,
            release_id=_provenance_id(env.get(RELEASE_ID_ENV, "").strip()),
        )


def validate_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """Check labels against the contract before sending them."""

    if not isinstance(labels, Mapping):
        raise TypeError("Sandbox labels must be a mapping.")
    if len(labels) > _MAX_LABELS:
        raise ValueError(f"Sandbox labels allow at most {_MAX_LABELS} keys.")
    owned: dict[str, str] = {}
    for key, value in labels.items():
        if type(key) is not str or _LABEL_KEY.fullmatch(key) is None:
            raise ValueError("Sandbox label keys must match [a-z0-9_.-]{1,63}.")
        if type(value) is not str or len(value) > _MAX_LABEL_VALUE or not value.isprintable():
            raise ValueError(
                f"Sandbox label values must be printable text of at most {_MAX_LABEL_VALUE} "
                "characters."
            )
        owned[key] = value
    return owned


def _egress_host(value: object) -> str:
    if type(value) is not str:
        raise TypeError("Each sandbox egress host must be a string.")
    pattern = value.strip().lower().removesuffix(".")
    name = pattern.removeprefix("*.")
    labels = name.split(".")
    if (
        not name
        or len(pattern) > _MAX_EGRESS_HOST_LENGTH
        # An IPv6 address fails the name pattern (it has colons) and an IPv4
        # address the numeric last label below, so no address passes.
        or _EGRESS_HOST_NAME.fullmatch(name) is None
        # A public host has a registered name under a top-level domain: at least
        # two labels, the last neither numeric (an address) nor special-use.
        or len(labels) < 2
        or labels[-1].isdigit()
        or labels[-1] in _SPECIAL_USE_LABELS
    ):
        raise ValueError(
            f"{value!r} isn't a sandbox egress host: name a public DNS host such as pypi.org, "
            "or *.example.com for every name under example.com (no addresses, ports, schemes "
            "or paths)."
        )
    return pattern


def validate_egress_hosts(hosts: Sequence[str]) -> tuple[str, ...]:
    """Check an ``allowlist`` egress's hosts as Cloud does, and return their canonical form.

    1 to ``MAX_EGRESS_HOSTS`` DNS names, each exact (``pypi.org``) or a
    wildcard for every name below one (``*.githubusercontent.com`` covers
    ``objects.githubusercontent.com``, not ``githubusercontent.com``). IP
    addresses, ports, schemes, paths, single-label names, special-use names
    (``.internal``, ``.local``, ``.invalid`` and the like) and ``*.`` over a
    single label are refused. The result is lowercased, without trailing dots,
    deduplicated and sorted, which is how Cloud's record returns it.
    """

    if isinstance(hosts, str | bytes) or not isinstance(hosts, Sequence):
        raise TypeError("Sandbox egress hosts must be a sequence of host names, not one string.")
    if not 1 <= len(hosts) <= MAX_EGRESS_HOSTS:
        raise ValueError(f"Sandbox egress hosts must name 1 to {MAX_EGRESS_HOSTS} hosts.")
    return tuple(sorted({_egress_host(host) for host in hosts}))


def validate_egress(
    egress_mode: object, egress_hosts: Sequence[str] | None
) -> tuple[SandboxEgressMode, tuple[str, ...] | None]:
    """Check an egress mode and its hosts: ``allowlist`` needs hosts, the others take none."""

    if egress_mode not in _EGRESS_MODES:
        raise ValueError("Sandbox egress must be 'none', 'public_web' or 'allowlist'.")
    if egress_mode == "allowlist":
        if egress_hosts is None:
            raise ValueError("Sandbox egress 'allowlist' needs the hosts it may reach.")
        return "allowlist", validate_egress_hosts(egress_hosts)
    if egress_hosts is not None:
        raise ValueError("Sandbox egress hosts are only for egress 'allowlist'.")
    return ("none" if egress_mode == "none" else "public_web"), None


def validate_git_repositories(repositories: Sequence[str]) -> tuple[str, ...]:
    """Check the repositories a sandbox fetches with brokered git credentials, as Cloud does,
    and return their canonical form.

    1 to ``MAX_GIT_REPOSITORIES`` entries, each ``host/path`` without a scheme
    (``github.com/example/app.git``): one public DNS host, no wildcard, and 2 to 10
    path segments of letters, digits, ``.``, ``_`` and ``-``. The host is lowercased; the
    path is kept exactly, case and a trailing ``.git`` included, apart from leading and
    trailing slashes, because only the git host knows which spellings name the same
    repository. Name each one as the sandbox's clone URL spells it. The result is
    deduplicated and sorted, which is how Cloud's record returns it.
    """

    if isinstance(repositories, str | bytes) or not isinstance(repositories, Sequence):
        raise TypeError("Sandbox git repositories must be a sequence, not one string.")
    if not 1 <= len(repositories) <= MAX_GIT_REPOSITORIES:
        raise ValueError(
            f"Sandbox git repositories must name 1 to {MAX_GIT_REPOSITORIES} repositories."
        )
    canonical: set[str] = set()
    for item in repositories:
        if type(item) is not str:
            raise TypeError("Each sandbox git repository must be a string such as host/owner/name.")
        host, _, path = item.strip().partition("/")
        segments = path.strip("/").split("/")
        if (
            "://" in item
            or host.strip().startswith("*.")
            or not 2 <= len(segments) <= _MAX_GIT_PATH_SEGMENTS
            or not all(_GIT_PATH_SEGMENT.fullmatch(segment) for segment in segments)
            or any(segment in {".", ".."} for segment in segments)
        ):
            raise ValueError(
                f"{item!r} isn't a sandbox git repository: name it as host/owner/name, such as "
                "github.com/example/app.git, without a scheme."
            )
        canonical.add(f"{_egress_host(host)}/{'/'.join(segments)}")
    return tuple(sorted(canonical))


def validate_git_egress(
    repositories: tuple[str, ...], egress_mode: str, egress_hosts: tuple[str, ...] | None
) -> None:
    """Git needs a way to its hosts: ``public_web``, or an ``allowlist`` naming each exactly."""

    _validate_relayed_egress(
        repositories, egress_mode, egress_hosts, what="git repositories", host="git host"
    )


def validate_npm_packages(packages: Sequence[str]) -> tuple[str, ...]:
    """Check the packages a sandbox reads with brokered npm credentials, as Cloud does, and
    return their canonical form.

    1 to ``MAX_NPM_PACKAGES`` entries, each ``host/@scope/name`` without a scheme or a
    version (``npm.pkg.github.com/@example/design``): the registry's public DNS host, no
    wildcard, and a scoped package in lowercase. The result is deduplicated and sorted,
    which is how Cloud's record returns it.
    """

    if isinstance(packages, str | bytes) or not isinstance(packages, Sequence):
        raise TypeError("Sandbox npm packages must be a sequence, not one string.")
    if not 1 <= len(packages) <= MAX_NPM_PACKAGES:
        raise ValueError(f"Sandbox npm packages must name 1 to {MAX_NPM_PACKAGES} packages.")
    canonical: set[str] = set()
    for item in packages:
        if type(item) is not str:
            raise TypeError("Each sandbox npm package must be a string such as host/@scope/name.")
        host, _, name = item.strip().partition("/")
        if host.strip().startswith("*.") or _NPM_PACKAGE.fullmatch(name) is None:
            raise ValueError(
                f"{item!r} isn't a sandbox npm package: name it as host/@scope/name, such as "
                "npm.pkg.github.com/@example/design, in lowercase, without a scheme or version."
            )
        canonical.add(f"{_egress_host(host)}/{name}")
    return tuple(sorted(canonical))


def validate_npm_egress(
    packages: tuple[str, ...],
    egress_mode: str,
    egress_hosts: tuple[str, ...] | None,
    *,
    git_repositories: tuple[str, ...] | None = None,
) -> None:
    """npm needs a way to its registries, as git does to its hosts, and none of them can be a
    git host of the same sandbox."""

    _validate_relayed_egress(
        packages, egress_mode, egress_hosts, what="npm packages", host="npm registry"
    )
    shared = sorted(_relayed_hosts(packages) & _relayed_hosts(git_repositories or ()))
    if shared:
        raise ValueError(
            f"{shared[0]} can't serve both the git repositories and the npm packages of a sandbox."
        )


def _relayed_hosts(names: tuple[str, ...]) -> set[str]:
    return {item.split("/", 1)[0] for item in names}


def _validate_relayed_egress(
    names: tuple[str, ...],
    egress_mode: str,
    egress_hosts: tuple[str, ...] | None,
    *,
    what: str,
    host: str,
) -> None:
    if egress_mode not in {"public_web", "allowlist"}:
        raise ValueError(
            f"Sandbox {what} need egress 'allowlist' (or 'public_web') to reach their host."
        )
    if egress_mode == "allowlist":
        unlisted = sorted(_relayed_hosts(names) - set(egress_hosts or ()))
        if unlisted:
            raise ValueError(
                f"Sandbox egress hosts must name each {host} exactly: add {unlisted[0]}."
            )


def validate_lease_seconds(lease_seconds: int) -> int:
    if (
        type(lease_seconds) is not int
        or not MIN_LEASE_SECONDS <= lease_seconds <= MAX_LEASE_SECONDS
    ):
        raise ValueError(
            f"Sandbox lease_seconds must be an integer from {MIN_LEASE_SECONDS} to "
            f"{MAX_LEASE_SECONDS}."
        )
    return lease_seconds


def validate_queue_seconds(queue_seconds: int) -> int:
    """Check how long a create may wait in Cloud's queue: 0 (never) to ``MAX_QUEUE_SECONDS``."""

    if type(queue_seconds) is not int or not 0 <= queue_seconds <= MAX_QUEUE_SECONDS:
        raise ValueError(f"Sandbox queue_seconds must be an integer from 0 to {MAX_QUEUE_SECONDS}.")
    return queue_seconds


def validate_keep_free(keep_free: int, *, queue_seconds: int = 0) -> int:
    """Check how many places a create keeps free: 0 (none) to ``MAX_KEEP_FREE``.

    It can't be combined with ``queue_seconds``: a queued create takes the first place that frees.
    """

    if type(keep_free) is not int or not 0 <= keep_free <= MAX_KEEP_FREE:
        raise ValueError(f"Sandbox keep_free must be an integer from 0 to {MAX_KEEP_FREE}.")
    if keep_free and queue_seconds:
        raise ValueError(
            "Sandbox keep_free and queue_seconds can't be combined: a queued create takes the "
            "first place that frees."
        )
    return keep_free


def validate_memory_mib(memory_mib: int | None) -> int | None:
    """Check the memory a create asks for: a positive number of MiB, or ``None`` to ask nothing.

    The least and the most a sandbox may have are Cloud's to say.
    """

    if memory_mib is not None and (type(memory_mib) is not int or memory_mib < 1):
        raise ValueError("Sandbox memory_mib must be a positive integer (MiB) or None.")
    return memory_mib


def validate_command_id(command_id: object) -> str:
    """``command_id`` as the broker takes it: 1 to 128 of ``[A-Za-z0-9._:-]``."""

    if type(command_id) is not str or _COMMAND_ID.fullmatch(command_id) is None:
        raise ValueError("Sandbox command_id must be 1 to 128 of [A-Za-z0-9._:-].")
    return command_id


def validate_command_shape(
    argv: Sequence[str], env: Mapping[str, str] | None, stdin: str | None
) -> None:
    """Check a command against the broker's request bounds before it is sent."""

    if not argv or len(argv) > MAX_COMMAND_ARGV_ITEMS:
        raise ValueError(f"Sandbox command argv must hold 1 to {MAX_COMMAND_ARGV_ITEMS} strings.")
    if any(type(item) is not str or "\0" in item for item in argv):
        raise ValueError("Sandbox command argv must be strings without NUL bytes.")
    # The broker refuses an empty argument, and fails a command with a blank one in a way
    # that reads as a lost sandbox.
    if not all(item.strip() for item in argv):
        raise ValueError(
            "Brokered sandboxes don't take empty or blank argv arguments; "
            "use a shell script for a command that needs one."
        )
    sizes = [len(item.encode("utf-8")) for item in argv]
    if any(size > MAX_COMMAND_ARGUMENT_BYTES for size in sizes):
        raise ValueError(
            f"Sandbox command argv arguments are limited to {MAX_COMMAND_ARGUMENT_BYTES} bytes "
            "each; pass larger programs through stdin."
        )
    if sum(sizes) > MAX_COMMAND_ARGV_BYTES:
        raise ValueError(f"Sandbox command argv exceeds {MAX_COMMAND_ARGV_BYTES} bytes.")
    variables = dict(env or {})
    if len(variables) > MAX_COMMAND_ENV_ITEMS:
        raise ValueError(f"Sandbox command env allows at most {MAX_COMMAND_ENV_ITEMS} variables.")
    env_sizes = [len(f"{key}={value}".encode()) for key, value in variables.items()]
    if any(size > MAX_COMMAND_ARGUMENT_BYTES for size in env_sizes):
        raise ValueError(
            f"Sandbox command env variables (NAME=value) are limited to "
            f"{MAX_COMMAND_ARGUMENT_BYTES} bytes each."
        )
    if sum(env_sizes) > MAX_COMMAND_ENV_BYTES:
        raise ValueError(f"Sandbox command env exceeds {MAX_COMMAND_ENV_BYTES} bytes.")
    if stdin is not None and len(stdin.encode("utf-8")) > MAX_COMMAND_STDIN_BYTES:
        raise ValueError(f"Sandbox command stdin exceeds {MAX_COMMAND_STDIN_BYTES} bytes.")


def relative_workspace_path(path: str | None) -> str | None:
    """Return ``path`` relative to ``/workspace``, or ``None`` for the workspace itself."""

    if path is None:
        return None
    if type(path) is not str:
        raise TypeError("Sandbox workspace paths must be strings.")
    if path.startswith("/"):
        raise ValueError("Sandbox workspace paths must be relative and stay inside /workspace.")
    # Whitespace is part of a path name; trimming it would alias distinct paths.
    normalized = path.rstrip("/")
    if normalized in {"", "."}:
        return None
    if any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise ValueError("Sandbox workspace paths must be relative and stay inside /workspace.")
    return normalized


@dataclass
class _CopyInDispatch:
    """Whether a copy in may still be extracting; each new attempt starts it over."""

    mutation_possible: bool = False
    settled: bool = False


class SandboxBrokerClient:
    """Async client for one Agent's ``/v1/applications/{agent}/sandboxes`` routes.

    Every call is replay-safe by the contract (create by idempotency key, a
    command by its ``command_id``, a staged copy by its ``copy_id``), so transient
    failures are retried a few times: transport errors, and responses without
    a contract code whose status is 408, 429 or 5xx. Any other 4xx without a
    code (a revoked credential's 401, another Agent's 404) is terminal.
    """

    def __init__(
        self,
        settings: SandboxBrokerSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if type(settings) is not SandboxBrokerSettings:
            raise TypeError("SandboxBrokerClient requires SandboxBrokerSettings.")
        self.settings = settings
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        # Whether connections are kept open between requests, and how many are in flight.
        self._keep_connections = True
        self._in_flight = 0
        # Set once the broker refuses ``provenance`` as an unknown field (a Cloud that
        # predates it): later creates leave it out.
        self._provenance_unsupported = False
        self._base = (
            f"{settings.api_url}/v1/applications/{quote(settings.application_id, safe='')}"
            "/sandboxes"
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> SandboxBrokerClient:
        return cls(SandboxBrokerSettings.from_env(environ))

    def __repr__(self) -> str:
        return (
            f"SandboxBrokerClient(api_url={self.settings.api_url!r}, "
            f"application_id={self.settings.application_id!r})"
        )

    async def aclose(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    async def _close_when_idle(self) -> None:
        """Keep no connection between requests from now on.

        Requests in flight finish, and the last one closes the connections. Later
        ones still work, each on connections it leaves closed. So a client whose
        owner is done with it serves the sessions still using it and leaks nothing.
        """

        self._keep_connections = False
        if not self._in_flight:
            await self.aclose()

    @contextlib.asynccontextmanager
    async def _connection(self) -> AsyncIterator[httpx.AsyncClient]:
        """The HTTP client for one request."""

        self._in_flight += 1
        try:
            yield self._http()
        finally:
            self._in_flight -= 1
            if not self._keep_connections and not self._in_flight:
                await self.aclose()

    async def __aenter__(self) -> SandboxBrokerClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    # Sandboxes ------------------------------------------------------------

    async def list_images(self) -> list[SandboxImage]:
        body, _ = await self._json("GET", f"{self.settings.api_url}/v1/sandbox-images")
        items = body.get("images", body.get("items")) if isinstance(body, Mapping) else body
        if not isinstance(items, list):
            raise SandboxBrokerError("Sandbox broker image list has an unexpected shape.")
        return [self._model(SandboxImage, item) for item in items]

    async def create(
        self,
        *,
        idempotency_key: str,
        image: str,
        egress_mode: SandboxEgressMode | Literal["agent_broker"],
        lease_seconds: int,
        labels: Mapping[str, str] | None = None,
        egress_hosts: Sequence[str] | None = None,
        queue_seconds: int = 0,
        keep_free: int = 0,
        memory_mib: int | None = None,
        git_repositories: Sequence[str] | None = None,
        npm_packages: Sequence[str] | None = None,
        provenance: SandboxProvenance | None = None,
        agent_broker: SandboxAgentBrokerListener | None = None,
    ) -> SandboxRecord:
        """Create a sandbox; ``egress_hosts`` names an ``allowlist`` egress's hosts.

        The request's egress is ``{"mode": "none"}``, ``{"mode": "public_web"}``
        or ``{"mode": "allowlist", "hosts": [...]}`` with the hosts in canonical
        form (see ``validate_egress_hosts``).

        With ``queue_seconds`` (up to ``MAX_QUEUE_SECONDS``), a create over a
        limit waits in Cloud's queue for up to that long instead of being
        refused: the record is ``provisioning`` with ``queued_until`` set, and
        ``queue_position`` says where it stands. Wait for it with
        ``wait_until_ready`` and a timeout of ``queue_seconds`` plus 330.

        With ``keep_free`` (up to ``MAX_KEEP_FREE``), Cloud admits the create only if
        at least that many places stay free beside it under every limit, deciding it
        atomically with every other create; otherwise it raises
        ``SandboxPlacesKeptFreeError`` and nothing is created. It can't be combined with
        ``queue_seconds``. Like ``queue_seconds`` it is part of the request, so a replay
        under the same key needs the same value. A Cloud that predates it refuses the
        create with ``SandboxKeepFreeUnsupportedError``; the client doesn't drop it and
        send the create again, since that would give up the places it keeps.

        ``memory_mib`` is the most memory the sandbox may use in all, in MiB; without it
        Cloud gives its default. ``capacity`` reports the most a create may ask for
        (``max_memory_mib``); over it the create raises ``SandboxMemoryTooLargeError`` and
        nothing is created. It is part of the request too, so a replay under the same
        key needs the same value. A Cloud that predates it refuses the create with
        ``SandboxMemoryUnsupportedError``; the client doesn't drop it and send the
        create again, since the sandbox would have less memory than was asked for.

        ``git_repositories`` asks Cayu Cloud to authenticate the sandbox's git
        fetches of those repositories with the Agent's bound git credential,
        which never enters the sandbox (see ``validate_git_repositories``). Each
        must be covered by one of the Agent's bindings, or the broker refuses the
        create with ``git_repositories_unbound``; an install that doesn't broker
        git credentials refuses it with ``git_credentials_unsupported``.

        ``npm_packages`` does the same for private npm packages the sandbox
        installs (see ``validate_npm_packages``): the token stays in Cloud, which
        adds it to reads of exactly those packages. A package no binding covers is
        refused with ``npm_packages_unbound``, and an install that doesn't broker
        npm packages refuses it with ``npm_packages_unsupported``; a Cloud that
        predates them refuses ``npm`` as an unknown field.

        ``provenance`` names the session and task the sandbox is for; its Release is
        the settings' ``release_id`` unless it names one, so ``SandboxProvenance()``
        names only the Release. Cloud records them on the sandbox, so one left behind
        can be traced. They are part of the request: replaying a create under the
        same key needs the same provenance, so a caller whose key outlives one
        Release (a key derived from a task that may be retried after a redeploy)
        should leave the Release out or pass none. Without ``provenance`` the body is
        the one older Runtimes sent. A Cloud that predates provenance refuses it as
        an unknown field; the create is then sent again without it, and this client
        sends it no more.
        """

        if (
            type(idempotency_key) is not str
            or not 1 <= len(idempotency_key) <= 200
            or not idempotency_key.isprintable()
        ):
            raise ValueError("Sandbox idempotency_key must be 1 to 200 printable characters.")
        if type(image) is not str or not image.strip():
            raise ValueError("Sandbox image must name a catalog entry.")
        egress: dict[str, Any]
        git: dict[str, Any] | None = None
        npm: dict[str, Any] | None = None
        if egress_mode == "agent_broker" or agent_broker is not None:
            # ``agent_broker`` egress sends the Agent's own listener; neither git nor npm is
            # offered with it.
            if (
                egress_mode != "agent_broker"
                or type(agent_broker) is not SandboxAgentBrokerListener
                or egress_hosts is not None
                or git_repositories is not None
                or npm_packages is not None
            ):
                raise ValueError(
                    "Sandbox egress 'agent_broker' takes only its SandboxAgentBrokerListener."
                )
            egress = agent_broker.wire()
        else:
            mode, hosts = validate_egress(egress_mode, egress_hosts)
            egress = {"mode": mode}
            if hosts is not None:
                egress["hosts"] = list(hosts)
            repositories = None
            if git_repositories is not None:
                repositories = validate_git_repositories(git_repositories)
                validate_git_egress(repositories, mode, hosts)
                git = {"repositories": list(repositories)}
            if npm_packages is not None:
                packages = validate_npm_packages(npm_packages)
                validate_npm_egress(packages, mode, hosts, git_repositories=repositories)
                npm = {"packages": list(packages)}
        validate_queue_seconds(queue_seconds)
        validate_keep_free(keep_free, queue_seconds=queue_seconds)
        validate_memory_mib(memory_mib)
        payload: dict[str, Any] = {
            "idempotency_key": idempotency_key,
            "image": image,
            "egress": egress,
            "lease_seconds": validate_lease_seconds(lease_seconds),
            "labels": validate_labels(labels or {}),
        }
        # Left out when 0, so a create that doesn't queue sends the body older Runtimes did
        # and their idempotency keys still match.
        if queue_seconds:
            payload["queue_seconds"] = queue_seconds
        # Likewise left out when 0, so a Cloud that predates it sees the same body.
        if keep_free:
            payload["keep_free"] = keep_free
        # And left out when not given, for the same reasons.
        if memory_mib is not None:
            payload["memory_mib"] = memory_mib
        if git is not None:
            payload["git"] = git
        if npm is not None:
            payload["npm"] = npm
        if provenance is not None and type(provenance) is not SandboxProvenance:
            raise TypeError("Sandbox provenance must be a SandboxProvenance.")
        # Only when asked for, so a create without it sends the body older Runtimes did and
        # a replay of one under a durable key still matches after a redeploy.
        ids = None if provenance is None else self._provenance(provenance)
        if ids is not None and not self._provenance_unsupported:
            payload["provenance"] = ids
        try:
            body, _ = await self._json("POST", self._base, payload=payload)
        except SandboxBrokerRefusedError as error:
            if "keep_free" in payload and _refuses_unknown_field(error, "keep_free"):
                raise SandboxKeepFreeUnsupportedError(
                    str(error), status=error.status, code=error.code, detail=error.detail
                ) from error
            if "memory_mib" in payload and _refuses_unknown_field(error, "memory_mib"):
                raise SandboxMemoryUnsupportedError(
                    str(error), status=error.status, code=error.code, detail=error.detail
                ) from error
            # Cloud names the first unknown field in sorted order, so one that names
            # provenance knows the two above and the create sent again keeps them.
            if "provenance" not in payload or not _refuses_unknown_field(error, "provenance"):
                raise
            # Nothing was created: the broker refused the body before looking at the key.
            self._provenance_unsupported = True
            del payload["provenance"]
            body, _ = await self._json("POST", self._base, payload=payload)
        return self._model(SandboxRecord, body)

    def _provenance(self, given: SandboxProvenance) -> dict[str, str] | None:
        release_id = self.settings.release_id
        if given.release_id is None and release_id is not None:
            given = given.model_copy(update={"release_id": release_id})
        return given.wire()

    async def get(self, sandbox_id: str) -> SandboxRecord:
        body, _ = await self._json("GET", self._sandbox_url(sandbox_id))
        return self._model(SandboxRecord, body)

    async def list_sandboxes(
        self,
        *,
        status: SandboxStatus | None = None,
        limit: int = 50,
        cursor: str | None = None,
        session: str | None = None,
        task: str | None = None,
        labels: Mapping[str, str] | None = None,
        since: datetime | None = None,
    ) -> tuple[list[SandboxRecord], str | None]:
        """One page of the Agent's sandboxes, newest first, and the next page's ``cursor``.

        ``session`` and ``task`` are what a create named as its provenance, ``labels`` must
        all match, and ``since`` is the earliest creation time. Raises when the broker
        didn't apply one of these, as an older Cayu Cloud wouldn't.
        """

        if since is not None and since.tzinfo is None:
            raise ValueError("Sandbox list since must have a time zone.")
        if session == "" or task == "":
            raise ValueError("Sandbox list session and task must not be empty.")
        params: dict[str, str | list[str]] = {"limit": str(limit)}
        if session is not None:
            params["session"] = session
        if task is not None:
            params["task"] = task
        if labels:
            params["label"] = [f"{name}={value}" for name, value in labels.items()]
        if since is not None:
            # In UTC, as the broker echoes it: a repeated hour equals no other zone's time.
            since = since.astimezone(UTC)
            params["since"] = since.isoformat()
        if status is not None:
            params["status"] = status
        if cursor is not None:
            params["cursor"] = cursor
        body, _ = await self._json("GET", self._base, params=params)
        if not isinstance(body, Mapping) or not isinstance(body.get("items"), list):
            raise SandboxBrokerError("Sandbox broker list has an unexpected shape.")
        asked = {"session": session, "task": task, "labels": dict(labels or {}), "since": since}
        _require_filters_applied({k: v for k, v in asked.items() if v}, body.get("filters"))
        next_cursor = body.get("next_cursor")
        return (
            [self._model(SandboxRecord, item) for item in body["items"]],
            next_cursor if type(next_cursor) is str else None,
        )

    async def capacity(self, *, organization: str | None = None) -> SandboxCapacity:
        """Read how many sandboxes the Agent can get now under each limit.

        Read it before a create to learn whether the create would be admitted
        or refused for a limit. A hosting Agent names the ``organization`` it
        would create for; from anyone else the broker refuses that with
        ``on_behalf_of_not_allowed``. Without it the numbers are for the
        caller's own Organization. An answer that doesn't hold together raises
        ``SandboxBrokerError``.
        """

        params: dict[str, str] | None = None
        if organization is not None:
            if (
                type(organization) is not str
                or not 1 <= len(organization) <= _MAX_ORGANIZATION_ID
                or not organization.isprintable()
            ):
                raise ValueError(
                    f"Sandbox capacity organization must be 1 to {_MAX_ORGANIZATION_ID} "
                    "printable characters."
                )
            params = {"organization": organization}
        body, _ = await self._json(
            "GET",
            f"{self._base}/capacity",
            params=params,
            max_bytes=_MAX_CAPACITY_RESPONSE_BYTES,
        )
        capacity: SandboxCapacity = self._model(SandboxCapacity, body)
        if organization is not None and capacity.organization.id != organization:
            raise SandboxBrokerError(
                "Sandbox broker returned capacity for another Organization than the one asked."
            )
        return capacity

    async def queue_position(self, sandbox_id: str) -> SandboxQueuedRequest | None:
        """Where one of the Agent's sandboxes stands in Cloud's queue, from ``capacity``.

        ``None`` when it isn't waiting (any more): admitted, ended, or never queued.
        Raises ``SandboxBrokerError`` when the Cloud doesn't report queue positions, or
        when the sandbox still waits behind more of the Agent's queued creates than Cloud
        lists (100).
        """

        capacity = await self.capacity()
        requests = capacity.queue.requests
        if requests is None:
            raise SandboxBrokerError("This Cayu Cloud doesn't report sandbox queue positions.")
        found = capacity.queued_request(sandbox_id)
        if found is None and len(requests) < capacity.agent.queued:
            # The list is cut short, so a sandbox missing from it may still be waiting.
            record = await self.get(sandbox_id)
            if record.status == "provisioning" and record.queued_until is not None:
                raise SandboxBrokerError(
                    "The sandbox waits behind more of the Agent's queued creates than "
                    "Cayu Cloud lists, so its position is unknown."
                )
        return found

    async def events(self, sandbox_id: str) -> list[dict[str, Any]]:
        body, _ = await self._json("GET", self._sandbox_url(sandbox_id) + "/events")
        items = body.get("items") if isinstance(body, Mapping) else body
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise SandboxBrokerError("Sandbox broker events have an unexpected shape.")
        return items

    async def wait_until_ready(
        self,
        sandbox_id: str,
        *,
        timeout_s: float,
        poll_interval_s: float = _READY_POLL_SECONDS,
    ) -> SandboxRecord:
        """Poll until ``ready``; raise when the sandbox fails, ends, or the timeout passes.

        The first ``_STARTING_POLL_WINDOW_SECONDS`` out of the queue poll every
        ``_STARTING_POLL_SECONDS`` (or ``poll_interval_s`` when shorter); a queued sandbox
        and the rest poll every ``poll_interval_s``.
        Cloud fails a sandbox still provisioning after five minutes, so a
        ``timeout_s`` a little above that always sees a terminal answer.
        """

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        # When the sandbox was first seen out of the queue: its start begins there.
        admitted: float | None = None
        starting_poll_s = min(poll_interval_s, _STARTING_POLL_SECONDS)
        while True:
            record = await self.get(sandbox_id)
            if record.status == "ready":
                return record
            if record.status == "failed":
                failure = record.failure
                raise SandboxAllocationFailedError(
                    "Sandbox allocation failed"
                    + (f": {failure.code}" if failure is not None else "."),
                    code=None if failure is None else failure.code,
                )
            if record.status in {"destroying", "destroyed"}:
                raise SandboxLeaseLostError(
                    f"Sandbox ended before it was ready ({record.destroy_reason or 'unknown'}).",
                    code=record.destroy_reason,
                )
            now = loop.time()
            remaining = deadline - now
            if remaining <= 0:
                raise SandboxBrokerUnavailableError(
                    f"Sandbox was not ready within {timeout_s:g} seconds."
                )
            if admitted is None and record.queued_until is None:
                admitted = now
            starting = admitted is not None and now - admitted < _STARTING_POLL_WINDOW_SECONDS
            await asyncio.sleep(min(starting_poll_s if starting else poll_interval_s, remaining))

    async def renew(self, sandbox_id: str, *, lease_seconds: int) -> SandboxRecord:
        body, _ = await self._json(
            "POST",
            self._sandbox_url(sandbox_id) + "/renew",
            payload={"lease_seconds": validate_lease_seconds(lease_seconds)},
        )
        return self._model(SandboxRecord, body)

    async def _report_pool_event(self, sandbox_id: str, payload: dict[str, Any]) -> None:
        """Retry a transient failure with the same ID within the caller's delivery deadline."""
        # Two attempts and a short backoff fit inside the one-second observation budget
        # when the previous observation has already finished.
        for attempt in range(2):
            try:
                async with asyncio.timeout(0.4):
                    await self._json(
                        "POST",
                        f"{self._sandbox_url(sandbox_id)}/events",
                        payload=payload,
                        max_bytes=8192,
                        retry=False,
                        timeout_s=0.4,
                    )
                return
            except (SandboxBrokerUnavailableError, TimeoutError):
                if attempt:
                    raise
                await asyncio.sleep(0.05)

    async def destroy(self, sandbox_id: str) -> SandboxRecord:
        """Destroy the sandbox. Idempotent; an unknown sandbox raises ``SandboxNotFoundError``."""

        body, _ = await self._json("DELETE", self._sandbox_url(sandbox_id))
        return self._model(SandboxRecord, body)

    # Commands -------------------------------------------------------------

    async def start_command(
        self,
        sandbox_id: str,
        command_id: str,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_seconds: int = 300,
        stdin: str | None = None,
        output_limit_bytes: int = 1024 * 1024,
        interactive: bool = False,
        retry: bool = True,
    ) -> SandboxCommand:
        """Start a command, or return the existing one started under the same id and body.

        With ``retry=False`` exactly one HTTP request is sent, so a caller that
        tracks which dispatches may have reached the broker sees every one.

        An ``interactive`` command keeps stdin open and streams stdout while it
        runs (``write_command_stdin``, ``read_command_stdout``); it takes no
        one-shot ``stdin``, and ``output_limit_bytes`` doesn't apply to it.
        Cancelling it stops its whole process tree.
        """

        validate_command_id(command_id)
        validate_command_shape(argv, env, stdin)
        if type(timeout_seconds) is not int or timeout_seconds < 1:
            raise ValueError("Sandbox command timeout_seconds must be a positive integer.")
        if (
            type(output_limit_bytes) is not int
            or not MIN_COMMAND_OUTPUT_BYTES <= output_limit_bytes <= MAX_COMMAND_OUTPUT_BYTES
        ):
            raise ValueError(
                f"Sandbox command output_limit_bytes must be from {MIN_COMMAND_OUTPUT_BYTES} to "
                f"{MAX_COMMAND_OUTPUT_BYTES}."
            )
        if type(interactive) is not bool:
            raise TypeError("Sandbox command interactive must be a bool.")
        if interactive and stdin is not None:
            raise ValueError("An interactive sandbox command takes its input through its stdin.")
        payload: dict[str, Any] = {
            "command_id": command_id,
            "argv": list(argv),
            "env": dict(env or {}),
            "timeout_seconds": timeout_seconds,
        }
        if interactive:
            payload["interactive"] = True
        else:
            payload.update(stdin=stdin, output_limit_bytes=output_limit_bytes)
        relative_cwd = relative_workspace_path(cwd)
        if relative_cwd is not None:
            payload["cwd"] = relative_cwd
        body, _ = await self._json(
            "POST", self._sandbox_url(sandbox_id) + "/commands", payload=payload, retry=retry
        )
        return self._model(SandboxCommand, body)

    async def get_command(
        self, sandbox_id: str, command_id: str, *, wait_seconds: int = 0
    ) -> SandboxCommand:
        if type(wait_seconds) is not int or not 0 <= wait_seconds <= MAX_WAIT_SECONDS:
            raise ValueError(f"wait_seconds must be from 0 to {MAX_WAIT_SECONDS}.")
        body, _ = await self._json(
            "GET",
            self._command_url(sandbox_id, command_id),
            params={"wait_seconds": str(wait_seconds)},
            timeout_s=self.settings.request_timeout_s + wait_seconds,
        )
        return self._model(SandboxCommand, body)

    async def cancel_command(self, sandbox_id: str, command_id: str) -> SandboxCommand:
        body, _ = await self._json("POST", self._command_url(sandbox_id, command_id) + "/cancel")
        return self._model(SandboxCommand, body)

    async def write_command_stdin(
        self,
        sandbox_id: str,
        command_id: str,
        *,
        offset: int,
        data: bytes = b"",
        eof: bool = False,
    ) -> SandboxStdinWrite:
        """Add ``data`` to an interactive command's stdin at byte ``offset``.

        Replaying a write adds nothing, so a lost answer is recovered by sending
        it again. ``eof`` ends the input.
        """

        if type(offset) is not int or offset < 0:
            raise ValueError("Sandbox stdin offset must be a non-negative integer.")
        if type(data) is not bytes or len(data) > MAX_STDIO_CHUNK_BYTES:
            raise ValueError(f"Sandbox stdin writes carry bytes, at most {MAX_STDIO_CHUNK_BYTES}.")
        if type(eof) is not bool:
            raise TypeError("Sandbox stdin eof must be a bool.")
        body, _ = await self._json(
            "POST",
            self._command_url(sandbox_id, command_id) + "/stdin",
            payload={"offset": offset, "data": base64.b64encode(data).decode("ascii"), "eof": eof},
        )
        written = body.get("offset") if isinstance(body, Mapping) else None
        closed = body.get("closed") if isinstance(body, Mapping) else None
        if type(written) is not int or type(closed) is not bool or written < 0:
            raise SandboxBrokerError("Sandbox broker stdin answer has an unexpected shape.")
        return SandboxStdinWrite(offset=written, closed=closed)

    async def read_command_stdout(
        self,
        sandbox_id: str,
        command_id: str,
        *,
        offset: int,
        wait_seconds: int = 0,
        max_bytes: int = MAX_STDIO_CHUNK_BYTES,
    ) -> SandboxStdoutChunk:
        """Read an interactive command's stdout from byte ``offset``.

        Waits up to ``wait_seconds`` for bytes there. Reading at an offset
        acknowledges every earlier byte; read the same offset again after a lost
        answer.
        """

        if type(offset) is not int or offset < 0:
            raise ValueError("Sandbox stdout offset must be a non-negative integer.")
        if type(wait_seconds) is not int or not 0 <= wait_seconds <= MAX_WAIT_SECONDS:
            raise ValueError(f"wait_seconds must be from 0 to {MAX_WAIT_SECONDS}.")
        if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_STDIO_CHUNK_BYTES:
            raise ValueError(f"max_bytes must be from 1 to {MAX_STDIO_CHUNK_BYTES}.")
        body, _ = await self._json(
            "GET",
            self._command_url(sandbox_id, command_id) + "/stdout",
            params={
                "offset": str(offset),
                "wait_seconds": str(wait_seconds),
                "max_bytes": str(max_bytes),
            },
            timeout_s=self.settings.request_timeout_s + wait_seconds,
        )
        encoded = body.get("data") if isinstance(body, Mapping) else None
        eof = body.get("eof") if isinstance(body, Mapping) else None
        if (
            not isinstance(body, Mapping)
            or body.get("offset") != offset
            or type(encoded) is not str
            or type(eof) is not bool
        ):
            raise SandboxBrokerError("Sandbox broker stdout answer has an unexpected shape.")
        try:
            data = base64.b64decode(encoded, validate=True)
        except ValueError:
            raise SandboxBrokerError(
                "Sandbox broker stdout answer has an unexpected shape."
            ) from None
        if len(data) > max_bytes:
            raise SandboxBrokerError("Sandbox broker stdout answer exceeds max_bytes.")
        return SandboxStdoutChunk(offset=offset, data=data, eof=eof)

    # Staged copies --------------------------------------------------------

    async def start_copy_in(
        self,
        sandbox_id: str,
        copy_id: str,
        *,
        size: int,
        sha256: str,
        path: str | None = None,
    ) -> SandboxCopy:
        """Start a copy in of a tar of ``size`` bytes; the copy carries its upload request."""

        if type(size) is not int or size < 1:
            raise ValueError("Staged copy size must be a positive integer.")
        if type(sha256) is not str or _SHA256.fullmatch(sha256) is None:
            raise ValueError("Staged copy sha256 must be 64 lowercase hex digits.")
        payload: dict[str, Any] = {
            "copy_id": _copy_id(copy_id),
            "direction": "in",
            "bytes": size,
            "sha256": sha256,
        }
        relative = relative_workspace_path(path)
        if relative is not None:
            payload["path"] = relative
        body, _ = await self._json(
            "POST", self._sandbox_url(sandbox_id) + "/copies", payload=payload
        )
        return self._model(SandboxCopy, body)

    async def start_copy_out(
        self,
        sandbox_id: str,
        copy_id: str,
        *,
        paths: Sequence[str] = (),
        excludes: Sequence[str] = (),
    ) -> SandboxCopy:
        """Start a copy out of ``paths`` (default the whole workspace)."""

        if len(paths) > MAX_ARCHIVE_PATHS:
            raise ValueError(f"Staged copies name at most {MAX_ARCHIVE_PATHS} paths.")
        if len(excludes) > MAX_ARCHIVE_EXCLUDES:
            raise ValueError(f"Staged copies exclude at most {MAX_ARCHIVE_EXCLUDES} names.")
        for name in excludes:
            if type(name) is not str or not name or "/" in name:
                raise ValueError("Staged copy excludes must be directory names.")
        payload = {
            "copy_id": _copy_id(copy_id),
            "direction": "out",
            "paths": [relative_workspace_path(path) or "." for path in paths],
            "excludes": list(excludes),
        }
        body, _ = await self._json(
            "POST", self._sandbox_url(sandbox_id) + "/copies", payload=payload
        )
        return self._model(SandboxCopy, body)

    async def commit_copy(
        self, sandbox_id: str, copy_id: str, *, retry: bool = True
    ) -> SandboxCopy:
        """Hand an uploaded copy in to the broker; disable retries to track each attempt."""

        body, _ = await self._json(
            "POST", self._copy_url(sandbox_id, copy_id) + "/commit", retry=retry
        )
        return self._model(SandboxCopy, body)

    async def get_copy(
        self, sandbox_id: str, copy_id: str, *, wait_seconds: int = 0
    ) -> SandboxCopy:
        if type(wait_seconds) is not int or not 0 <= wait_seconds <= MAX_WAIT_SECONDS:
            raise ValueError(f"wait_seconds must be from 0 to {MAX_WAIT_SECONDS}.")
        body, _ = await self._json(
            "GET",
            self._copy_url(sandbox_id, copy_id),
            params={"wait_seconds": str(wait_seconds)},
            timeout_s=self.settings.request_timeout_s + wait_seconds,
        )
        return self._model(SandboxCopy, body)

    async def upload_staged(
        self, transfer: SandboxSignedTransfer, source: BinaryIO, *, size: int
    ) -> None:
        """Send ``size`` bytes of ``source`` with the signed upload request.

        The request carries only the headers the broker signed. A seekable
        source is resent from its start after a transport error.
        """

        if transfer.method != "PUT":
            raise SandboxBrokerError("A staged upload must be a PUT.")
        url = _staged_url(transfer.url)
        start = source.tell() if source.seekable() else None
        attempts = 1 + len(_RETRY_DELAYS_SECONDS) if start is not None else 1
        for attempt in range(attempts):
            if start is not None:
                source.seek(start)
            try:
                async with self._connection() as http:
                    request = http.build_request(
                        "PUT",
                        url,
                        content=_read_chunks(source, size),
                        headers={**transfer.headers, "Content-Length": str(size)},
                        timeout=self.settings.request_timeout_s,
                    )
                    response = await http.send(signed(request))
            except httpx.TransportError as exc:
                failure = type(exc).__name__
            else:
                failure = None
            # Raised outside the handler: the error's context would hold the signed request.
            if failure is not None:
                if attempt + 1 < attempts:
                    await asyncio.sleep(_RETRY_DELAYS_SECONDS[attempt])
                    continue
                raise SandboxBrokerUnavailableError(
                    f"Staged upload failed: {failure}.", outcome_unknown=True
                )
            if response.status_code < 300:
                return
            raise SandboxBrokerError(
                f"Staged upload answered HTTP {response.status_code}.",
                status=response.status_code,
            )

    async def download_staged(
        self, transfer: SandboxSignedTransfer, sink: BinaryIO, *, size: int, sha256: str
    ) -> None:
        """Write the staged object to ``sink``, checking it is ``size`` bytes of ``sha256``.

        A seekable sink is written again from where it stood after a transport error.
        """

        start = _position(sink)
        attempts = 1 + len(_RETRY_DELAYS_SECONDS) if start is not None else 1
        for attempt in range(attempts):
            if start is not None and attempt:
                sink.seek(start)
            try:
                return await self._download_once(transfer, sink, size=size, sha256=sha256)
            except SandboxBrokerUnavailableError:
                if attempt + 1 == attempts:
                    raise
            await asyncio.sleep(_RETRY_DELAYS_SECONDS[attempt])

    async def _download_once(
        self, transfer: SandboxSignedTransfer, sink: BinaryIO, *, size: int, sha256: str
    ) -> None:
        if transfer.method != "GET":
            raise SandboxBrokerError("A staged download must be a GET.")
        digest = hashlib.sha256()
        received = 0
        try:
            async with (
                self._connection() as http,
                contextlib.aclosing(
                    await open_signed(
                        http,
                        _staged_url(transfer.url),
                        headers=transfer.headers,
                        timeout=self.settings.request_timeout_s,
                    )
                ) as response,
            ):
                if response.status_code >= 300:
                    raise SandboxBrokerError(
                        f"Staged download answered HTTP {response.status_code}.",
                        status=response.status_code,
                    )
                async for chunk in response.aiter_bytes():
                    received += len(chunk)
                    if received > size:
                        raise SandboxBrokerError("The staged copy is larger than reported.")
                    digest.update(chunk)
                    sink.write(chunk)
        except httpx.TransportError as exc:
            failure = type(exc).__name__
        else:
            failure = None
        # Raised outside the handler: the error's context would hold the signed request.
        if failure is not None:
            raise SandboxBrokerUnavailableError(f"Staged download failed: {failure}.")
        if received != size or digest.hexdigest() != sha256:
            raise SandboxBrokerError("The staged copy doesn't match its size and digest.")

    async def copy_in(
        self,
        sandbox_id: str,
        source: bytes | BinaryIO,
        *,
        size: int | None = None,
        sha256: str | None = None,
        path: str | None = None,
        copy_id: str | None = None,
        timeout_s: float | None = None,
        _dispatch: _CopyInDispatch | None = None,
        _admit: Callable[[], None] | None = None,
    ) -> SandboxCopy:
        """Upload a tar and extract it under ``/workspace/<path>``; returns the done copy.

        ``source`` is the archive, as bytes or a binary stream read from where it stands. A
        plain or a gzip-compressed tar will do; it is sent as given.
        ``size`` and ``sha256`` are measured when left out, which needs a stream that can
        seek. While four copies are unfinished in the sandbox, the copy waits for a slot.

        A failed copy raises ``SandboxCopyFailedError``. One that failed with
        ``copy_transient`` (nothing is wrong with the archive, for example because the
        sandbox changed broker) is first started again, under an id derived from
        ``copy_id``, until the copy's deadline: ``timeout_s`` from when it was first handed
        in, by default ten minutes plus a second per MiB. That too needs a source that can
        be sent again: bytes, or a stream that can seek.
        """

        dispatch = _CopyInDispatch() if _dispatch is None else _dispatch
        if type(source) is bytes:
            source = io.BytesIO(source)
        elif isinstance(source, (str, bytes, bytearray, memoryview)) or not callable(
            getattr(source, "read", None)
        ):
            raise TypeError("A staged copy's source must be bytes or a binary stream.")
        copy_id = copy_id or f"cayu-{secrets.token_hex(16)}"
        origin = source.tell() if source.seekable() else None
        if size is None or sha256 is None:
            if origin is None:
                raise ValueError(
                    "A staged copy from a stream that can't seek needs its size and sha256."
                )
            try:
                measured_size, measured_sha256 = await run_thread_to_completion(
                    _measured, source, size
                )
            finally:
                source.seek(origin)
            size = measured_size if size is None else size
            sha256 = measured_sha256 if sha256 is None else sha256
        deadline: _CopyDeadline | None = None
        failure: SandboxCopyFailedError | None = None
        attempt = 0
        while True:
            start = partial(
                self.start_copy_in,
                sandbox_id,
                _attempt_copy_id(copy_id, attempt),
                size=size,
                sha256=sha256,
                path=path,
            )
            copy = await self._start_copy(start, dispatch=dispatch, admit=_admit, deadline=deadline)
            uploaded = copy.status == "awaiting_upload"
            if uploaded:
                await self._upload_copy(sandbox_id, copy, source, origin=origin, size=size)
                if failure is not None and deadline is not None and deadline.passed():
                    # Nothing was handed in, so the sandbox runs nothing of this attempt.
                    raise failure
            if deadline is None:
                # It runs from when the copy is first handed in, through any outage after
                # and every attempt.
                deadline = _copy_deadline(size, timeout_s)
            if uploaded:
                copy = await self._commit_uploaded_copy(
                    sandbox_id, copy.copy_id, dispatch, deadline
                )
            dispatch.settled = copy.status not in {"pending", "running", "awaiting_upload"}
            try:
                return await self._finished_copy(
                    sandbox_id, copy, deadline=deadline, _dispatch=dispatch
                )
            except SandboxCopyFailedError as error:
                if origin is None or not await _start_again(error, deadline, attempt):
                    raise
                failure = error
            source.seek(origin)
            attempt += 1

    async def _start_copy(
        self,
        start: Callable[[], Awaitable[SandboxCopy]],
        *,
        dispatch: _CopyInDispatch | None = None,
        admit: Callable[[], None] | None = None,
        deadline: _CopyDeadline | None = None,
    ) -> SandboxCopy:
        """Start one copy, waiting for a slot while the sandbox has no free one.

        A copy started again has its ``deadline`` already, and waits no longer than that.

        ``admit`` runs before each request and raises when the caller may no longer use
        the sandbox. ``dispatch`` records what the request may have set going: a copy in
        whose archive the broker still keeps starts at once, without an upload.
        """

        loop = asyncio.get_running_loop()
        busy_deadline = loop.time() + _BUSY_RETRY_SECONDS
        if deadline is not None:
            busy_deadline = min(busy_deadline, deadline.at)
        delay, longest = _BUSY_RETRY_PAUSES
        dispatch = _CopyInDispatch() if dispatch is None else dispatch
        while True:
            if admit is not None:
                admit()
            dispatch.settled = False
            dispatch.mutation_possible = True
            try:
                copy = await start()
            except (TypeError, ValueError):
                # Invalid arguments were never sent.
                dispatch.mutation_possible = False
                raise
            except SandboxBrokerRefusedError as error:
                # This attempt started nothing, but one before it may have gone unanswered.
                dispatch.mutation_possible = (
                    error.outcome_unknown and error.code not in _COPY_NOT_STARTED_CODES
                )
                if not isinstance(error, SandboxBusyError) or loop.time() >= busy_deadline:
                    raise
            except SandboxBrokerUnavailableError as error:
                dispatch.mutation_possible = error.outcome_unknown
                raise
            else:
                dispatch.mutation_possible = copy.status in {"pending", "running"}
                return copy
            await asyncio.sleep(max(0.0, min(delay, busy_deadline - loop.time())))
            delay = min(delay * 2, longest)

    async def _upload_copy(
        self, sandbox_id: str, copy: SandboxCopy, source: BinaryIO, *, origin: int | None, size: int
    ) -> None:
        if copy.upload is None:
            raise SandboxBrokerError("The broker returned a copy without its upload.")
        try:
            await self.upload_staged(copy.upload, source, size=size)
        except SandboxBrokerError as error:
            if error.status != 403 or origin is None:
                raise
            # The signed URL lapsed while the archive was sent; a read signs a fresh one.
            source.seek(origin)
            fresh = await self.get_copy(sandbox_id, copy.copy_id)
            if fresh.upload is None:
                raise
            await self.upload_staged(fresh.upload, source, size=size)

    async def _commit_uploaded_copy(
        self, sandbox_id: str, copy_id: str, dispatch: _CopyInDispatch, deadline: _CopyDeadline
    ) -> SandboxCopy:
        # A replayed commit returns the copy already handed in, so an outage is
        # retried until the copy's own deadline, not given up after the quick retries.
        outcome_unknown = False
        attempt = 0
        while True:
            # Cancellation while a request is in flight must fence reuse.
            dispatch.mutation_possible = True
            try:
                return await self.commit_copy(sandbox_id, copy_id, retry=False)
            except SandboxBrokerRefusedError:
                # A refusal settles only this attempt, not an earlier lost answer.
                dispatch.settled = not outcome_unknown
                raise
            except SandboxBrokerUnavailableError as error:
                outcome_unknown = outcome_unknown or error.outcome_unknown
                dispatch.mutation_possible = outcome_unknown
                if deadline.passed():
                    raise
            await asyncio.sleep(deadline.pause(attempt))
            attempt += 1

    async def copy_out(
        self,
        sandbox_id: str,
        sink: BinaryIO,
        *,
        max_bytes: int | None = None,
        paths: Sequence[str] = (),
        excludes: Sequence[str] = (),
        copy_id: str | None = None,
        timeout_s: float | None = None,
        _admit: Callable[[], None] | None = None,
    ) -> SandboxCopy:
        """Write a tar of ``paths`` to ``sink``; returns the done copy (with ``missing``).

        A tar over ``max_bytes`` raises ``SandboxArchiveTooLargeError`` with its
        size before anything is downloaded; without ``max_bytes`` only the broker's own
        limit applies (the sandbox's ``staged_copies.max_bytes``).

        It waits for a slot and starts a ``copy_transient`` copy again as ``copy_in`` does,
        until ``timeout_s`` after its first start (by default ten minutes plus a second per
        MiB of the largest tar it may be). Nothing is written to ``sink`` before the copy
        is done, so any sink will do.

        A download that fails is tried again on a fresh URL while the broker keeps the
        finished copy and that time lasts, so the tree isn't copied again. A sink that can't
        seek is written only once: a download that breaks off part-way raises there.

        ``copy_id`` names the copy; one started again has another id. The returned copy's
        ``copy_id`` is the one that finished, to read with ``get_copy``.
        """

        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 1):
            raise ValueError("Staged copy max_bytes must be a positive integer.")
        copy_id = copy_id or f"cayu-{secrets.token_hex(16)}"
        deadline: _CopyDeadline | None = None
        attempt = 0
        while True:
            start = partial(
                self.start_copy_out,
                sandbox_id,
                _attempt_copy_id(copy_id, attempt),
                paths=paths,
                excludes=excludes,
            )
            copy = await self._start_copy(start, admit=_admit, deadline=deadline)
            if deadline is None:
                largest = max_bytes
                if largest is None and timeout_s is None and copy.status in {"pending", "running"}:
                    largest = await self._largest_copy(sandbox_id)
                deadline = _copy_deadline(largest or 0, timeout_s)
            try:
                copy = await self._finished_copy(sandbox_id, copy, deadline=deadline)
                break
            except SandboxCopyFailedError as error:
                if not await _start_again(error, deadline, attempt):
                    raise
            attempt += 1
        if copy.size is None or copy.sha256 is None:
            raise SandboxBrokerError("The broker returned a copy without its size and digest.")
        if max_bytes is not None and copy.size > max_bytes:
            raise SandboxArchiveTooLargeError(
                f"The staged copy is {copy.size} bytes, over {max_bytes}.",
                code="archive_too_large",
                detail={"bytes": copy.size},
            )
        if copy.download is None:
            raise SandboxBrokerError("The staged copy's download is no longer available.")
        start = _position(sink)
        attempt = 0
        while True:
            try:
                # One try at a time, so the deadline is looked at before each.
                await self._download_once(copy.download, sink, size=copy.size, sha256=copy.sha256)
                return copy
            except SandboxBrokerError as error:
                refused = error.status is not None and error.status >= 400
                broken_off = isinstance(error, SandboxBrokerUnavailableError)
                if not refused and not (broken_off and start is not None):
                    raise
                if deadline.passed():
                    raise
                while True:
                    await asyncio.sleep(deadline.pause(attempt))
                    if deadline.passed():
                        raise
                    attempt += 1
                    try:
                        # Each read signs a fresh URL for as long as the broker keeps the object.
                        copy = await self.get_copy(sandbox_id, copy.copy_id)
                        break
                    except SandboxBrokerUnavailableError:
                        # What broke the download can keep the broker from answering too.
                        continue
                kept = copy.expires_at is None or copy.expires_at > datetime.now(UTC)
                if copy.download is None or copy.size is None or copy.sha256 is None or not kept:
                    raise
                if deadline.passed():
                    raise
            if start is not None:
                sink.seek(start)

    async def _largest_copy(self, sandbox_id: str) -> int | None:
        """The largest staged copy the sandbox's record says it takes, when it can be read."""

        try:
            staged = (await self.get(sandbox_id)).staged_copies
        except SandboxBrokerUnavailableError:
            return None
        return None if staged is None else staged.max_bytes

    async def _finished_copy(
        self,
        sandbox_id: str,
        copy: SandboxCopy,
        *,
        deadline: _CopyDeadline,
        _dispatch: _CopyInDispatch | None = None,
    ) -> SandboxCopy:
        attempt = 0
        while copy.status in {"pending", "running"}:
            if deadline.passed():
                raise SandboxBrokerUnavailableError(
                    f"Staged copy {copy.copy_id} did not finish within {deadline.limit:g} seconds."
                )
            try:
                copy = await self.get_copy(sandbox_id, copy.copy_id, wait_seconds=MAX_WAIT_SECONDS)
            except SandboxBrokerUnavailableError:
                # An outage says nothing about the copy, which goes on in Cloud,
                # so polling continues until the copy's own deadline.
                if deadline.passed():
                    raise
                await asyncio.sleep(deadline.pause(attempt))
                attempt += 1
        if _dispatch is not None:
            _dispatch.settled = True
        if copy.status != "done":
            error = copy.error
            code = None if error is None else error.code
            # Cloud's message says where and why the copy failed, in its own words.
            message = "" if error is None else error.message[:_MAX_ERROR_TEXT]
            reason = f" {message}" if message else ""
            if code == "copy_too_large":
                raise SandboxArchiveTooLargeError(
                    f"Staged copy {copy.copy_id} failed: {code}.{reason}",
                    code=code,
                    detail={} if copy.size is None else {"bytes": copy.size},
                )
            raise SandboxCopyFailedError(
                f"Staged copy {copy.copy_id} {copy.status}"
                + (f": {code}." if code else ".")
                + reason,
                copy=copy,
                code=code,
                detail={} if copy.size is None else {"bytes": copy.size},
            )
        return copy

    # Transport ------------------------------------------------------------

    def _sandbox_url(self, sandbox_id: str) -> str:
        if type(sandbox_id) is not str or not sandbox_id or "/" in sandbox_id:
            raise ValueError("Sandbox id must be a nonblank opaque string.")
        return f"{self._base}/{quote(sandbox_id, safe='')}"

    def _command_url(self, sandbox_id: str, command_id: str) -> str:
        validate_command_id(command_id)
        return f"{self._sandbox_url(sandbox_id)}/commands/{quote(command_id, safe='')}"

    def _copy_url(self, sandbox_id: str, copy_id: str) -> str:
        return f"{self._sandbox_url(sandbox_id)}/copies/{quote(_copy_id(copy_id), safe='')}"

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            if self._transport is not None:
                self._client = httpx.AsyncClient(transport=self._transport)
            else:
                self._client = httpx.AsyncClient(
                    verify=ssl.create_default_context(cafile=certifi.where())
                )
        return self._client

    @staticmethod
    def _model(model: type[BaseModel], body: Any) -> Any:
        try:
            return model.model_validate(body)
        except ValidationError:
            raise SandboxBrokerError(
                f"Sandbox broker returned an invalid {model.__name__}."
            ) from None

    async def _json(
        self, method: str, url: str, *, max_bytes: int = _MAX_RESPONSE_BYTES, **kwargs: Any
    ) -> tuple[Any, httpx.Headers]:
        raw, headers = await self._request(method, url, max_bytes=max_bytes, **kwargs)
        try:
            return json.loads(raw), headers
        except ValueError:
            # The status said the request was applied; only its answer was lost.
            raise SandboxBrokerUnavailableError(
                "Sandbox broker returned invalid JSON.", outcome_unknown=True
            ) from None

    async def _request(
        self,
        method: str,
        url: str,
        *,
        max_bytes: int,
        payload: Any = None,
        params: Mapping[str, str | list[str]] | None = None,
        timeout_s: float | None = None,
        retry: bool = True,
    ) -> tuple[bytes, httpx.Headers]:
        """Send one request, retrying a lost or retryable answer unless ``retry`` is false.

        When it gives up, the error's ``outcome_unknown`` covers every attempt.
        """

        request_headers = {
            "Authorization": f"Bearer {self.settings.token}",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        }
        timeout = self.settings.request_timeout_s if timeout_s is None else timeout_s
        delays = _RETRY_DELAYS_SECONDS
        attempts = 1 + len(delays) if retry else 1
        outcome_unknown = False
        loop = asyncio.get_running_loop()
        handover_deadline = loop.time() + _HANDOVER_WAIT_SECONDS
        attempt = 0
        while True:
            try:
                async with (
                    self._connection() as http,
                    http.stream(
                        method,
                        url,
                        json=payload,
                        params=params,
                        headers=request_headers,
                        timeout=timeout,
                    ) as response,
                ):
                    body = bytearray()
                    async for chunk in response.aiter_bytes():
                        if len(body) + len(chunk) > max_bytes:
                            raise SandboxBrokerError(
                                "Sandbox broker response exceeds its byte limit.",
                                status=response.status_code,
                            )
                        body.extend(chunk)
                    status = response.status_code
                    response_headers = response.headers
            except httpx.TransportError as exc:
                # Without a connection nothing was sent; after that the broker may have it.
                outcome_unknown = outcome_unknown or not isinstance(exc, _UNSENT_ERRORS)
                if attempt + 1 < attempts:
                    await asyncio.sleep(delays[attempt])
                    attempt += 1
                    continue
                raise SandboxBrokerUnavailableError(
                    f"Sandbox broker request failed: {type(exc).__name__}.",
                    outcome_unknown=outcome_unknown,
                ) from None
            if status < 400:
                return bytes(body), response_headers
            error = _broker_error(status, bytes(body), response_headers)
            outcome_unknown = error.outcome_unknown = outcome_unknown or error.outcome_unknown
            if isinstance(error, SandboxHandoverError):
                # Nothing was done, so even a call that mustn't be resent blindly may ask
                # again; one that doesn't retry leaves that to its caller.
                remaining = handover_deadline - loop.time()
                if retry and remaining > 0:
                    await asyncio.sleep(min(error.retry_after_s, remaining))
                    continue
                raise error
            if isinstance(error, SandboxBrokerUnavailableError) and attempt + 1 < attempts:
                await asyncio.sleep(delays[attempt])
                attempt += 1
                continue
            raise error


@dataclass(frozen=True)
class _CopyDeadline:
    """When a staged copy must have been handed in and finished, outages included."""

    limit: float
    at: float

    def passed(self) -> bool:
        return asyncio.get_running_loop().time() >= self.at

    def pause(self, attempt: int) -> float:
        """The wait before the next attempt, never past the deadline."""

        delay = (
            _RETRY_DELAYS_SECONDS[attempt]
            if attempt < len(_RETRY_DELAYS_SECONDS)
            else _OUTAGE_RETRY_SECONDS
        )
        return max(0.0, min(delay, self.at - asyncio.get_running_loop().time()))


def _copy_deadline(size: int, timeout_s: float | None) -> _CopyDeadline:
    """``timeout_s`` from now, or by default ten minutes plus a second per MiB."""

    limit = (
        _COPY_TIMEOUT_FLOOR_SECONDS + size / _COPY_BYTES_PER_SECOND
        if timeout_s is None
        else timeout_s
    )
    return _CopyDeadline(limit=limit, at=asyncio.get_running_loop().time() + limit)


async def _start_again(
    error: SandboxCopyFailedError, deadline: _CopyDeadline, attempt: int
) -> bool:
    """Whether a failed copy may be started again, after the pause that comes first."""

    if error.code != "copy_transient" or deadline.passed():
        return False
    await asyncio.sleep(deadline.pause(attempt))
    return not deadline.passed()


def _require_filters_applied(asked: Mapping[str, Any], echoed: object) -> None:
    """The broker echoes the filters it applied; one that ignores them returns everything."""

    applied = dict(echoed) if isinstance(echoed, Mapping) else {}
    if "since" in asked:
        try:
            applied["since"] = datetime.fromisoformat(applied.get("since") or "")
        except (TypeError, ValueError):
            applied["since"] = None
    ignored = [name for name, value in asked.items() if applied.get(name) != value]
    if ignored:
        raise SandboxBrokerError(
            f"This Cayu Cloud didn't filter the sandboxes by {', '.join(ignored)}."
        )


def _attempt_copy_id(copy_id: str, attempt: int) -> str:
    """The id of a copy's ``attempt``: its own, then ones that name it, within the length."""

    if attempt == 0:
        return copy_id
    suffix = f".retry-{attempt}"
    if len(copy_id) + len(suffix) > _MAX_ID_CHARS:
        # Two long ids can share their start, so a cut one carries its digest.
        suffix = f".{hashlib.sha256(copy_id.encode()).hexdigest()[:16]}{suffix}"
    return copy_id[: _MAX_ID_CHARS - len(suffix)] + suffix


def _position(sink: BinaryIO) -> int | None:
    """Where ``sink`` stands, or None for one that can't go back there."""

    seekable = getattr(sink, "seekable", None)
    return sink.tell() if callable(seekable) and seekable() else None


def _measured(source: BinaryIO, size: int | None) -> tuple[int, str]:
    """The size and SHA-256 of ``source`` from where it stands: ``size`` bytes, or to its end."""

    digest = hashlib.sha256()
    measured = 0
    while size is None or measured < size:
        wanted = _STAGED_CHUNK_BYTES if size is None else min(_STAGED_CHUNK_BYTES, size - measured)
        chunk = source.read(wanted)
        if not chunk:
            break
        digest.update(chunk)
        measured += len(chunk)
    return measured, digest.hexdigest()


def _copy_id(copy_id: str) -> str:
    if type(copy_id) is not str or _COMMAND_ID.fullmatch(copy_id) is None:
        raise ValueError("Sandbox copy_id must be 1 to 128 of [A-Za-z0-9._:-].")
    return copy_id


def _staged_url(url: str) -> str:
    """A signed storage URL: HTTPS, or HTTP on a loopback host, with no credentials in it."""

    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or not parts.hostname:
        raise SandboxBrokerError("The broker returned a staged URL that isn't an HTTPS URL.")
    if parts.scheme == "http" and parts.hostname not in _LOCAL_HOSTS:
        raise SandboxBrokerError("The broker returned a staged URL that isn't an HTTPS URL.")
    if parts.username or parts.password:
        raise SandboxBrokerError("The broker returned a staged URL carrying credentials.")
    return url


async def _read_chunks(source: BinaryIO, size: int) -> AsyncIterator[bytes]:
    remaining = size
    while remaining > 0:
        # A cancelled upload leaves no thread reading the caller's stream.
        chunk = await run_thread_to_completion(source.read, min(_STAGED_CHUNK_BYTES, remaining))
        if not chunk:
            raise SandboxBrokerError("The staged archive is shorter than its size.")
        remaining -= len(chunk)
        yield chunk


def _retry_after_seconds(headers: httpx.Headers) -> float:
    """The pause a ``Retry-After`` header names in seconds, bounded; a default without one."""

    low, high = _HANDOVER_RETRY_BOUNDS
    try:
        seconds = float(headers.get("retry-after", str(_HANDOVER_RETRY_SECONDS)))
    except ValueError:
        seconds = _HANDOVER_RETRY_SECONDS
    if seconds != seconds:  # NaN
        seconds = _HANDOVER_RETRY_SECONDS
    return min(max(seconds, low), high)


def _refuses_unknown_field(error: SandboxBrokerRefusedError, field: str) -> bool:
    """Whether the broker refused a create's ``field`` as a field it doesn't know."""

    # The broker contract's Create section names this answer for a field a Cloud predates:
    # 422 ``sandbox_invalid`` with the message "Unknown field: <name>.", nothing stored.
    return (
        error.status == 422
        and error.code == "sandbox_invalid"
        and str(error).endswith(f"Unknown field: {field}.")
    )


def _broker_error(status: int, body: bytes, headers: httpx.Headers) -> SandboxBrokerError:
    code: str | None = None
    message = ""
    detail: dict[str, Any] = {}
    try:
        decoded = json.loads(body) if body else {}
    except ValueError:
        decoded = {}
    error = decoded.get("error") if isinstance(decoded, Mapping) else None
    if isinstance(error, Mapping):
        raw_code = error.get("code")
        code = raw_code if type(raw_code) is str and raw_code in _KNOWN_CODES else None
        raw_message = error.get("message")
        if type(raw_message) is str:
            message = raw_message[:_MAX_ERROR_TEXT]
        raw_detail = error.get("detail")
        if isinstance(raw_detail, Mapping):
            detail = {
                key: value
                for key, value in raw_detail.items()
                if type(key) is str and type(value) in {str, int, bool}
            }
    text = f"Sandbox broker answered HTTP {status}" + (f" {code}" if code else "")
    if message:
        text += f": {message}"
    kwargs: dict[str, Any] = {"status": status, "code": code, "detail": detail}
    if code is None:
        # Authentication, a proxy or the ingress answered: judge by status.
        # 408, 429 and 5xx are retryable; every other 4xx is terminal.
        if status in {408, 429} or status >= 500:
            return SandboxBrokerUnavailableError(text, outcome_unknown=True, **kwargs)
        if status == 404:
            return SandboxNotFoundError(text, **kwargs)
        return SandboxBrokerRefusedError(text, **kwargs)
    if code == "sandbox_handover":
        return SandboxHandoverError(text, retry_after_s=_retry_after_seconds(headers), **kwargs)
    error_type = {
        "sandbox_quota_exceeded": SandboxQuotaExceededError,
        "sandbox_places_kept_free": SandboxPlacesKeptFreeError,
        "sandbox_memory_unsupported": SandboxMemoryTooLargeError,
        "archive_too_large": SandboxArchiveTooLargeError,
        "copy_too_large": SandboxArchiveTooLargeError,
        "sandbox_not_ready": SandboxNotReadyError,
        "sandbox_busy": SandboxBusyError,
    }.get(code, SandboxBrokerRefusedError)
    return error_type(text, **kwargs)
