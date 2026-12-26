"""Immutable project resolution for `cayu cloud deploy`."""

from __future__ import annotations

import functools
import gzip
import hashlib
import io
import json
import os
import posixpath
import re
import shlex
import stat
import subprocess
import tarfile
import tempfile
import tomllib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TypeGuard, cast
from urllib.parse import quote, unquote, urlsplit

import httpx

from cayu._operator_credentials import (
    ENVIRONMENT_AUTH_TARGETS,
    ENVIRONMENT_OPERATOR_AUTH_TARGET,
    OPERATOR_PASSWORD_VARIABLE,
    OPERATOR_USERNAME_VARIABLE,
)
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_schedules import (
    UTC_NAMES,
    check_schedule_expression,
    check_schedule_timezone,
)
from cayu.cli._cloud_session_replacement import (
    CloudApprovalReplacementConsent,
    render_session_replacement,
    session_replacement,
    validate_session_replacement,
)
from cayu.cli._serve_readiness import ServeSetupPlan, plan_serve_setup
from cayu.cli.scaffold_app_database import APP_DATABASE

_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_APPLICATION = re.compile(r"[a-z0-9][a-z0-9-]{6,61}[a-z0-9]\Z")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}\Z")
_CAPABILITY = re.compile(r"[a-z][a-z0-9_.-]{0,127}\Z")
_POLICY_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_PROCESS_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}\Z")
_GITHUB_OWNER = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?\Z")
_GITHUB_REPOSITORY = re.compile(r"[A-Za-z0-9._-]{1,100}\Z")
_SLUG_SEPARATOR = re.compile(r"[^a-z0-9]+")
_SOURCE_BUNDLE_PREFIX = "cayu-cloud://source-bundles/sha256/"
_EXCLUDED_DIRECTORIES = frozenset(
    {
        # Cayu's own local state: the scaffold's uv cache, saved catalogs, eval runs.
        ".cayu",
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".svn",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)
_SAFE_ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})
# Cayu Cloud's limit on one compressed source upload; keep it identical to Cloud.
# docs/cayu-cloud.md#what-a-deploy-uploads states it, the exclusions above and how a folder
# outside Git is read (`_gitignored_folder_files`).
SOURCE_BUNDLE_MAX_BYTES = 250 * 1024 * 1024
# Variables that would point the throwaway repository's Git at another repository's files.
_GIT_LOCATION_VARIABLES = frozenset(
    {"GIT_COMMON_DIR", "GIT_DIR", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_WORK_TREE"}
)
# Cayu Cloud's limit on the schedules one Agent declares; keep it identical to Cloud.
SCHEDULES_LIMIT = 100


def is_application_slug(value: str) -> bool:
    return _APPLICATION.fullmatch(value) is not None


@dataclass(frozen=True)
class CloudProcess:
    command: str
    cpu_millis: int | None = field(default=None, kw_only=True)
    memory_mb: int | None = field(default=None, kw_only=True)


# Cayu Cloud's web readiness probe defaults and bounds; keep them identical to Cloud.
_READY_TIMEOUT_SECONDS = 2
_READY_TIMEOUT_RANGE = (1, 30)
_READY_START_PERIOD_SECONDS = 180
_READY_START_PERIOD_RANGE = (0, 300)


def _is_local_ascii_path(value: object) -> TypeGuard[str]:
    # An absolute path with no host, of at most 1024 printable ASCII characters.
    return (
        type(value) is str
        and 1 <= len(value) <= 1024
        and value.startswith("/")
        and not value.startswith("//")
        and all(33 <= ord(char) <= 126 for char in value)
    )


def _ready_path(value: object) -> str:
    # The probe's urllib refuses spaces, control characters and non-ASCII, so such
    # a path would fail every check and restart the web process in a loop.
    if not _is_local_ascii_path(value):
        raise CloudApiError(
            "manifest_invalid",
            "Runtime web ready_path must be a local absolute HTTP path of printable ASCII "
            "without spaces; percent-encode anything else.",
        )
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or "#" in value:
        raise CloudApiError(
            "manifest_invalid", "Runtime web ready_path must not contain an origin or fragment."
        )
    return value


def _ready_seconds(value: object, *, name: str, bounds: tuple[int, int]) -> int:
    low, high = bounds
    if type(value) is not int or not low <= value <= high:
        raise CloudApiError("manifest_invalid", f"Runtime web {name} must be {low}-{high} seconds.")
    return value


# Cayu Cloud's bounds on a worker's stop grace; keep them identical to Cloud. Omitted, the
# platform waits 30 seconds after SIGTERM.
_WORKER_STOP_GRACE_RANGE = (10, 120)


def _worker_seconds(value: object, *, name: str, bounds: tuple[int, int]) -> int | None:
    """An optional whole number of seconds a worker declares, within Cloud's bounds."""

    low, high = bounds
    if value is not None and (type(value) is not int or not low <= value <= high):
        raise CloudApiError(
            "manifest_invalid",
            f"Runtime worker {name} must be a whole number of seconds from {low} to {high}.",
        )
    return value


def _stop_grace_seconds(value: object) -> int | None:
    return _worker_seconds(value, name="stop_grace_seconds", bounds=_WORKER_STOP_GRACE_RANGE)


# Cayu Cloud's bounds on how long a replaced worker may keep finishing its tasks; keep them
# identical to Cloud. Omitted, a deploy replaces the worker at once.
_WORKER_DRAIN_RANGE = (60, 172_800)


def _drain_seconds(value: object) -> int | None:
    return _worker_seconds(value, name="drain_seconds", bounds=_WORKER_DRAIN_RANGE)


def _worker_flag(value: object, *, name: str) -> bool:
    # Cloud takes only `true`: leaving the key out is the other choice.
    if value is not None and value is not True:
        raise CloudApiError("manifest_invalid", f"Runtime worker {name} must be true, or left out.")
    return value is True


def _runs_until_idle(command: str) -> bool:
    """Whether ``command`` is a `cayu worker` with `--until-idle`, as Cloud recognises it:
    `cayu worker ...` or `python -m cayu worker ...` (any path to either), the flag, or an
    unambiguous prefix of it, before any `--`."""

    from cayu.cli._worker_process_check import cayu_worker_arguments

    try:
        options = cayu_worker_arguments(shlex.split(command))
    except ValueError:
        return False
    if options is None:
        return False
    options = options[: options.index("--")] if "--" in options else options
    return any(
        len(item) > 2 and item.startswith("--") and "--until-idle".startswith(item)
        for item in options
    )


def _worker_until_idle(worker: CloudWorkerProcess) -> None:
    """Cayu Cloud's own rules for the two declarations, so they fail before an upload."""

    _worker_flag(worker.until_idle or None, name="until_idle")
    _worker_flag(worker.woken_only_by_cloud or None, name="woken_only_by_cloud")
    if worker.until_idle and worker.drain_seconds is not None:
        raise CloudApiError(
            "manifest_invalid",
            "A worker that declares until_idle is stopped when a later Release replaces it, so "
            "it can't also declare drain_seconds.",
        )
    if worker.woken_only_by_cloud and not (worker.until_idle or _runs_until_idle(worker.command)):
        raise CloudApiError(
            "manifest_invalid",
            "woken_only_by_cloud applies only to a worker that runs until idle: declare "
            "until_idle = true, or run `cayu worker NAME --until-idle`.",
        )


@dataclass(frozen=True)
class CloudWorkerProcess(CloudProcess):
    # Seconds the platform waits after SIGTERM before it kills the worker; None: Cloud's 30.
    stop_grace_seconds: int | None = None
    # Seconds the worker may keep finishing its tasks after a later Release replaces it, while
    # the new worker takes new ones; None: it is replaced at once.
    drain_seconds: int | None = None
    # The command runs what is due and exits, whatever program it is, so Cloud starts it when
    # there is work; and Cloud stops its run once a later Release serves, and starts that one's.
    until_idle: bool = False
    # All of the worker's work reaches it through what Cloud sees, so it needs no fallback wake.
    woken_only_by_cloud: bool = False


@dataclass(frozen=True)
class CloudWebProcess(CloudProcess):
    port: int
    idle_timeout_seconds: int | None = None
    ready_path: str = "/"
    ready_timeout_seconds: int = _READY_TIMEOUT_SECONDS
    ready_start_period_seconds: int = _READY_START_PERIOD_SECONDS


# Cayu Cloud's limit on a schedule's input, as compact JSON once escaped; keep it identical.
SCHEDULE_INPUT_MAX_BYTES = 4096


def schedule_input_json(value: object) -> str:
    """``value`` as the compact JSON a scheduled run reads from ``CAYU_SCHEDULE_INPUT``.

    Cayu Cloud's own rule: a table, array, string, number or boolean, keys sorted, at most
    ``SCHEDULE_INPUT_MAX_BYTES`` once written as a JSON string (quotes and backslashes take
    two bytes, other non-ASCII characters six).
    """

    not_json = CloudApiError(
        "manifest_invalid",
        "A schedule input must be JSON: a table, array, string, number or boolean.",
    )
    if value is None:
        raise not_json
    try:
        text = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError):
        raise not_json from None
    # Cloud passes it inside the platform's own JSON (a task override), escaped.
    if len(json.dumps(text)) - 2 > SCHEDULE_INPUT_MAX_BYTES:
        raise CloudApiError(
            "manifest_invalid",
            f"A schedule input must be at most {SCHEDULE_INPUT_MAX_BYTES} bytes of compact JSON "
            "once escaped: quotes and backslashes take two bytes, non-ASCII characters six.",
        )
    return text


@dataclass(frozen=True)
class CloudSchedule:
    name: str
    command: str
    expression: str
    cpu_millis: int | None = None
    memory_mb: int | None = None
    # Each run's `CAYU_SCHEDULE_INPUT` (compact JSON); None: the schedule declares none.
    input: object = field(default=None, hash=False)
    # The IANA zone the expression is read in, unless it is a rate(); None: UTC.
    timezone: str | None = None


@dataclass(frozen=True)
class CloudLocalFile:
    """A `[storage] local_files` acknowledgement of a rebuildable file under /data."""

    path: str
    reason: str


_LOCAL_FILES_LIMIT = 50
_STORAGE_TABLE_ERROR = "[storage] must contain only local_files, an array of at most 50 tables."
_LOCAL_FILE_ENTRY_ERROR = (
    "Each [storage] local_files entry needs a path (1-256 characters) "
    "and a reason (1-500 characters)."
)


def _local_files(storage: object) -> tuple[CloudLocalFile, ...]:
    # Mirrors Cayu Cloud's source admission so an invalid acknowledgement fails here instead
    # of as storage_acknowledgement_invalid after upload.
    if storage is None:
        return ()
    if not isinstance(storage, dict) or set(storage) - {"local_files"}:
        raise CloudApiError("manifest_invalid", _STORAGE_TABLE_ERROR)
    local_files = cast("dict[str, object]", storage).get("local_files", [])
    if not isinstance(local_files, list) or len(local_files) > _LOCAL_FILES_LIMIT:
        raise CloudApiError("manifest_invalid", _STORAGE_TABLE_ERROR)
    entries = []
    for item in local_files:
        if not isinstance(item, dict) or set(item) - {"path", "reason"}:
            raise CloudApiError("manifest_invalid", _LOCAL_FILE_ENTRY_ERROR)
        entry = cast("dict[str, object]", item)
        entries.append(_local_file(entry.get("path"), entry.get("reason")))
    return tuple(entries)


def _local_file(path: object, reason: object) -> CloudLocalFile:
    if (
        not isinstance(path, str)
        or not 1 <= len(path.strip()) <= 256
        or not isinstance(reason, str)
        or not 1 <= len(reason.strip()) <= 500
    ):
        raise CloudApiError("manifest_invalid", _LOCAL_FILE_ENTRY_ERROR)
    return CloudLocalFile(path=path.strip(), reason=reason.strip())


_SIGN_IN_MODES = ("cloud", "own")
_PUBLIC_PATHS_LIMIT = 50
_SIGN_IN_MODE_ERROR = (
    '[sign_in] mode must be "cloud" (Cayu Cloud signs people in) or "own" (the Agent\'s own login).'
)
_PUBLIC_PATHS_ERROR = (
    "[sign_in] public_paths must be an array of at most 50 different path prefixes."
)
_PUBLIC_PATHS_MODE_ERROR = (
    '[sign_in] public_paths is allowed only with mode = "cloud"; with mode = "own" '
    "the Agent's own login decides which pages are public."
)


@dataclass(frozen=True)
class CloudSignIn:
    """How people sign in to the Agent's pages; `own` when `[sign_in]` is absent."""

    mode: str = "own"
    public_paths: tuple[str, ...] = ()


_WEBHOOK_PATHS_LIMIT = 20
_WEBHOOK_PATHS_ERROR = (
    f"[webhooks] paths must be an array of 1 to {_WEBHOOK_PATHS_LIMIT} different path prefixes."
)


@dataclass(frozen=True)
class CloudWebhooks:
    """`[webhooks]`: path prefixes Cayu Cloud keeps requests for while the Agent sleeps."""

    paths: tuple[str, ...]


# `[operator_check]`: the one route of the Agent Cayu Cloud calls with its operator login.
OPERATOR_CHECK_METHODS = ("POST", "GET")
OPERATOR_CHECK_DEFAULT_METHOD = "POST"
OPERATOR_CHECK_DEFAULT_TIMEOUT_SECONDS = 30
OPERATOR_CHECK_MAX_TIMEOUT_SECONDS = 45
_OPERATOR_CHECK_ROUTER_PATH_ERROR = (
    "[operator_check] path can't be under \"/.cayu/\", which Cayu Cloud's Agent router serves "
    "itself."
)
_OPERATOR_CHECK_WEBHOOK_ERROR = (
    "[operator_check] path can't be under one of the [webhooks] paths, whose requests Cayu Cloud "
    "keeps while the Agent sleeps and delivers later."
)
_OPERATOR_CHECK_METHOD_ERROR = '[operator_check] method must be "POST" or "GET".'
_OPERATOR_CHECK_TIMEOUT_ERROR = (
    "[operator_check] timeout_seconds must be a whole number of seconds from 1 to "
    f"{OPERATOR_CHECK_MAX_TIMEOUT_SECONDS}."
)


@dataclass(frozen=True)
class CloudOperatorCheck:
    """`[operator_check]`: the Agent's own post-deploy check, which `cayu cloud service check`
    has Cayu Cloud call with the Agent's operator login."""

    path: str
    method: str = OPERATOR_CHECK_DEFAULT_METHOD
    timeout_seconds: int = OPERATOR_CHECK_DEFAULT_TIMEOUT_SECONDS


def _checked_operator_check(path: object, method: object, timeout_seconds: object) -> None:
    decoded = unquote(_same_host_path(path, label="[operator_check] path"))
    if decoded == "/.cayu" or decoded.startswith("/.cayu/"):
        raise CloudApiError("manifest_invalid", _OPERATOR_CHECK_ROUTER_PATH_ERROR)
    if method not in OPERATOR_CHECK_METHODS:
        raise CloudApiError("manifest_invalid", _OPERATOR_CHECK_METHOD_ERROR)
    if (
        type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= OPERATOR_CHECK_MAX_TIMEOUT_SECONDS
    ):
        raise CloudApiError("manifest_invalid", _OPERATOR_CHECK_TIMEOUT_ERROR)


def _as_requested(path: str) -> str:
    # A path as it reaches Cayu Cloud's Agent router: percent-decoded, without the `.` segments
    # a client removes before it sends a path. Cloud matches webhook prefixes in this form.
    segments = unquote(path).split("/")
    kept = [segment for segment in segments[:-1] if segment != "."]
    return "/".join([*kept, "" if segments[-1] == "." else segments[-1]])


def _under_prefix(path: str, prefixes: tuple[str, ...]) -> bool:
    """Whether Cloud's router would match ``path`` to one of ``prefixes``, as it matches
    `[webhooks] paths`: one ending in `/` covers everything under it, any other that path and
    everything below it."""

    requested = _as_requested(path)
    for prefix in map(_as_requested, prefixes):
        if prefix.endswith("/"):
            if requested.startswith(prefix):
                return True
        elif requested == prefix or requested.startswith(prefix + "/"):
            return True
    return False


def _operator_check(table: dict[str, object] | None) -> CloudOperatorCheck | None:
    if table is None:
        return None
    path = table.get("path")
    method = table.get("method", OPERATOR_CHECK_DEFAULT_METHOD)
    timeout_seconds = table.get("timeout_seconds", OPERATOR_CHECK_DEFAULT_TIMEOUT_SECONDS)
    _checked_operator_check(path, method, timeout_seconds)
    return CloudOperatorCheck(
        path=cast("str", path),
        method=cast("str", method),
        timeout_seconds=cast("int", timeout_seconds),
    )


# The command `cayu new --with app-database` projects migrate their own tables with.
APP_DATABASE_MIGRATE = "alembic upgrade head"
_DATABASE_MIGRATE_ERROR = (
    "[database] migrate must be the command that migrates the application's own tables, "
    'such as "alembic upgrade head": a non-blank string of at most 2048 characters.'
)


@dataclass(frozen=True)
class CloudDatabase:
    """`[database]`: the command Cayu Cloud runs on deploy to migrate the application's tables."""

    migrate: str


def _migrate_command(value: object) -> str:
    if type(value) is not str or not value.strip() or len(value) > 2048 or "\x00" in value:
        raise CloudApiError("manifest_invalid", _DATABASE_MIGRATE_ERROR)
    return value


def _database(table: dict[str, object] | None) -> CloudDatabase | None:
    return None if table is None else CloudDatabase(migrate=_migrate_command(table.get("migrate")))


def _same_host_path(value: object, *, label: str) -> str:
    # Cloud redirects to `home` and matches `public_paths` against request paths, so
    # each must stay on the Agent's host and mean the same path to every parser.
    if (
        not _is_local_ascii_path(value)
        or "?" in value
        or "#" in value
        or "\\" in unquote(value)
        or ".." in unquote(value).split("/")
    ):
        raise CloudApiError(
            "manifest_invalid",
            f'{label} must be a path on the Agent\'s own host that starts with "/": at most '
            "1024 printable ASCII characters, with no scheme, host, query, fragment, "
            '".." segment, space or backslash.',
        )
    return value


def _home(value: object) -> str | None:
    if value is None:
        return None
    return _same_host_path(value, label="cayu-cloud.toml home")


def _sign_in(table: dict[str, object] | None) -> CloudSignIn:
    if table is None:
        return CloudSignIn()
    return _checked_sign_in(table.get("mode"), table.get("public_paths"))


def _checked_sign_in(mode: object, public_paths: object) -> CloudSignIn:
    if mode not in _SIGN_IN_MODES:
        raise CloudApiError("manifest_invalid", _SIGN_IN_MODE_ERROR)
    if public_paths is None:
        return CloudSignIn(mode=cast("str", mode))
    if mode != "cloud":
        raise CloudApiError("manifest_invalid", _PUBLIC_PATHS_MODE_ERROR)
    if not isinstance(public_paths, list) or len(public_paths) > _PUBLIC_PATHS_LIMIT:
        raise CloudApiError("manifest_invalid", _PUBLIC_PATHS_ERROR)
    paths = tuple(
        _same_host_path(item, label="Each [sign_in] public_paths entry") for item in public_paths
    )
    if len(set(paths)) != len(paths):
        raise CloudApiError("manifest_invalid", _PUBLIC_PATHS_ERROR)
    return CloudSignIn(mode="cloud", public_paths=paths)


def _webhook_paths(paths: object) -> tuple[str, ...]:
    if not isinstance(paths, list | tuple) or not 1 <= len(paths) <= _WEBHOOK_PATHS_LIMIT:
        raise CloudApiError("manifest_invalid", _WEBHOOK_PATHS_ERROR)
    checked = tuple(_same_host_path(item, label="Each [webhooks] paths entry") for item in paths)
    if len(set(checked)) != len(checked):
        raise CloudApiError("manifest_invalid", _WEBHOOK_PATHS_ERROR)
    return checked


def _webhooks(table: dict[str, object] | None) -> CloudWebhooks | None:
    return None if table is None else CloudWebhooks(paths=_webhook_paths(table.get("paths")))


def _process_resources(payload: dict[str, object]) -> dict[str, int]:
    resources = {}
    for name, minimum, maximum in (("cpu_millis", 100, 16_000), ("memory_mb", 128, 131_072)):
        value = payload.get(name)
        if value is not None:
            if type(value) is not int or not minimum <= value <= maximum:
                raise CloudApiError("manifest_invalid", f"Runtime process {name} is invalid.")
            resources[name] = value
    return resources


@dataclass(frozen=True)
class CloudProjectManifest:
    application: str
    name: str
    version: str
    entrypoint: str
    capabilities: tuple[str, ...]
    cpu_millis: int
    memory_mb: int
    timeout_seconds: int
    environment: str
    compatibility: str
    policy_version: str
    web: CloudWebProcess | None = None
    worker: CloudWorkerProcess | None = None
    schedules: tuple[CloudSchedule, ...] = ()
    runtime_environment: dict[str, str] | None = None
    local_files: tuple[CloudLocalFile, ...] = ()
    home: str | None = None
    sign_in: CloudSignIn = CloudSignIn()
    database: CloudDatabase | None = None
    webhooks: CloudWebhooks | None = None
    operator_check: CloudOperatorCheck | None = None
    session_replacement: tuple[CloudApprovalReplacementConsent, ...] | None = None

    @classmethod
    def load(cls, path: Path) -> CloudProjectManifest:
        try:
            content = path.read_text()
        except OSError as exc:
            raise CloudApiError(
                "manifest_unavailable",
                f"Could not read Cayu Cloud manifest: {path}",
            ) from exc
        return cls.loads(content)

    @classmethod
    def loads(cls, content: str) -> CloudProjectManifest:
        try:
            payload = tomllib.loads(content)
        except tomllib.TOMLDecodeError as exc:
            raise CloudApiError("manifest_invalid", f"Invalid Cayu Cloud TOML: {exc}") from exc
        allowed = {
            "application",
            "capabilities",
            "compatibility",
            "cpu_millis",
            "entrypoint",
            "env",
            "environment",
            "memory_mb",
            "name",
            "policy_version",
            "schema_version",
            "timeout_seconds",
            "version",
            "web",
            "worker",
            "schedules",
            "storage",
            "home",
            "sign_in",
            "database",
            "webhooks",
            "operator_check",
            "session_replacement",
        }
        schema_version = payload.get("schema_version")
        if (
            set(payload) - allowed
            or type(schema_version) is not int
            or schema_version not in {1, 2}
        ):
            raise CloudApiError(
                "manifest_invalid",
                "cayu-cloud.toml must use schema_version 1 or 2 and supported fields only.",
            )
        if schema_version == 1 and any(
            key in payload for key in ("env", "schedules", "web", "worker")
        ):
            raise CloudApiError(
                "manifest_invalid",
                "Application processes require cayu-cloud.toml schema_version 2.",
            )
        if schema_version == 1 and any(key in payload for key in ("home", "sign_in")):
            raise CloudApiError(
                "manifest_invalid",
                "home and [sign_in] require cayu-cloud.toml schema_version 2.",
            )
        if schema_version == 1 and "database" in payload:
            raise CloudApiError(
                "manifest_invalid",
                "[database] requires cayu-cloud.toml schema_version 2.",
            )
        if schema_version == 1 and "webhooks" in payload:
            raise CloudApiError(
                "manifest_invalid",
                "[webhooks] requires cayu-cloud.toml schema_version 2.",
            )
        if schema_version == 1 and "operator_check" in payload:
            raise CloudApiError(
                "manifest_invalid",
                "[operator_check] requires cayu-cloud.toml schema_version 2.",
            )
        if schema_version == 1 and "session_replacement" in payload:
            raise CloudApiError(
                "manifest_invalid",
                "[session_replacement] requires cayu-cloud.toml schema_version 2.",
            )
        application = payload.get("application")
        if type(application) is not str:
            raise CloudApiError(
                "manifest_invalid",
                "cayu-cloud.toml application must be a string.",
            )
        try:
            web = payload.get("web")
            worker = payload.get("worker")
            schedules = payload.get("schedules", [])
            runtime_environment = payload.get("env", {})
            sign_in = payload.get("sign_in")
            if sign_in is not None and not isinstance(sign_in, dict):
                raise TypeError("sign_in must be a table")
            database = payload.get("database")
            if database is not None and not isinstance(database, dict):
                raise TypeError("database must be a table")
            webhooks = payload.get("webhooks")
            if webhooks is not None and not isinstance(webhooks, dict):
                raise TypeError("webhooks must be a table")
            operator_check = payload.get("operator_check")
            if operator_check is not None and not isinstance(operator_check, dict):
                raise TypeError("operator_check must be a table")
            if web is not None and not isinstance(web, dict):
                raise TypeError("web must be a table")
            if worker is not None and not isinstance(worker, dict):
                raise TypeError("worker must be a table")
            # Required, but may be empty: an Agent that calls no model declares nothing. A
            # missing field is refused, so a file that forgot it isn't read as declaring none.
            if not isinstance(payload["capabilities"], list):
                raise TypeError("capabilities must be an array")
            if not isinstance(schedules, list) or not all(
                isinstance(item, dict) for item in schedules
            ):
                raise TypeError("schedules must be an array of tables")
            if not isinstance(runtime_environment, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in runtime_environment.items()
            ):
                raise TypeError("env must be a string table")
            schedule_tables = [item for item in schedules if isinstance(item, dict)]
            for table_name, table, model in (
                ("web", web, CloudWebProcess),
                ("worker", worker, CloudWorkerProcess),
                ("sign_in", sign_in, CloudSignIn),
                ("database", database, CloudDatabase),
                ("webhooks", webhooks, CloudWebhooks),
                ("operator_check", operator_check, CloudOperatorCheck),
                *(
                    (
                        f'schedule "{item["name"]}"'
                        if type(item.get("name")) is str and item["name"]
                        else f"schedules[{index}]",
                        item,
                        CloudSchedule,
                    )
                    for index, item in enumerate(schedule_tables)
                ),
            ):
                if table is not None:
                    unknown = set(table) - {item.name for item in fields(model)}
                    if unknown:
                        raise CloudApiError(
                            "manifest_invalid",
                            f"{table_name} contains unsupported fields: {', '.join(sorted(unknown))}.",
                        )
            manifest = cls(
                application=application,
                name=str(payload["name"]),
                version=str(payload["version"]),
                entrypoint=str(payload["entrypoint"]),
                capabilities=tuple(payload["capabilities"]),
                cpu_millis=payload["cpu_millis"],
                memory_mb=payload["memory_mb"],
                timeout_seconds=payload["timeout_seconds"],
                environment=str(payload["environment"]),
                compatibility=str(payload["compatibility"]),
                policy_version=str(payload["policy_version"]),
                web=(
                    None
                    if web is None
                    else CloudWebProcess(
                        command=str(web["command"]),
                        **_process_resources(web),
                        port=web["port"],
                        ready_path=_ready_path(web.get("ready_path", "/")),
                        ready_timeout_seconds=_ready_seconds(
                            web.get("ready_timeout_seconds", _READY_TIMEOUT_SECONDS),
                            name="ready_timeout_seconds",
                            bounds=_READY_TIMEOUT_RANGE,
                        ),
                        ready_start_period_seconds=_ready_seconds(
                            web.get("ready_start_period_seconds", _READY_START_PERIOD_SECONDS),
                            name="ready_start_period_seconds",
                            bounds=_READY_START_PERIOD_RANGE,
                        ),
                        idle_timeout_seconds=(
                            None
                            if web.get("idle_timeout_seconds") is None
                            else web["idle_timeout_seconds"]
                        ),
                    )
                ),
                worker=(
                    None
                    if worker is None
                    else CloudWorkerProcess(
                        command=str(worker["command"]),
                        **_process_resources(worker),
                        stop_grace_seconds=_stop_grace_seconds(worker.get("stop_grace_seconds")),
                        drain_seconds=_drain_seconds(worker.get("drain_seconds")),
                        until_idle=_worker_flag(worker.get("until_idle"), name="until_idle"),
                        woken_only_by_cloud=_worker_flag(
                            worker.get("woken_only_by_cloud"), name="woken_only_by_cloud"
                        ),
                    )
                ),
                schedules=tuple(
                    CloudSchedule(
                        name=str(item["name"]),
                        command=str(item["command"]),
                        expression=str(item["expression"]),
                        **_process_resources(item),
                        input=item.get("input"),
                        timezone=item.get("timezone"),
                    )
                    for item in schedules
                ),
                runtime_environment=dict(runtime_environment),
                local_files=_local_files(payload.get("storage")),
                home=_home(payload.get("home")),
                sign_in=_sign_in(sign_in),
                database=_database(database),
                webhooks=_webhooks(webhooks),
                operator_check=_operator_check(operator_check),
                session_replacement=(
                    session_replacement(payload["session_replacement"])
                    if "session_replacement" in payload
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CloudApiError(
                "manifest_invalid",
                "cayu-cloud.toml is missing a required field or contains the wrong type.",
            ) from exc
        manifest.validate()
        return manifest

    def validate(self) -> None:
        validate_session_replacement(self.session_replacement)
        if not is_application_slug(self.application):
            raise CloudApiError(
                "manifest_invalid",
                "Manifest application slug must be 8-63 lowercase letters, numbers, "
                "or interior hyphens.",
            )
        if not self.name or len(self.name) > 128:
            raise CloudApiError("manifest_invalid", "Manifest application name is invalid.")
        if _VERSION.fullmatch(self.version) is None:
            raise CloudApiError("manifest_invalid", "Manifest version is invalid.")
        if not self.entrypoint or len(self.entrypoint) > 512 or "\x00" in self.entrypoint:
            raise CloudApiError("manifest_invalid", "Manifest entrypoint is invalid.")
        if (
            len(self.capabilities) > 128
            or len(set(self.capabilities)) != len(self.capabilities)
            or not all(
                isinstance(capability, str) and _CAPABILITY.fullmatch(capability)
                for capability in self.capabilities
            )
        ):
            raise CloudApiError("manifest_invalid", "Manifest capabilities are invalid.")
        if type(self.cpu_millis) is not int or not 100 <= self.cpu_millis <= 16_000:
            raise CloudApiError("manifest_invalid", "Manifest cpu_millis is invalid.")
        if type(self.memory_mb) is not int or not 128 <= self.memory_mb <= 131_072:
            raise CloudApiError("manifest_invalid", "Manifest memory_mb is invalid.")
        if type(self.timeout_seconds) is not int or not 1 <= self.timeout_seconds <= 86_400:
            raise CloudApiError("manifest_invalid", "Manifest timeout_seconds is invalid.")
        if not self.environment or len(self.environment) > 128:
            raise CloudApiError("manifest_invalid", "Manifest environment is invalid.")
        if not self.compatibility or len(self.compatibility) > 256:
            raise CloudApiError("manifest_invalid", "Manifest compatibility is invalid.")
        if _POLICY_VERSION.fullmatch(self.policy_version) is None:
            raise CloudApiError("manifest_invalid", "Manifest policy_version is invalid.")
        for process in (self.web, self.worker):
            if process is not None:
                _process_resources(
                    {"cpu_millis": process.cpu_millis, "memory_mb": process.memory_mb}
                )
            if process is not None and (
                not process.command or len(process.command) > 2048 or "\x00" in process.command
            ):
                raise CloudApiError("manifest_invalid", "Runtime process command is invalid.")
        if self.web is not None and (
            type(self.web.port) is not int or not 1 <= self.web.port <= 65_535
        ):
            raise CloudApiError("manifest_invalid", "Runtime web port is invalid.")
        if self.worker is not None:
            _stop_grace_seconds(self.worker.stop_grace_seconds)
            _drain_seconds(self.worker.drain_seconds)
            _worker_until_idle(self.worker)
        if self.web is not None:
            _ready_path(self.web.ready_path)
            _ready_seconds(
                self.web.ready_timeout_seconds,
                name="ready_timeout_seconds",
                bounds=_READY_TIMEOUT_RANGE,
            )
            _ready_seconds(
                self.web.ready_start_period_seconds,
                name="ready_start_period_seconds",
                bounds=_READY_START_PERIOD_RANGE,
            )
        if (
            self.web is not None
            and self.web.idle_timeout_seconds is not None
            and (
                type(self.web.idle_timeout_seconds) is not int
                or not 60 <= self.web.idle_timeout_seconds <= 86_400
            )
        ):
            raise CloudApiError(
                "manifest_invalid",
                "Runtime web idle_timeout_seconds must be an integer from 60 to 86400. It sets "
                "how long the web process stays idle before it sleeps and can't turn sleep off; "
                "run work that must keep going without requests in [worker].",
            )
        if len(self.schedules) > SCHEDULES_LIMIT:
            raise CloudApiError(
                "manifest_invalid", f"A manifest declares at most {SCHEDULES_LIMIT} schedules."
            )
        for schedule in self.schedules:
            _process_resources({"cpu_millis": schedule.cpu_millis, "memory_mb": schedule.memory_mb})
            if (
                _PROCESS_NAME.fullmatch(schedule.name) is None
                or not schedule.command
                or len(schedule.command) > 2048
                or not schedule.expression
                or len(schedule.expression) > 256
            ):
                raise CloudApiError("manifest_invalid", "Runtime schedule is invalid.")
            # Cloud's own rules, so a deploy isn't uploaded only to be refused for them.
            check_schedule_expression(schedule.expression)
            if schedule.timezone is not None:
                check_schedule_timezone(
                    schedule.timezone, expression=schedule.expression, name=schedule.name
                )
            if schedule.input is not None:
                schedule_input_json(schedule.input)
        if len(set(item.name for item in self.schedules)) != len(self.schedules):
            raise CloudApiError("manifest_invalid", "Runtime schedule names must be unique.")
        if len(self.local_files) > _LOCAL_FILES_LIMIT:
            raise CloudApiError("manifest_invalid", _STORAGE_TABLE_ERROR)
        for entry in self.local_files:
            _local_file(entry.path, entry.reason)
        _home(self.home)
        _checked_sign_in(self.sign_in.mode, list(self.sign_in.public_paths) or None)
        if self.database is not None:
            _migrate_command(self.database.migrate)
        if self.webhooks is not None:
            _webhook_paths(self.webhooks.paths)
        if self.operator_check is not None:
            _checked_operator_check(
                self.operator_check.path,
                self.operator_check.method,
                self.operator_check.timeout_seconds,
            )
            if self.webhooks is not None and _under_prefix(
                self.operator_check.path, self.webhooks.paths
            ):
                raise CloudApiError("manifest_invalid", _OPERATOR_CHECK_WEBHOOK_ERROR)

    def deployment_payload(self, *, repository: str, revision: str) -> dict[str, object]:
        return {
            "version": f"{self.version}+{revision[:12]}",
            "manifest": {
                "schema_version": 1,
                "source": {"repository": repository, "revision": revision},
                "entrypoint": self.entrypoint,
                "capabilities": list(self.capabilities),
                "resources": {
                    "cpu_millis": self.cpu_millis,
                    "memory_mb": self.memory_mb,
                },
                "runtime": self.runtime_payload(),
                "timeout_seconds": self.timeout_seconds,
                "environment": self.environment,
                "compatibility": self.compatibility,
                # Sent only when declared, so a Cloud that predates it accepts other Agents.
                **(
                    {}
                    if self.database is None
                    else {"database": {"migrate": self.database.migrate}}
                ),
            },
            "policy_version": self.policy_version,
        }

    def runtime_payload(self) -> dict[str, object] | None:
        if self.web is None and self.worker is None and not self.schedules:
            return None
        return {
            "environment": dict(sorted((self.runtime_environment or {}).items())),
            "schedules": [
                {
                    "command": item.command,
                    "expression": item.expression,
                    "name": item.name,
                    **_process_resources(
                        {"cpu_millis": item.cpu_millis, "memory_mb": item.memory_mb}
                    ),
                    # Omitted without one, so the manifest (and its digest) stays as before.
                    **({} if item.input is None else {"input": item.input}),
                    # Omitted for UTC, Cloud's default, so a Cloud that predates time zones
                    # takes every manifest that doesn't need one.
                    **(
                        {}
                        if item.timezone is None or item.timezone in UTC_NAMES
                        else {"timezone": item.timezone}
                    ),
                }
                for item in self.schedules
            ],
            "web": (
                None
                if self.web is None
                else {
                    "command": self.web.command,
                    "port": self.web.port,
                    **_process_resources(
                        {"cpu_millis": self.web.cpu_millis, "memory_mb": self.web.memory_mb}
                    ),
                    # Defaults are omitted so older Cloud builds accept the payload.
                    **({} if self.web.ready_path == "/" else {"ready_path": self.web.ready_path}),
                    **(
                        {}
                        if self.web.ready_timeout_seconds == _READY_TIMEOUT_SECONDS
                        else {"ready_timeout_seconds": self.web.ready_timeout_seconds}
                    ),
                    **(
                        {}
                        if self.web.ready_start_period_seconds == _READY_START_PERIOD_SECONDS
                        else {"ready_start_period_seconds": self.web.ready_start_period_seconds}
                    ),
                    **(
                        {}
                        if self.web.idle_timeout_seconds is None
                        else {"idle_timeout_seconds": self.web.idle_timeout_seconds}
                    ),
                }
            ),
            "worker": (
                None
                if self.worker is None
                else {
                    "command": self.worker.command,
                    **_process_resources(
                        {"cpu_millis": self.worker.cpu_millis, "memory_mb": self.worker.memory_mb}
                    ),
                    # Omitted without one, so the manifest (and its digest) stays as before.
                    **(
                        {}
                        if self.worker.stop_grace_seconds is None
                        else {"stop_grace_seconds": self.worker.stop_grace_seconds}
                    ),
                    **(
                        {}
                        if self.worker.drain_seconds is None
                        else {"drain_seconds": self.worker.drain_seconds}
                    ),
                    **({"until_idle": True} if self.worker.until_idle else {}),
                    **({"woken_only_by_cloud": True} if self.worker.woken_only_by_cloud else {}),
                }
            ),
        }


@dataclass(frozen=True)
class ResolvedCloudProject:
    root: Path | None
    manifest_path: Path
    manifest: CloudProjectManifest
    repository: str
    revision: str
    bundle: bytes | None = None
    content_digest: str | None = None
    # Where the bundle came from in git, read with it (`read_git_source`); None outside a git
    # checkout, for a remote source, or when it wasn't asked for.
    git_source: dict[str, object] | None = None


@dataclass(frozen=True)
class UploadedFile:
    """One file of a source bundle as Git would hash it: a regular file or a symbolic link,
    and the id of a blob with its exact content (or link target) by object format."""

    symlink: bool
    blob_ids: dict[str, str]


def _blob_ids(data: bytes) -> dict[str, str]:
    header = b"blob %d\0" % len(data)
    return {name: hashlib.new(name, header + data).hexdigest() for name in ("sha1", "sha256")}


@dataclass(frozen=True)
class InitializedCloudProject:
    application: str
    manifest_path: Path
    name: str
    runtime: str
    serve: dict[str, object] | None = None
    command: str | None = None
    sign_in: str = "cloud"
    worker_command: str | None = None
    notes: tuple[str, ...] = ()
    database_migrate: str | None = None
    # The schedules the manifest declares, by name: kept by --force and given with --schedule.
    schedules: tuple[str, ...] = ()
    # What --force carried over from the replaced manifest (`home`, `[env]`, `[[schedules]]`,
    # ...), and the fields of it that init generates which it replaced with other values.
    kept: tuple[str, ...] = ()
    replaced: tuple[str, ...] = ()


# What init never writes, so --force carries it over from the manifest it replaces, in the
# order it is written back. `[session_replacement]` is carried over on its own.
_KEPT_TOP_LEVEL = ("home",)
_KEPT_TABLES = ("env", "storage", "webhooks", "operator_check", "schedules")
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def _toml_key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else _toml_value(key)


def _toml_value(value: object) -> str:
    """``value`` as a one-line TOML value; TypeError for one TOML can't hold (or a date)."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        # repr() writes inf, -inf and nan as TOML spells them.
        return repr(value)
    if isinstance(value, str):
        # JSON's escapes are TOML's, apart from DEL, which TOML wants escaped too.
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        return (
            "{ "
            + ", ".join(
                f"{_toml_key(str(key))} = {_toml_value(item)}" for key, item in value.items()
            )
            + " }"
        )
    raise TypeError(f"{type(value).__name__} can't be written back")


def _toml_table(header: str, table: object) -> str:
    if not isinstance(table, dict):
        raise TypeError("not a table")
    return f"\n{header}\n" + "".join(
        f"{_toml_key(str(key))} = {_toml_value(value)}\n" for key, value in table.items()
    )


def _render_kept(kept: dict[str, object]) -> str:
    """The tables --force carries over, written back so they read exactly as before."""

    parts: list[str] = []
    for key in _KEPT_TABLES:
        # `schedules = []` declares none, and none written back reads the same.
        if key not in kept or kept[key] == []:
            continue
        value = kept[key]
        label = "[[schedules]]" if key == "schedules" else f"[{key}]"
        try:
            if key == "schedules":
                if not isinstance(value, list):
                    raise TypeError("not an array of tables")
                rendered = "".join(_toml_table("[[schedules]]", item) for item in value)
            else:
                rendered = _toml_table(f"[{key}]", value)
            unchanged = tomllib.loads(rendered).get(key) == value
        except (TypeError, ValueError, tomllib.TOMLDecodeError):
            unchanged = False
        if not unchanged:
            raise CloudApiError(
                "manifest_invalid",
                f"cayu-cloud.toml's {label} holds a value `cayu cloud init --force` can't write "
                "back as it is (such as a date or time), so it would be lost. Move it out of the "
                "manifest, or edit cayu-cloud.toml by hand instead.",
            )
        parts.append(rendered)
    return "".join(parts)


def _kept_from(existing: dict[str, object]) -> dict[str, object]:
    kept = {key: existing[key] for key in (*_KEPT_TOP_LEVEL, *_KEPT_TABLES) if key in existing}
    if "schedules" in kept and not (
        isinstance(kept["schedules"], list)
        and all(isinstance(item, dict) for item in kept["schedules"])
    ):
        raise CloudApiError(
            "manifest_invalid",
            "cayu-cloud.toml's schedules must be an array of tables ([[schedules]]) for "
            "`cayu cloud init --force` to keep them.",
        )
    for key in _KEPT_TABLES:
        if key != "schedules" and key in kept and not isinstance(kept[key], dict):
            raise CloudApiError(
                "manifest_invalid",
                f"cayu-cloud.toml's {key} must be a table ([{key}]) for "
                "`cayu cloud init --force` to keep it.",
            )
    return kept


def _replaced_fields(existing: dict[str, object], generated: dict[str, object]) -> tuple[str, ...]:
    """The fields of the old manifest that init generates and now writes differently."""

    replaced: list[str] = []
    for key, old in existing.items():
        if key in (*_KEPT_TOP_LEVEL, *_KEPT_TABLES, "session_replacement"):
            continue
        new = generated.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            before, after = cast("dict[str, object]", old), cast("dict[str, object]", new)
            replaced.extend(
                f"{key}.{field}" for field, value in before.items() if after.get(field) != value
            )
        elif old != new:
            replaced.append(key)
    return tuple(replaced)


def schedule_option(value: str) -> CloudSchedule:
    """One `cayu cloud init --schedule NAME=EXPRESSION=COMMAND`, checked as the manifest is."""

    name, separator, rest = value.partition("=")
    if rest.lstrip().startswith(("TZ=", "CRON_TZ=")):
        # Its own `=` would otherwise end the expression at `TZ`.
        raise CloudApiError(
            "invalid_input",
            "--schedule takes no TZ= or CRON_TZ= in its expression; use --schedule-timezone.",
        )
    expression, separator_two, command = rest.partition("=")
    if not (
        separator and separator_two and name.strip() and expression.strip() and command.strip()
    ):
        raise CloudApiError(
            "invalid_input",
            "--schedule takes NAME=EXPRESSION=COMMAND, for example "
            "'digest=0 8 * * *=python -m agent digest'.",
        )
    return CloudSchedule(name=name.strip(), command=command.strip(), expression=expression.strip())


def initialize_project(
    path: Path,
    *,
    force: bool = False,
    schedules: tuple[CloudSchedule, ...] = (),
    schedule_timezone: str | None = None,
) -> InitializedCloudProject:
    """Create a small deployment descriptor from conventional Python project metadata.

    ``schedules`` are written as `[[schedules]]`, each in ``schedule_timezone`` when one is
    given. With ``force``, what init never generates (`home`, `[env]`, `[storage]`,
    `[webhooks]`, `[operator_check]`, `[[schedules]]` and `[session_replacement]`) is kept from
    the manifest it replaces; a schedule given again by name replaces the kept one.
    """

    root = path.expanduser().resolve()
    pyproject_path = root / "pyproject.toml"
    manifest_path = root / "cayu-cloud.toml"
    if not root.is_dir() or not pyproject_path.is_file():
        raise CloudApiError(
            "project_unavailable",
            f"Cayu Cloud init requires a Python project with pyproject.toml: {root}",
        )
    if manifest_path.exists() and not force:
        raise CloudApiError(
            "manifest_exists",
            "cayu-cloud.toml already exists; pass --force to replace it.",
        )
    preserved_consent = None
    existing: dict[str, object] = {}
    kept: dict[str, object] = {}
    carried: list[str] = []
    if manifest_path.exists():
        # Force regenerates the descriptor, but cannot silently erase standing consent or
        # the tables written by hand that init never generates.
        try:
            existing = tomllib.loads(manifest_path.read_text())
        except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
            raise CloudApiError(
                "manifest_invalid",
                "Cannot read existing cayu-cloud.toml to keep what init doesn't generate "
                "([[schedules]], [env], session replacement consent and the rest); repair the "
                "file or explicitly remove it before running init again.",
            ) from exc
        if "session_replacement" in existing:
            preserved_consent = session_replacement(existing["session_replacement"])
        kept = _kept_from(existing)
        carried = _kept_labels(kept)
        if preserved_consent is not None:
            carried.append("[session_replacement]")
    given = {item.name for item in schedules}
    if len(given) != len(schedules):
        raise CloudApiError("invalid_input", "Each --schedule needs a name of its own.")
    if schedule_timezone is not None and not schedules:
        raise CloudApiError("invalid_input", "--schedule-timezone applies to --schedule.")
    if schedules:
        kept_schedules = cast("list[dict[str, object]]", kept.get("schedules", []))
        kept["schedules"] = [
            *(item for item in kept_schedules if item.get("name") not in given),
            *(
                {
                    "name": item.name,
                    "expression": item.expression,
                    "command": item.command,
                    **({} if schedule_timezone is None else {"timezone": schedule_timezone}),
                }
                for item in schedules
            ),
        ]
    try:
        payload = tomllib.loads(pyproject_path.read_text())
        project = payload["project"]
        raw_name = project["name"]
    except (KeyError, OSError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise CloudApiError(
            "project_invalid",
            "pyproject.toml must contain a valid [project] name.",
        ) from exc
    if not isinstance(project, dict) or not isinstance(raw_name, str):
        raise CloudApiError(
            "project_invalid",
            "pyproject.toml must contain a valid [project] name.",
        )
    application = _application_slug(raw_name)
    name = " ".join(part.capitalize() for part in re.split(r"[-_.]+", raw_name) if part)
    raw_version = project.get("version", "0.1.0")
    version = raw_version if isinstance(raw_version, str) else "0.1.0"
    tool = payload.get("tool", {})
    cayu = tool.get("cayu", {}) if isinstance(tool, dict) else {}
    cayu = cayu if isinstance(cayu, dict) else {}
    workers = cayu.get("workers", {})
    worker_names = [str(name) for name in workers] if isinstance(workers, dict) else []
    scripts = project.get("scripts", {})
    serve_setup: ServeSetupPlan | None = None
    writes_auth_module = False
    web_command: str | None = None
    worker_command: str | None = None
    notes: list[str] = []
    if "serve" in cayu or isinstance(cayu.get("factory"), str):
        web_command = "cayu serve --deployment-kind cloud --host 0.0.0.0 --port 8000"
        serve_setup = _plan_init_serve_setup(pyproject_path)
        writes_auth_module = _auth_module_needs_writing(root, serve_setup)
    if worker_names:
        # Without a worker process, the runs a web process queues for a declared
        # worker are never executed. Cloud runs one worker table per Agent.
        from cayu.cli._python_source import (
            SourceRecursionError,
            source_recursion_message,
        )
        from cayu.cli._worker_process_check import until_idle_fit

        target = workers[worker_names[0]]
        factory = cayu.get("factory")
        # Cloud starts a worker run until idle only when work is due, so an idle Agent
        # costs nothing; any other worker runs all the time.
        try:
            fit = (
                until_idle_fit(root, factory if isinstance(factory, str) else None, target)
                if isinstance(target, str)
                else "unsupported"
            )
        except (RecursionError, SourceRecursionError) as exc:
            bad = exc.path if isinstance(exc, SourceRecursionError) else str(target)
            raise CloudApiError(
                "source_invalid",
                source_recursion_message(bad, command="cayu cloud init"),
            ) from exc
        until_idle = fit == "fits"
        worker_command = shlex.join(
            ("cayu", "worker", worker_names[0], *(("--until-idle",) if until_idle else ()))
        )
        if web_command is not None:
            notes.append(
                f"Added [worker] with `{worker_command}` next to [web], so the Agent runs "
                "its declared worker."
            )
        if until_idle:
            notes.append(
                "Cayu Cloud starts the worker only when its work is due and stops it once "
                "nothing is left, so the Agent costs nothing while idle."
            )
        elif fit == "creates-own-tasks":
            notes.append(
                f"Cayu Cloud keeps `{worker_names[0]}` running all the time: its entrypoint "
                "creates tasks itself when it runs, and Cloud starts a worker run until "
                "idle only when a task is already due, so work no task was created for "
                "would wait. Have a runtime hook built in the app factory create them "
                "from after_session_interrupted, as PauseTimers in `cayu guide long-running` "
                "does, and run init again to write --until-idle."
            )
        elif fit == "unread-follow-ups":
            notes.append(
                f"Cayu Cloud keeps `{worker_names[0]}` running all the time: its task "
                "handler creates tasks, and init can't read their type or the worker's "
                "query to tell whether this worker claims them. If it does, add "
                "--until-idle to the [worker] command yourself."
            )
        elif fit == "unknown":
            notes.append(
                f"Cayu Cloud keeps `{worker_names[0]}` running all the time: init can't "
                "tell whether its entrypoint supports --until-idle, since it isn't a "
                "function defined in the project's source. If it returns "
                "run_task_worker_until_idle's result when worker_until_idle_requested() "
                "is true, add --until-idle to the [worker] command yourself."
            )
        else:
            notes.append(
                f"Cayu Cloud keeps `{worker_names[0]}` running all the time: its entrypoint "
                "doesn't return run_task_worker_until_idle's result when "
                "worker_until_idle_requested() is true. Make it do so and run init again "
                "to write --until-idle, so Cloud starts it only when work is due."
            )
        if len(worker_names) > 1:
            left_out = ", ".join(f"`{name}`" for name in worker_names[1:])
            notes.append(
                "Cayu Cloud runs one worker process per Agent, so [worker] runs "
                f"`{worker_names[0]}`, the first declared worker, and leaves out {left_out}. "
                "Combine them into one worker entrypoint, or run the ones that work on a "
                "timetable as [[schedules]]."
            )
    elif web_command is not None:
        notes.append(
            "Cayu Cloud lets the web process sleep when it has been idle and wakes it on the "
            "next request, so work it starts stops while it sleeps. Declare work that must "
            "keep going without requests, such as polling or task workers, in "
            "[tool.cayu.workers]; init then writes it as [worker], with --until-idle when "
            "its entrypoint supports it, so Cloud starts it only when its work is due."
        )
    elif isinstance(scripts, dict) and len(scripts) == 1:
        worker_command = str(next(iter(scripts)))
    elif web_command is None:
        worker_command = "python -m " + application.replace("-", "_")
    runtime = "web" if web_command is not None else "worker"
    command = web_command if web_command is not None else worker_command
    assert command is not None
    sign_in = "cloud" if serve_setup is None else _init_sign_in_mode(serve_setup)
    scaffold = cayu.get("scaffold", {})
    capabilities = scaffold.get("capabilities") if isinstance(scaffold, dict) else None
    database_migrate = (
        APP_DATABASE_MIGRATE
        if isinstance(capabilities, list) and APP_DATABASE in capabilities
        else None
    )
    home = cast("str | None", kept.get("home"))
    serve = cayu.get("serve")
    if home is None and web_command is not None and isinstance(serve, dict) and serve.get("ui"):
        # `cayu serve` serves the project's web app at / ([tool.cayu.serve] ui), so opening
        # the Agent from Cloud lands on it rather than on the Developer dashboard.
        home = "/"
        notes.append(
            'Set home = "/", the web app `cayu serve` serves from [tool.cayu.serve] ui, so '
            "opening the Agent from Cayu Cloud lands on it."
        )
    content = _render_initial_manifest(
        application=application,
        name=name or application,
        version=version,
        web_command=web_command,
        worker_command=worker_command,
        sign_in=sign_in,
        database_migrate=database_migrate,
        home=home,
    )
    replaced = _replaced_fields(existing, tomllib.loads(content)) if existing else ()
    content += _render_kept(kept)
    if preserved_consent is not None:
        content += render_session_replacement(preserved_consent)
    try:
        manifest = CloudProjectManifest.loads(content)
    except CloudApiError as exc:
        if not kept and not schedules:
            raise
        written = [*carried, *(["--schedule"] if schedules else [])]
        raise CloudApiError(
            exc.category,
            f"{exc} (in the manifest init would write, with {', '.join(written)})",
        ) from exc
    if writes_auth_module:
        assert serve_setup is not None and serve_setup.auth_module is not None
        module_path = root / serve_setup.auth_module.path
        try:
            # Exclusive creation: never replace a file that appeared since planning.
            with module_path.open("x", encoding="utf-8") as module_file:
                module_file.write(serve_setup.auth_module.content)
        except OSError as exc:
            raise CloudApiError(
                "project_unavailable",
                f"Could not create {module_path} for `cayu serve`.",
            ) from exc
    if serve_setup is not None and serve_setup.updated_text is not None:
        try:
            pyproject_path.write_text(serve_setup.updated_text)
        except OSError as exc:
            raise CloudApiError(
                "project_unavailable",
                f"Could not update {pyproject_path} for `cayu serve`.",
            ) from exc
    try:
        manifest_path.write_text(content)
    except OSError as exc:
        raise CloudApiError(
            "manifest_unavailable",
            f"Could not write Cayu Cloud manifest: {manifest_path}",
        ) from exc
    return InitializedCloudProject(
        application=application,
        manifest_path=manifest_path,
        name=name or application,
        runtime=runtime,
        serve=None
        if serve_setup is None
        else _serve_setup_report(serve_setup, created_auth_module=writes_auth_module),
        command=command,
        sign_in=sign_in,
        worker_command=worker_command,
        notes=tuple(notes),
        database_migrate=database_migrate,
        schedules=tuple(item.name for item in manifest.schedules),
        kept=tuple(carried),
        replaced=replaced,
    )


def _kept_labels(kept: dict[str, object]) -> list[str]:
    return [
        key if key in _KEPT_TOP_LEVEL else "[[schedules]]" if key == "schedules" else f"[{key}]"
        for key in (*_KEPT_TOP_LEVEL, *_KEPT_TABLES)
        if key in kept
    ]


def _init_sign_in_mode(setup: ServeSetupPlan) -> str:
    """`cloud` only when `cayu serve` uses a ready-made target, which accepts Cloud's identity.

    A `service_factory` project owns its product and Developer dashboard access,
    and any other auth target (including the generated `server_auth.py`) does not
    read the sign-in proxy's identity, so those keep their own sign-in.
    """

    target = setup.auth_target if setup.auth.status == "missing" else setup.auth.target
    return "cloud" if target in ENVIRONMENT_AUTH_TARGETS else "own"


def _plan_init_serve_setup(pyproject_path: Path) -> ServeSetupPlan:
    """Make sure the `cayu serve` web process init writes can start on Cloud."""

    root = pyproject_path.parent
    setup = plan_serve_setup(
        pyproject_path.read_text(), root=root, uploaded=deploy_upload_includes(root)
    )
    if setup.manual_edits:
        edits = "\n".join(f"- {edit}" for edit in setup.manual_edits)
        raise CloudApiError(
            "serve_setup_required",
            "cayu cloud init writes a `cayu serve` web process, which needs the "
            "`server` extra of cayu and an authentication target to start outside "
            f"--dev. It could not safely edit {pyproject_path}; make these edits, "
            f"run `uv lock`, and rerun `cayu cloud init`:\n{edits}",
        )
    return setup


def _auth_module_needs_writing(root: Path, setup: ServeSetupPlan) -> bool:
    """Whether init must create the auth module; refuse if another file holds its name."""

    module = setup.auth_module
    if module is None:
        return False
    path = root / module.path
    package = root / module.path.removesuffix(".py")
    if not path.exists() and not path.is_symlink() and not package.exists():
        return True
    try:
        identical = (
            not path.is_symlink()
            and path.is_file()
            and not package.exists()
            and path.read_text(encoding="utf-8") == module.content
        )
    except (OSError, UnicodeError):
        identical = False
    if identical:
        return False
    raise CloudApiError(
        "serve_setup_required",
        "cayu cloud init writes a `cayu serve` web process, which needs an "
        f"authentication target to start outside --dev. It would create {module.path} "
        f"for auth = {json.dumps(module.target)} because "
        f"{setup.environment_auth_unavailable}, but {path if path.exists() else package} "
        "already exists and init never replaces it. Either set [tool.cayu.serve].auth "
        "to your own auth dependency, or make these edits, run `uv lock`, and set auth = "
        f"{json.dumps(ENVIRONMENT_OPERATOR_AUTH_TARGET)}:\n"
        + "\n".join(f"- {edit}" for edit in setup.environment_auth_upgrade),
    )


def _serve_setup_report(setup: ServeSetupPlan, *, created_auth_module: bool) -> dict[str, object]:
    extra_added = setup.server_extra.status == "missing_extra"
    auth_added = setup.auth.status == "missing"
    module = setup.auth_module
    report: dict[str, object] = {
        "server_extra": {
            "status": "added" if extra_added else "present",
            "requirement": setup.server_extra.replacement
            if extra_added
            else setup.server_extra.requirement,
        },
        "auth": {
            "status": "added"
            if auth_added
            else "service_factory"
            if setup.auth.status == "service_factory"
            else "kept",
            "target": setup.auth_target if auth_added else setup.auth.target,
        },
        "pyproject_changes": list(setup.changes),
        "next_steps": ["uv lock"] if extra_added else [],
    }
    if module is not None:
        report["auth_module"] = {
            "path": module.path,
            "status": "created" if created_auth_module else "present",
        }
    notes: list[str] = []
    if extra_added:
        notes.append(
            "Added the server extra to the cayu dependency. Run `uv lock` and commit "
            "pyproject.toml and uv.lock; Cayu Cloud installs from uv.lock."
        )
    if auth_added and module is not None:
        notes.append(
            f"Set [tool.cayu.serve].auth to {module.target}, defined in {module.path}, "
            "which builds BasicAuth from "
            f"{OPERATOR_USERNAME_VARIABLE} and {OPERATOR_PASSWORD_VARIABLE} and works on "
            f"every release, because {setup.environment_auth_unavailable}. Commit "
            f"{module.path}. Cayu Cloud provides both variables to "
            "each Agent; read them with `cayu cloud service credentials --application APP`. "
            "Run `cayu serve --dev` locally without them."
        )
    elif auth_added:
        notes.append(
            f"Set [tool.cayu.serve].auth to {ENVIRONMENT_OPERATOR_AUTH_TARGET}. Cayu "
            f"Cloud provides {OPERATOR_USERNAME_VARIABLE} and {OPERATOR_PASSWORD_VARIABLE} "
            "to each Agent; read them with `cayu cloud service credentials "
            "--application APP`. Run `cayu serve --dev` locally without them."
        )
    elif (
        setup.auth.target == ENVIRONMENT_OPERATOR_AUTH_TARGET
        and setup.environment_auth_unavailable is not None
    ):
        notes.append(
            f"[tool.cayu.serve].auth names {ENVIRONMENT_OPERATOR_AUTH_TARGET}, but "
            f"{setup.environment_auth_unavailable}, so `cayu serve` would not start. "
            + " ".join(setup.environment_auth_upgrade)
            + " Then run `uv lock`."
        )
    elif setup.auth.target in ENVIRONMENT_AUTH_TARGETS:
        notes.append(
            f"[tool.cayu.serve].auth already reads {OPERATOR_USERNAME_VARIABLE} and "
            f"{OPERATOR_PASSWORD_VARIABLE}, which Cayu Cloud provides to each Agent; read "
            "them with `cayu cloud service credentials --application APP`."
        )
    elif setup.auth.status == "configured":
        notes.append(
            f"Left the existing [tool.cayu.serve].auth target {setup.auth.target} "
            f"unchanged. Cayu Cloud's {OPERATOR_USERNAME_VARIABLE} and "
            f"{OPERATOR_PASSWORD_VARIABLE} are unused unless that target reads them."
        )
    else:
        notes.append(
            "The project's service_factory owns product and Developer dashboard access; "
            "[tool.cayu.serve].auth does not apply."
        )
    report["notes"] = notes
    return report


def _application_slug(value: str) -> str:
    slug = _SLUG_SEPARATOR.sub("-", value.strip().lower()).strip("-")[:63].rstrip("-")
    if not is_application_slug(slug):
        example = f"{slug}-agent" if slug else "my-agent"
        suggestion = f', for example "{example}"' if is_application_slug(example) else ""
        raise CloudApiError(
            "project_invalid",
            "Cayu Cloud names the Agent after [project].name in pyproject.toml, "
            f"{json.dumps(value)}, which gives the application slug {json.dumps(slug)}. "
            "A slug is 8 to 63 characters: lowercase letters, digits and interior "
            "hyphens (other characters become hyphens). Rename the project in "
            f"pyproject.toml so it gives such a slug{suggestion}, then run `uv lock` so "
            "uv.lock names the new project too, and run `cayu cloud init` again.",
        )
    return slug


def _render_initial_manifest(
    *,
    application: str,
    name: str,
    version: str,
    web_command: str | None,
    worker_command: str | None,
    sign_in: str,
    database_migrate: str | None,
    home: str | None = None,
) -> str:
    entrypoint = web_command if web_command is not None else worker_command
    values = [
        "schema_version = 2",
        f"application = {json.dumps(application)}",
        f"name = {json.dumps(name)}",
        f"version = {json.dumps(version)}",
        f"entrypoint = {json.dumps(entrypoint)}",
        'capabilities = ["model.generate"]',
        "cpu_millis = 1000",
        "memory_mb = 2048",
        "timeout_seconds = 900",
        'environment = "python"',
        'compatibility = "cayu>=0.1,<1"',
        'policy_version = "cayu-egress-v1"',
        # Kept by --force, else / for a project whose `cayu serve` serves its web app there.
        *(() if home is None else (f"home = {_toml_value(home)}",)),
        "",
    ]
    if web_command is not None:
        values.extend(("[web]", f"command = {json.dumps(web_command)}", "port = 8000", ""))
    if worker_command is not None:
        values.extend(("[worker]", f"command = {json.dumps(worker_command)}", ""))
    # A worker has no pages, so Cloud sign-in costs it nothing.
    values.extend(("[sign_in]", f"mode = {json.dumps(sign_in)}", ""))
    if database_migrate is not None:
        values.extend(("[database]", f"migrate = {json.dumps(database_migrate)}", ""))
    return "\n".join(values)


def resolve_project(
    source: str,
    *,
    manifest_path: Path | None,
    revision: str | None,
    git_provenance: bool = False,
    files: tuple[Path, ...] | None = None,
) -> ResolvedCloudProject:
    """The deployment source. A local directory is archived into its bundle; with
    ``git_provenance``, where that bundle came from in git is read with it, from the files the
    bundle holds, and carried as ``git_source``. ``files`` names the directory's files to
    pack, by path relative to it, instead of the ones Git lists there."""

    candidate = Path(source).expanduser()
    if candidate.exists():
        project_root = candidate.resolve()
        if not project_root.is_dir():
            raise CloudApiError(
                "source_invalid",
                "Local deployment source must be a directory.",
            )
        if revision is not None:
            raise CloudApiError(
                "source_invalid",
                "--revision is only valid for a remote repository source.",
            )
        selected_manifest = manifest_path or Path("cayu-cloud.toml")
        if not selected_manifest.is_absolute():
            selected_manifest = project_root / selected_manifest
        selected_manifest = selected_manifest.resolve()
        try:
            selected_manifest.relative_to(project_root)
        except ValueError as exc:
            raise CloudApiError(
                "manifest_invalid",
                "Local manifest must be inside the project directory.",
            ) from exc
        manifest = CloudProjectManifest.load(selected_manifest)
        relative_manifest = selected_manifest.relative_to(project_root)
        _validate_source_manifest_path(manifest, relative_manifest)
        bundle, uploaded = _archive_project(
            project_root, required_file=selected_manifest, files=files
        )
        git_source = None
        if git_provenance:
            from cayu.cli._cloud_git_source import read_git_source

            git_source = read_git_source(project_root, uploaded)
        if relative_manifest != _ROOT_MANIFEST:
            _validate_root_settings(_uploaded_root_manifest(bundle), relative_manifest)
        content_digest = "sha256:" + hashlib.sha256(bundle).hexdigest()
        digest = content_digest.removeprefix("sha256:")
        return ResolvedCloudProject(
            root=project_root,
            manifest_path=selected_manifest,
            manifest=manifest,
            repository=_SOURCE_BUNDLE_PREFIX + digest,
            revision=digest[:40],
            bundle=bundle,
            content_digest=content_digest,
            git_source=git_source,
        )
    repository = _canonical_github_repository(source)
    if revision is None or _COMMIT.fullmatch(revision) is None:
        raise CloudApiError(
            "source_revision_required",
            "Repository deployment requires an exact 40-character --revision.",
        )
    selected_manifest = manifest_path or Path("cayu-cloud.toml")
    if (
        selected_manifest.is_absolute()
        or not selected_manifest.parts
        or ".." in selected_manifest.parts
    ):
        raise CloudApiError(
            "manifest_invalid",
            "Repository manifest must be a relative path inside the exact source commit.",
        )
    manifest = CloudProjectManifest.loads(
        _github_file(repository, revision=revision, path=selected_manifest.as_posix())
    )
    _validate_source_manifest_path(manifest, selected_manifest)
    if selected_manifest != _ROOT_MANIFEST:
        root_manifest = _optional_github_file(
            repository, revision=revision, path=_ROOT_MANIFEST.as_posix()
        )
        _validate_root_settings(root_manifest, selected_manifest)
    return ResolvedCloudProject(
        root=None,
        manifest_path=selected_manifest,
        manifest=manifest,
        repository=repository,
        revision=revision,
    )


@dataclass(frozen=True)
class RepositoryDeploySource:
    """A GitHub repository Cayu Cloud builds the Agent from, through one of the Organization's
    connections: Cloud resolves the ref, reads the manifest and keeps the source, so nothing of
    the repository is read on this machine."""

    # The canonical https://github.com/OWNER/NAME URL.
    repository: str
    # A branch, tag or commit Cloud resolves once (its default branch when neither this nor
    # `revision` is given), or an exact 40-character commit.
    ref: str | None
    revision: str | None
    connection: str | None
    manifest_path: str

    @property
    def full_name(self) -> str:
        return self.repository.removeprefix("https://github.com/")

    def request_payload(self) -> dict[str, object]:
        """What Cloud reads: the repository, the ref or commit, the manifest and connection."""

        return {
            "repository": self.full_name,
            "manifest_path": self.manifest_path,
            **({} if self.connection is None else {"connection": self.connection}),
            **({} if self.ref is None else {"ref": self.ref}),
            **({} if self.revision is None else {"revision": self.revision}),
        }


@dataclass(frozen=True)
class RepositoryPreview:
    """The manifest Cloud read from the repository before the deploy (`POST
    /v1/repositories/manifest`): the Agent it deploys and the commit the deploy pins, so the
    Release is built from exactly what was read."""

    source: RepositoryDeploySource
    application: str
    name: str
    version: str
    # The commit the ref named, and the branch or tag read (null for a pinned commit).
    revision: str
    ref: str | None
    connection: str

    def deploy_payload(self) -> dict[str, object]:
        """The `deployments/repository` request for the commit and connection read, with the
        ref asked for, which Cloud records as the commit's label."""

        return {
            "repository": self.source.full_name,
            "manifest_path": self.source.manifest_path,
            "connection": self.connection,
            "revision": self.revision,
            **({} if self.source.ref is None else {"ref": self.source.ref}),
        }


def repository_deploy_source(
    source: str,
    *,
    ref: str | None,
    revision: str | None,
    connection: str | None,
    manifest_path: Path | None,
) -> RepositoryDeploySource | None:
    """The repository `cayu cloud deploy SOURCE` builds from, or None for a local directory or
    a source that names no GitHub repository (which `resolve_project` refuses)."""

    if Path(source).expanduser().exists():
        if ref is not None or connection is not None:
            raise CloudApiError(
                "source_invalid",
                "--ref and --connection are only valid for a repository source.",
            )
        return None
    shorthand = source.split("/")
    if (
        len(shorthand) == 2
        and _GITHUB_OWNER.fullmatch(shorthand[0]) is not None
        and _GITHUB_REPOSITORY.fullmatch(shorthand[1]) is not None
    ):
        source = f"https://github.com/{source}"
    elif not source.startswith(("https://github.com/", "git@github.com:")):
        return None
    repository = _canonical_github_repository(source)
    if ref is not None and revision is not None:
        raise CloudApiError("source_invalid", "Give --ref or --revision, not both.")
    if revision is not None and _COMMIT.fullmatch(revision) is None:
        raise CloudApiError(
            "source_revision_invalid",
            "--revision is an exact 40-character commit; give a branch or tag with --ref.",
        )
    selected = manifest_path or _ROOT_MANIFEST
    if selected.is_absolute() or any(part in {".", ".."} for part in selected.parts):
        raise CloudApiError(
            "manifest_invalid",
            "--manifest-path is a relative path inside the repository, such as "
            "agents/desk/cayu-cloud.toml.",
        )
    return RepositoryDeploySource(
        repository=repository,
        ref=ref,
        revision=revision,
        connection=connection,
        manifest_path=selected.as_posix(),
    )


def check_project_manifest(path: Path) -> ResolvedCloudProject:
    """Read ``path``'s cayu-cloud.toml exactly as `cayu cloud deploy` reads a local source.

    The same loader and the same checks, Cloud's schedule rules included, and the same source
    bundle, built here and never uploaded: no login, no network. A refusal is the
    `CloudApiError` the deploy would raise before it uploads anything.
    """

    root = path.expanduser().resolve()
    if not root.is_dir():
        raise CloudApiError("source_invalid", f"Not a project directory: {root}")
    if not (root / _ROOT_MANIFEST).exists():
        raise CloudApiError(
            "manifest_unavailable",
            f"No cayu-cloud.toml in {root}; `cayu cloud init` writes one.",
        )
    return resolve_project(str(root), manifest_path=None, revision=None)


def _validate_source_manifest_path(manifest: CloudProjectManifest, path: Path) -> None:
    # Cloud reads source settings, including replacement consent and the operator check
    # only from the root file, not from the selected CLI manifest path.
    if path == _ROOT_MANIFEST:
        return
    if manifest.session_replacement is not None:
        raise CloudApiError(
            "manifest_invalid",
            "[session_replacement] requires cayu-cloud.toml at the deployment root. "
            "Move the manifest there as a regular file and deploy without --manifest; "
            "Cloud reads replacement consent only from that file.",
        )
    if manifest.home is not None or manifest.sign_in != CloudSignIn():
        raise CloudApiError(
            "manifest_invalid",
            'home and [sign_in] mode = "cloud" require cayu-cloud.toml at the deployment '
            "root. Move the manifest there as a regular file and deploy without --manifest; "
            "Cloud reads sign-in and the home page only from that file.",
        )
    if manifest.webhooks is not None:
        raise CloudApiError(
            "manifest_invalid",
            "[webhooks] requires cayu-cloud.toml at the deployment root. Move the manifest "
            "there as a regular file and deploy without --manifest; Cloud reads webhook paths "
            "only from that file.",
        )
    if manifest.operator_check is not None:
        raise CloudApiError(
            "manifest_invalid",
            "[operator_check] requires cayu-cloud.toml at the deployment root. Move the "
            "manifest there as a regular file and deploy without --manifest; Cloud reads the "
            "operator check only from that file.",
        )
    if manifest.local_files:
        raise CloudApiError(
            "manifest_invalid",
            "Storage local_files requires cayu-cloud.toml at the deployment root. "
            "Move the manifest there as a regular file and deploy without --manifest; "
            "Cloud reads storage acknowledgements only from that file.",
        )


_ROOT_MANIFEST = Path("cayu-cloud.toml")
_ROOT_MANIFEST_UNREADABLE = (
    "Could not read the deployment root's cayu-cloud.toml, which Cloud reads sign-in, "
    "the home page and webhook paths from. Fix that file, leave it out of the upload, or "
    "deploy without --manifest."
)


def _validate_root_settings(root_manifest: str | None, path: Path) -> None:
    # Cloud uses source-owned settings from the root file, including replacement
    # consent. A custom selection must not hide a declaration in that source.
    if root_manifest is None:
        return
    try:
        payload = tomllib.loads(root_manifest)
    except tomllib.TOMLDecodeError as exc:
        raise CloudApiError("manifest_invalid", _ROOT_MANIFEST_UNREADABLE) from exc
    if "session_replacement" in payload:
        raise CloudApiError(
            "manifest_invalid",
            "The deployment root's cayu-cloud.toml declares [session_replacement], and "
            f"Cloud reads replacement consent only from that file, not from {path.as_posix()}. "
            "Deploy without --manifest, or remove [session_replacement] from the root file.",
        )
    if payload.get("webhooks") is not None:
        raise CloudApiError(
            "manifest_invalid",
            "The deployment root's cayu-cloud.toml declares [webhooks], and Cloud reads "
            f"webhook paths only from that file, not from {path.as_posix()}. Deploy without "
            "--manifest, or remove [webhooks] from the root cayu-cloud.toml.",
        )
    if payload.get("operator_check") is not None:
        raise CloudApiError(
            "manifest_invalid",
            "The deployment root's cayu-cloud.toml declares [operator_check], and Cloud reads "
            f"the operator check only from that file, not from {path.as_posix()}. Deploy "
            "without --manifest, or remove [operator_check] from the root cayu-cloud.toml.",
        )
    if payload.get("home") is None and payload.get("sign_in", {"mode": "own"}) == {"mode": "own"}:
        return
    raise CloudApiError(
        "manifest_invalid",
        "The deployment root's cayu-cloud.toml declares home or [sign_in], and Cloud reads "
        f"sign-in and the home page only from that file, not from {path.as_posix()}. Deploy "
        "without --manifest, or remove home and [sign_in] from the root cayu-cloud.toml.",
    )


def _uploaded_root_manifest(bundle: bytes) -> str | None:
    # Read the bundled copy, not the working tree, which can change after archiving.
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
        try:
            member = archive.getmember(f"source/{_ROOT_MANIFEST.as_posix()}")
        except KeyError:
            return None
        try:
            # A symlink resolves only to another file in the same upload.
            content = archive.extractfile(member)
            if content is None:
                raise CloudApiError("manifest_invalid", _ROOT_MANIFEST_UNREADABLE)
            return content.read().decode("utf-8")
        except (KeyError, tarfile.TarError, UnicodeDecodeError) as exc:
            raise CloudApiError("manifest_invalid", _ROOT_MANIFEST_UNREADABLE) from exc


class CloudSourceInputsError(CloudApiError):
    """A required hosted Python input is absent from the selected upload."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        self.hint = (
            "Run uv lock in the deployment root and include pyproject.toml and uv.lock "
            "in the uploaded source. Check the selected directory and Git ignore rules."
        )
        super().__init__(
            "source_build_inputs_invalid", f"Required build input {path} is {reason}. {self.hint}"
        )


def _validate_python_build_inputs(root: Path, bundle: bytes) -> None:
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
        files = {member.name.removeprefix("source/"): member for member in archive}
    for name in ("pyproject.toml", "uv.lock"):
        if name not in files:
            reason = "excluded from the upload" if os.path.lexists(root / name) else "missing"
            raise CloudSourceInputsError(name, reason)
        target = name
        seen: set[str] = set()
        while target not in seen:
            seen.add(target)
            member = files.get(target)
            if member is None:
                break
            if member.isfile() and member.size > 0:
                break
            if not member.issym() or member.linkname.startswith("/"):
                break
            target = posixpath.normpath(posixpath.join(posixpath.dirname(target), member.linkname))
            if target == ".." or target.startswith("../"):
                break
        else:
            member = None
        if member is None or not member.isfile() or member.size <= 0:
            raise CloudSourceInputsError(name, "not a usable file in the upload")


def _archive_project(
    root: Path, *, required_file: Path, files: Iterable[Path] | None = None
) -> tuple[bytes, dict[str, UploadedFile]]:
    """The bundle, and each file it holds by its path relative to ``root``: the files Git
    doesn't ignore, and ``required_file`` (the selected manifest) even when Git ignores it.
    ``files``, when given, are packed instead of the ones Git lists."""

    files = set(_listed_project_files(root) if files is None else files)
    files.add(required_file.relative_to(root))
    uploaded: dict[str, UploadedFile] = {}
    buffer = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as archive,
    ):
        for relative in sorted(files, key=lambda item: item.as_posix()):
            path = root / relative
            try:
                metadata = path.lstat()
            except OSError as exc:
                raise CloudApiError(
                    "source_unavailable",
                    f"Could not read local deployment source: {relative.as_posix()}",
                ) from exc
            info = tarfile.TarInfo(f"source/{relative.as_posix()}")
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if stat.S_ISREG(metadata.st_mode):
                try:
                    content = path.read_bytes()
                except OSError as exc:
                    raise CloudApiError(
                        "source_unavailable",
                        f"Could not read local deployment source: {relative.as_posix()}",
                    ) from exc
                info.type = tarfile.REGTYPE
                info.mode = 0o755 if metadata.st_mode & 0o111 else 0o644
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
                uploaded[relative.as_posix()] = UploadedFile(False, _blob_ids(content))
            elif stat.S_ISLNK(metadata.st_mode):
                info.type = tarfile.SYMTYPE
                info.mode = 0o777
                info.linkname = os.readlink(path)
                archive.addfile(info)
                uploaded[relative.as_posix()] = UploadedFile(
                    True, _blob_ids(os.fsencode(info.linkname))
                )
            else:
                raise CloudApiError(
                    "source_invalid",
                    f"Local deployment source contains an unsupported file: {relative.as_posix()}",
                )
    bundle = buffer.getvalue()
    if len(bundle) > SOURCE_BUNDLE_MAX_BYTES:
        raise CloudApiError(
            "source_too_large",
            f"The compressed source is {len(bundle) / 1024 / 1024:.1f} MiB; Cayu Cloud accepts "
            f"at most {SOURCE_BUNDLE_MAX_BYTES // 1024 // 1024} MiB. The project's .gitignore "
            "decides what is uploaded, outside a Git repository too when Git is installed: "
            "add large data, models or build output to it.",
        )
    _validate_python_build_inputs(root, bundle)
    return bundle, uploaded


def deploy_upload_includes(root: Path) -> Callable[[Path], bool]:
    """Whether Cloud's copy of the project has a path relative to `root`.

    That is a file `cayu cloud deploy` uploads, or a directory holding one. The
    files are listed as the upload lists them, once, on the first call.
    """

    @functools.cache
    def uploaded() -> frozenset[Path]:
        files = _listed_project_files(root)
        return frozenset(files).union(*(path.parents for path in files))

    return lambda path: path in uploaded()


def describe_source_size(size_bytes: int) -> str:
    """A compressed source size as the deploy prints it, such as `1.4 MiB` or `820.5 KiB`."""

    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KiB"
    return f"{size_bytes / 1024 / 1024:.1f} MiB"


def _listed_project_files(root: Path) -> tuple[Path, ...]:
    git_files = _git_project_files(root)
    if git_files is None:
        git_files = _gitignored_folder_files(root)
    if git_files is not None:
        return tuple(
            path
            for path in git_files
            if not _source_path_excluded(path)
            and ((root / path).is_file() or (root / path).is_symlink())
        )
    return tuple(
        path.relative_to(root)
        for path in root.rglob("*")
        if (path.is_file() or path.is_symlink())
        and not _source_path_excluded(path.relative_to(root))
    )


def _git_project_files(root: Path) -> tuple[Path, ...] | None:
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            check=True,
            capture_output=True,
            env=_source_command_environment(),
            stdin=subprocess.DEVNULL,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise CloudApiError(
            "source_git_failed",
            "Git could not enumerate the local deployment source.",
        ) from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        if _git_metadata_present(root):
            raise CloudApiError(
                "source_git_failed",
                "Git could not enumerate the local deployment source.",
            ) from exc
        return None
    return tuple(Path(os.fsdecode(item)) for item in completed.stdout.split(b"\0") if item)


def _gitignored_folder_files(root: Path) -> tuple[Path, ...] | None:
    """The files under `root`, which no Git repository holds, that its `.gitignore` files
    don't exclude, as Git would list them once the folder became a repository.

    Git lists them through a throwaway, empty repository whose work tree is `root`, so its
    own matcher reads every `.gitignore`. None when Git can't (it isn't installed, say): then
    every file is a candidate.
    """

    environment = {
        key: value
        for key, value in _source_command_environment().items()
        if key not in _GIT_LOCATION_VARIABLES
    }
    try:
        with tempfile.TemporaryDirectory(prefix="cayu-deploy-source-") as scratch:
            git_dir = os.path.join(scratch, "repository")
            commands = (
                ["git", "init", "--quiet", "--bare", "--template=", git_dir],
                [
                    "git",
                    "-C",
                    str(root),
                    "--git-dir",
                    git_dir,
                    "--work-tree",
                    str(root),
                    "ls-files",
                    "--others",
                    "--exclude-standard",
                    "-z",
                ],
            )
            for command in commands:
                completed = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    timeout=30,
                )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return tuple(Path(os.fsdecode(item)) for item in completed.stdout.split(b"\0") if item)


def _git_metadata_present(root: Path) -> bool:
    return any(os.path.lexists(directory / ".git") for directory in (root, *root.parents))


def source_path_uploaded(path: Path) -> bool:
    """Whether `cayu cloud deploy` would upload this path, relative to the project, were it a
    file Git doesn't ignore: it isn't one of the paths every upload leaves out."""

    return not _source_path_excluded(path)


def source_command_environment() -> dict[str, str]:
    """The environment Git runs in when it reads the deployment source: no `CAYU_CLOUD_`
    variables, and no prompt for a credential."""

    return _source_command_environment()


def _source_path_excluded(path: Path) -> bool:
    if any(part in _EXCLUDED_DIRECTORIES for part in path.parts):
        return True
    name = path.name
    if name in {".DS_Store", ".env"} or name.endswith((".pyc", ".pyo")):
        return True
    return name.startswith(".env.") and name not in _SAFE_ENV_TEMPLATES


def _github_file(repository: str, *, revision: str, path: str) -> str:
    content = _optional_github_file(repository, revision=revision, path=path)
    if content is None:
        raise CloudApiError(
            "manifest_unavailable",
            "Could not read the Cayu Cloud manifest from the exact GitHub revision.",
        )
    return content


def _optional_github_file(repository: str, *, revision: str, path: str) -> str | None:
    """Read a file at the exact revision, or None when the readable repository lacks it."""
    owner, name = urlsplit(repository).path.strip("/").split("/", maxsplit=1)
    environment = _source_command_environment()
    authentication_available = _github_authentication_available(environment)
    if not authentication_available:
        return _anonymous_github_file(
            owner=owner,
            repository=name,
            revision=revision,
            path=path,
        )
    try:
        completed = subprocess.run(
            [
                "gh",
                "api",
                "-H",
                "Accept: application/vnd.github.raw+json",
                f"repos/{owner}/{name}/contents/{path}?ref={revision}",
            ],
            check=True,
            capture_output=True,
            env=environment,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and "(HTTP 404)" in str(exc.stderr):
            return None
        raise CloudApiError(
            "manifest_unavailable",
            "Could not read the Cayu Cloud manifest from the exact GitHub revision.",
        ) from exc
    if not completed.stdout:
        raise CloudApiError(
            "manifest_unavailable",
            "The exact GitHub revision returned an empty Cayu Cloud manifest.",
        )
    return completed.stdout


def _anonymous_github_file(
    *,
    owner: str,
    repository: str,
    revision: str,
    path: str,
) -> str | None:
    repository_url = f"https://api.github.com/repos/{owner}/{repository}"
    content_url = f"{repository_url}/contents/{quote(path, safe='/')}"
    repository_response: httpx.Response | None = None
    try:
        with httpx.Client(follow_redirects=False, timeout=30.0) as client:
            response = client.get(
                content_url,
                headers={"Accept": "application/vnd.github.raw+json"},
                params={"ref": revision},
            )
            if response.status_code == 404:
                repository_response = client.get(
                    repository_url,
                    headers={"Accept": "application/vnd.github+json"},
                    params={},
                )
    except httpx.RequestError as exc:
        raise CloudApiError(
            "source_unavailable",
            "GitHub was unavailable while resolving the deployment source.",
        ) from exc

    if 200 <= response.status_code < 300:
        try:
            content = response.content.decode("utf-8")
        except UnicodeDecodeError:
            content = ""
        if content:
            return content
        raise CloudApiError(
            "manifest_unavailable",
            "The exact GitHub revision returned an empty Cayu Cloud manifest.",
        )
    if response.status_code == 404 and repository_response is not None:
        if 200 <= repository_response.status_code < 300:
            return None
        if repository_response.status_code == 404:
            raise CloudApiError(
                "source_auth_unavailable",
                "GitHub authentication is unavailable. Run `gh auth login` or set "
                "`GH_TOKEN` for noninteractive use.",
            )
    raise CloudApiError(
        "source_unavailable",
        "GitHub was unavailable while resolving the deployment source.",
    )


def _github_authentication_available(environment: dict[str, str]) -> bool:
    try:
        subprocess.run(
            ["gh", "auth", "status", "--hostname", "github.com"],
            check=True,
            capture_output=True,
            env=environment,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    return True


def _source_command_environment() -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("CAYU_CLOUD_")
    }
    environment.update(
        {
            "GCM_INTERACTIVE": "Never",
            "GH_PROMPT_DISABLED": "1",
            "GIT_SSH_COMMAND": "ssh -oBatchMode=yes",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return environment


def _canonical_github_repository(value: str) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise CloudApiError(
            "source_repository_invalid",
            "Deployment source must be a canonical HTTPS GitHub repository.",
        )
    stripped = value.strip()
    if stripped.startswith("git@github.com:"):
        stripped = "https://github.com/" + stripped.removeprefix("git@github.com:")
    parsed = urlsplit(stripped)
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise CloudApiError(
            "source_repository_invalid",
            "Deployment source must be a canonical HTTPS GitHub repository.",
        )
    path = parsed.path.rstrip("/")
    if path.endswith(".git"):
        path = path[:-4]
    parts = path.removeprefix("/").split("/")
    if (
        len(parts) != 2
        or path != f"/{parts[0]}/{parts[1]}"
        or "%" in path
        or _GITHUB_OWNER.fullmatch(parts[0]) is None
        or _GITHUB_REPOSITORY.fullmatch(parts[1]) is None
        or parts[1] in {".", ".."}
    ):
        raise CloudApiError(
            "source_repository_invalid",
            "Deployment source must be a canonical HTTPS GitHub repository.",
        )
    return f"https://github.com/{parts[0]}/{parts[1]}"
