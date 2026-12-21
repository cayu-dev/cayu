"""Best-effort check for a newer Cayu release on PyPI.

The check never blocks or fails the caller: a slow, offline, or malformed answer
reads as "no newer release". PyPI's answer is cached in the user's cache directory
for as long as PyPI says it stays fresh (``Cache-Control: max-age``), then asked
again with its ``ETag``, which costs an empty reply while nothing was released.

:func:`print_newer_release_notice` is the notice every ``cayu`` command prints on
stderr, once a day in each session (:func:`notice_session`) and again when a
newer release comes out, with an update hint for the way Cayu is installed
(:func:`install_method`, :func:`upgrade_hint`). ``cayu new`` builds its own
notice from :func:`newer_release` and :func:`describe_newer_release`.

The notice goes to stderr whether or not it is a terminal, so an agent or script
running the CLI without one learns about the release too. A script that treats
any stderr output as a failure sets ``CAYU_NO_VERSION_CHECK=1``.
``cayu serve`` and ``cayu worker``, the deployed application's own processes,
skip it before any lookup (``cayu.cli._newer_release_notice``).
What the command writes to stdout decides the form, by flag or by default: JSON
gets the ``cayu_notice`` line, JSON Lines get nothing, text gets the sentence.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO, cast

from cayu.cli._output import OutputKind
from cayu.cli._scaffold_test_tools import _package_name

NO_VERSION_CHECK_VARIABLE = "CAYU_NO_VERSION_CHECK"

_PYPI_PROJECT_URL = "https://pypi.org/pypi/cayu/json"
_FETCH_TIMEOUT_S = 2.0
# The `Cache-Control: max-age` PyPI sends with this document. It stands in for an
# answer that names none and for a failed lookup.
_PYPI_MAX_AGE_S = 900
_MAX_AGE = re.compile(r"(?:^|[\s,])max-age=(\d+)", flags=re.IGNORECASE)
_NOTICE_INTERVAL_S = 24 * 60 * 60
_CACHE_FILENAME = "release-check.json"
_NOTICE_FILENAME = "release-notices.json"
# What coding agents set in the commands they run to name the session running them.
_AGENT_SESSION_VARIABLES = (
    "CLAUDE_CODE_SESSION_ID",
    "CODEX_THREAD_ID",
    "ANTIGRAVITY_CONVERSATION_ID",
)
# A claim lock older than this was left by a process that died while holding it.
_NOTICE_LOCK_STALE_S = 60.0
_JSON_FORMATS = frozenset({"json", "jsonl"})
_UVX_ENVIRONMENT = re.compile(r"archive-v\d+")

InstallMethod = Literal["project", "uv-tool", "uvx", "source", "unknown"]
_FINAL_RELEASE = re.compile(r"\d+(?:\.\d+)*")
_INSTALLED_RELEASE = re.compile(r"v?(\d+(?:\.\d+)*)(.*)", flags=re.IGNORECASE)


@dataclass(frozen=True)
class NewerRelease:
    installed: str
    latest: str


@dataclass(frozen=True)
class ReleaseAnswer:
    """PyPI's answer. ``latest`` is None when it still is what ``etag`` named."""

    latest: str | None
    etag: str | None = None
    max_age_s: int = _PYPI_MAX_AGE_S


@dataclass(frozen=True)
class _CachedRelease:
    latest: str | None
    etag: str | None
    fresh: bool


_NOTHING_CACHED = _CachedRelease(latest=None, etag=None, fresh=False)


def version_check_disabled(environ: Mapping[str, str] = os.environ) -> bool:
    return environ.get(NO_VERSION_CHECK_VARIABLE, "").strip() not in {"", "0"}


def _max_age(headers: Mapping[str, str]) -> int:
    """How much longer an answer stays fresh: its max-age less the time a proxy held it."""

    match = _MAX_AGE.search(headers.get("Cache-Control", ""))
    max_age_s = _PYPI_MAX_AGE_S if match is None else int(match[1])
    age = headers.get("Age", "").strip()
    return max(0, max_age_s - int(age)) if age.isascii() and age.isdecimal() else max_age_s


def fetch_latest_release(etag: str | None = None) -> ReleaseAnswer | None:
    """Return within the total lookup budget, including response-body reads.

    With the ``etag`` of an earlier answer, PyPI replies without a body while that
    answer still holds. None means PyPI could not answer.

    The daemon worker is never joined: DNS or transport cleanup must not hold
    up scaffolding after the deadline. It stops between chunks once the caller
    leaves, and HTTPX also bounds individual network operations.
    """

    finished = threading.Event()
    abandoned = threading.Event()
    result: list[ReleaseAnswer] = []

    def fetch() -> None:
        try:
            import httpx

            headers = {"Accept": "application/json"}
            if etag is not None:
                headers["If-None-Match"] = etag
            with httpx.stream(
                "GET",
                _PYPI_PROJECT_URL,
                timeout=_FETCH_TIMEOUT_S,
                headers=headers,
            ) as response:
                max_age_s = _max_age(response.headers)
                if etag is not None and response.status_code == 304:
                    result.append(ReleaseAnswer(latest=None, etag=etag, max_age_s=max_age_s))
                    return
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    if abandoned.is_set():
                        return
                    body.extend(chunk)
                if abandoned.is_set():
                    return
                latest = json.loads(body)["info"]["version"]
                if isinstance(latest, str):
                    result.append(
                        ReleaseAnswer(
                            latest=latest,
                            etag=response.headers.get("ETag"),
                            max_age_s=max_age_s,
                        )
                    )
        except Exception:
            pass
        finally:
            finished.set()

    threading.Thread(target=fetch, name="cayu-release-check", daemon=True).start()
    if not finished.wait(_FETCH_TIMEOUT_S):
        abandoned.set()
        return None
    return result[0] if result else None


def release_cache_path() -> Path | None:
    directory = user_cache_directory()
    return None if directory is None else directory / _CACHE_FILENAME


def user_cache_directory() -> Path | None:
    """Cayu's folder in the user's cache directory; None when there is no home to find it in."""

    try:
        if sys.platform == "darwin":
            root = Path.home() / "Library" / "Caches"
        elif sys.platform == "win32":
            local = os.environ.get("LOCALAPPDATA")
            root = Path(local) if local else Path.home() / "AppData" / "Local"
        else:
            configured = os.environ.get("XDG_CACHE_HOME")
            root = (
                Path(configured)
                if configured and os.path.isabs(configured)
                else Path.home() / ".cache"
            )
    except RuntimeError:
        return None
    return root / "cayu"


def _release_key(release: str) -> tuple[int, ...]:
    parts = [int(part) for part in release.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def is_newer_release(latest: str, installed: str) -> bool:
    """Whether final release ``latest`` is ahead of ``installed``.

    A pre-release or dev build is never ``latest``. An installed pre-release or
    dev build is behind the final release it leads up to.
    """

    latest = latest.strip()
    match = _INSTALLED_RELEASE.fullmatch(installed.strip())
    if not _FINAL_RELEASE.fullmatch(latest) or match is None:
        return False
    latest_key, installed_key = _release_key(latest), _release_key(match[1])
    if latest_key != installed_key:
        return latest_key > installed_key
    suffix = match[2].lstrip(".-_").lower()
    return bool(suffix) and not suffix.startswith(("post", "+"))


def _read_cache(path: Path, *, now: float) -> _CachedRelease:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return _NOTHING_CACHED
    if not isinstance(document, dict):
        return _NOTHING_CACHED
    latest = document.get("latest")
    if latest is not None and not isinstance(latest, str):
        return _NOTHING_CACHED
    etag = document.get("etag")
    # An ETag vouches only for the release it came with.
    known = etag if isinstance(etag, str) and latest is not None else None
    checked_at, max_age_s = document.get("checked_at"), document.get("max_age_s")
    fresh = (
        isinstance(checked_at, int | float)
        and not isinstance(checked_at, bool)
        and isinstance(max_age_s, int)
        and not isinstance(max_age_s, bool)
        and 0 <= now - checked_at < max_age_s
    )
    return _CachedRelease(latest=latest, etag=known, fresh=fresh)


def _write_json(path: Path, document: Mapping[str, object]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    except OSError:
        return False
    return True


def latest_release(
    *,
    fetch: Callable[[str | None], ReleaseAnswer | None] | None = None,
    cache_path: Path | None = None,
    now: float | None = None,
) -> str | None:
    """Return the latest Cayu release, from a fresh cached answer or one PyPI request.

    A failed lookup keeps the release an earlier one found, since a release that
    was out stays out, and isn't repeated until an answer would have gone stale.
    """

    current = time.time() if now is None else now
    path = release_cache_path() if cache_path is None else cache_path
    cached = _NOTHING_CACHED if path is None else _read_cache(path, now=current)
    if cached.fresh:
        return cached.latest
    answer = (fetch_latest_release if fetch is None else fetch)(cached.etag)
    if answer is None:
        answer = ReleaseAnswer(latest=None, etag=cached.etag)
    latest = cached.latest if answer.latest is None else answer.latest
    if path is not None:
        _write_json(
            path,
            {
                "checked_at": current,
                "latest": latest,
                "etag": answer.etag,
                "max_age_s": answer.max_age_s,
            },
        )
    return latest


def newer_release(
    installed: str,
    *,
    fetch: Callable[[str | None], ReleaseAnswer | None] | None = None,
    cache_path: Path | None = None,
    now: float | None = None,
    environ: Mapping[str, str] = os.environ,
) -> NewerRelease | None:
    """Return the newer release to recommend, or None when ``installed`` is current."""

    if version_check_disabled(environ):
        return None
    latest = latest_release(fetch=fetch, cache_path=cache_path, now=now)
    if latest is None or not is_newer_release(latest, installed):
        return None
    return NewerRelease(installed=installed, latest=latest.strip())


def installed_release() -> str:
    from cayu._version import package_version

    return package_version()


def describe_newer_release(newer: NewerRelease) -> str:
    return f"cayu {newer.latest} is available; you're running {newer.installed}."


def _requirement_names(value: object) -> set[str]:
    entries = value if isinstance(value, list) else []
    return {name for entry in entries if isinstance(entry, str) and (name := _package_name(entry))}


def _project_depends_on_cayu(root: Path) -> bool:
    """Whether ``root`` is a uv project that lists ``cayu`` among its requirements."""

    if not (root / "uv.lock").is_file():
        return False
    try:
        document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return False
    project = document.get("project")
    project = project if isinstance(project, dict) else {}
    groups: list[object] = [project.get("dependencies")]
    for table in (project.get("optional-dependencies"), document.get("dependency-groups")):
        if isinstance(table, dict):
            groups.extend(table.values())
    tool = document.get("tool")
    uv = tool.get("uv") if isinstance(tool, dict) else None
    if isinstance(uv, dict):
        groups.append(uv.get("dev-dependencies"))
    return any("cayu" in _requirement_names(group) for group in groups)


def _uv_tool_receipt_names_cayu(prefix: Path) -> bool:
    try:
        receipt = tomllib.loads((prefix / "uv-receipt.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return False
    tool = receipt.get("tool")
    requirements = tool.get("requirements") if isinstance(tool, dict) else None
    if not isinstance(requirements, list):
        return False
    return any(
        isinstance(requirement, dict) and requirement.get("name") == "cayu"
        for requirement in requirements
    )


def install_method(*, prefix: Path | None = None, package_dir: Path | None = None) -> InstallMethod:
    """Say how the running Cayu was installed, from where its environment lives.

    - ``source``: the package is not under site-packages (an editable or
      ``PYTHONPATH`` checkout), so there is no release to update to.
    - ``uv-tool``: the environment holds a uv tool receipt that names ``cayu``.
    - ``uvx``: the environment is one of uv's cached ``archive-v<N>`` environments,
      which is where ``uvx`` runs tools.
    - ``project``: the environment sits inside a uv project (``pyproject.toml``
      and ``uv.lock``) that requires ``cayu``, such as its ``.venv``.
    - ``unknown``: anything else, such as pip or pipx.
    """

    try:
        package = (
            Path(__file__).resolve().parents[1] if package_dir is None else package_dir
        ).resolve()
        if not any(part in {"site-packages", "dist-packages"} for part in package.parts):
            return "source"
        environment = Path(sys.prefix if prefix is None else prefix).resolve()
        if _uv_tool_receipt_names_cayu(environment):
            return "uv-tool"
        if (
            _UVX_ENVIRONMENT.fullmatch(environment.parent.name)
            and (environment / "pyvenv.cfg").is_file()
        ):
            return "uvx"
        for root in environment.parents:
            if _project_depends_on_cayu(root):
                return "project"
    except (OSError, RuntimeError, ValueError):
        pass
    return "unknown"


def upgrade_hint(method: InstallMethod) -> str:
    if method == "project":
        return (
            "This project's cayu requirement decides its version. To move it to the new "
            "release, allow it in pyproject.toml if the requirement excludes it, then run "
            "`uv lock --upgrade-package cayu` and `uv sync`."
        )
    if method == "uv-tool":
        return "To update, run `uv tool upgrade cayu`."
    if method == "uvx":
        return "To run the latest release, use `uvx cayu@latest`."
    return "To update, upgrade the cayu package the way you installed it."


@dataclass(frozen=True)
class NewerProjectRequirement:
    """A project's own `cayu` requirement names a newer Cayu than the one running."""

    required: str
    installed: str
    method: InstallMethod
    hint: str

    def describe(self) -> str:
        return f"This project requires cayu {self.required}; this is cayu {self.installed}."

    def parameters(self) -> dict[str, object]:
        return {
            "required_version": self.required,
            "installed_version": self.installed,
            "install_method": self.method,
        }


def project_requires_newer_cayu(
    root: Path, document: Mapping[str, object]
) -> NewerProjectRequirement | None:
    """The newer Cayu that the project at *root* (its parsed pyproject.toml) requires.

    Only an `==` pin, which `cayu new` writes, or a `>=` bound names a version. A Cayu
    run from a source checkout, or a project that takes `cayu` from a path, has no
    release to update to: `cayu new` from a checkout pins the checkout's own version,
    which its installed metadata may not have caught up with.
    """

    # Imported here: only a project that fails to read gets this far.
    from cayu.cli._serve_readiness import (
        _cayu_requirements,
        _cayu_source,
        _uv_settings,
        _version_specifiers,
    )

    if _cayu_source(_uv_settings(document).get("sources")) is not None:
        return None
    project = document.get("project")
    dependencies = (
        cast("Mapping[str, object]", project).get("dependencies")
        if isinstance(project, Mapping)
        else None
    )
    installed = installed_release()
    required = next(
        (
            version
            for requirement in _cayu_requirements(dependencies)
            for operator, version in _version_specifiers(requirement) or ()
            if operator in {"==", ">="} and is_newer_release(version, installed)
        ),
        None,
    )
    if required is None:
        return None
    method = install_method()
    if method == "source":
        return None
    if method == "project" and _environment_is_inside(root):
        hint = "Run `uv sync` so this project's environment has the cayu it requires."
    else:
        hint = _update_hint(method)
    return NewerProjectRequirement(required, installed, method, hint)


def project_update_hint(root: Path, document: Mapping[str, object]) -> str | None:
    """How to update the Cayu running in the project at *root*, or None when it can't be.

    A Cayu run from a source checkout, or a project taking `cayu` from a path, has no
    release to update to.
    """

    from cayu.cli._serve_readiness import _cayu_source, _uv_settings

    if _cayu_source(_uv_settings(document).get("sources")) is not None:
        return None
    method = install_method()
    if method == "source":
        return None
    if method == "project" and _environment_is_inside(root):
        return upgrade_hint("project")
    return _update_hint(method)


def _update_hint(method: InstallMethod) -> str:
    # Another project's environment is updated like any other install: this project's
    # requirement doesn't decide its version.
    return upgrade_hint("unknown" if method == "project" else method)


def _environment_is_inside(root: Path) -> bool:
    """Whether the running Cayu's environment is inside the project at *root*."""

    try:
        return Path(sys.prefix).resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError):
        return False


def _requests_format(arguments: Sequence[str], flags: set[str], formats: frozenset[str]) -> bool:
    """Whether a command line passes one of ``flags`` or ``--format`` one of ``formats``."""

    previous = None
    for argument in arguments:
        if argument == "--":
            break
        name, has_value, value = argument.partition("=")
        if name in flags:
            return True
        if name == "--format" and has_value and value in formats:
            return True
        if previous == "--format" and argument in formats:
            return True
        previous = argument
    return False


def requests_json_output(arguments: Sequence[str]) -> bool:
    """Whether a command line asks for JSON output (``--json``, ``--format json``...)."""

    return _requests_format(arguments, {"--json", "--jsonl"}, _JSON_FORMATS)


def requests_json_lines(arguments: Sequence[str]) -> bool:
    """Whether a command line asks for a stream of JSON records (``--jsonl``...)."""

    return _requests_format(arguments, {"--jsonl"}, frozenset({"jsonl"}))


def newer_release_notice(newer: NewerRelease, method: InstallMethod) -> dict[str, str]:
    """The machine-readable form of the newer-release notice."""

    return {
        "kind": "newer_release",
        "installed": newer.installed,
        "latest": newer.latest,
        "install_method": method,
        "message": describe_newer_release(newer),
        "upgrade": upgrade_hint(method),
    }


def in_ci(environ: Mapping[str, str] = os.environ) -> bool:
    return environ.get("CI", "").strip().lower() not in {"", "0", "false"}


def _is_terminal(stream: TextIO | None) -> bool:
    try:
        return stream is not None and stream.isatty()
    except (OSError, ValueError):
        return False


def _writable_directory(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    return os.access(directory, os.W_OK)


def _write_notice(target: TextIO, text: str) -> bool:
    try:
        print(text, file=target)
        target.flush()
    except OSError:
        _discard_unwritten(target)
        return False
    return True


def _discard_unwritten(stream: TextIO) -> None:
    """Point ``stream``'s descriptor at the null device once its reader has gone.

    The bytes a failed write leaves in the stream's buffer are flushed again at exit,
    and a second failure there turns a successful command's status into 120. Flushed
    to the null device they go nowhere and the status stays the command's own.
    """

    try:
        descriptor = stream.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
    except (OSError, ValueError):
        return
    try:
        os.dup2(null, descriptor)
    except OSError:
        pass
    finally:
        os.close(null)


def notice_cache_path() -> Path | None:
    path = release_cache_path()
    return None if path is None else path.with_name(_NOTICE_FILENAME)


def notice_session(environ: Mapping[str, str] = os.environ, *, stream: TextIO | None = None) -> str:
    """Name the session a command runs in, so each one is told of a release itself.

    A coding agent's own session id decides, all of them where one agent runs
    another. Without one it is the terminal session on a terminal, and otherwise the
    working directory. The name is a digest: no session id or path is stored.
    """

    parts = [
        f"{variable}={value}"
        for variable in _AGENT_SESSION_VARIABLES
        if (value := environ.get(variable, "").strip())
    ]
    if not parts and hasattr(os, "getsid") and _is_terminal(stream):
        with contextlib.suppress(OSError):
            parts = [f"terminal={os.getsid(0)}"]
    if not parts:
        try:
            parts = [f"directory={os.getcwd()}"]
        except OSError:
            parts = ["directory="]
    return hashlib.sha256("\n".join(parts).encode("utf-8", "surrogateescape")).hexdigest()


def _recent_notices(path: Path, *, now: float) -> dict[str, dict[str, object]]:
    """The notices shown in the last day, by session; older ones no longer count."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return {}
    sessions = document.get("sessions") if isinstance(document, dict) else None
    if not isinstance(sessions, dict):
        return {}
    recent: dict[str, dict[str, object]] = {}
    for session, notice in sessions.items():
        notified_at = notice.get("notified_at") if isinstance(notice, dict) else None
        if not isinstance(notified_at, int | float) or isinstance(notified_at, bool):
            continue
        if 0 <= now - notified_at < _NOTICE_INTERVAL_S:
            recent[session] = notice
    return recent


def _notified(recent: Mapping[str, dict[str, object]], *, session: str, latest: str) -> bool:
    notice = recent.get(session)
    return notice is not None and notice.get("latest") == latest


def claim_notice(path: Path, *, session: str, latest: str, now: float | None = None) -> bool:
    """Record that ``session`` is told of ``latest`` now, unless it was in the last day.

    Only one process wins a claim: concurrent commands take an exclusive lock
    file, and a command that can't take it, read the record or write it shows
    nothing, which leaves the notice to its session's next command. The claim's
    time is read once the lock is held, so a command whose lookup finished later
    can't record an earlier time than the last winner.
    """

    lock = path.with_name(f"{path.name}.lock")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            if time.time() - lock.stat().st_mtime > _NOTICE_LOCK_STALE_S:
                lock.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    except OSError:
        return False
    try:
        os.close(descriptor)
        claimed_at = time.time() if now is None else now
        recent = _recent_notices(path, now=claimed_at)
        if _notified(recent, session=session, latest=latest):
            return False
        recent[session] = {"notified_at": claimed_at, "latest": latest}
        return _write_json(path, {"sessions": recent})
    finally:
        with contextlib.suppress(OSError):
            lock.unlink(missing_ok=True)


def print_newer_release_notice(
    arguments: Sequence[str],
    *,
    stream: TextIO | None = None,
    environ: Mapping[str, str] = os.environ,
    output: OutputKind | None = None,
) -> bool:
    """Tell a person or an agent, once a day in each session, of a newer Cayu release.

    Prints on ``stream`` (stderr by default), never stdout, whether or not it is a
    terminal, so an agent or script running the CLI without one is told too. A text
    command gets a sentence and the upgrade command; a command that asks for JSON
    gets one line ``{"cayu_notice": {...}}`` instead. Silent when the check is turned
    off, in CI, for a stream of JSON records (``jsonl``), from a source checkout,
    without a writable cache directory, offline, or on the latest release. Never
    raises; returns whether it printed.

    ``output`` is what the command wrote to stdout, when it is known
    (:mod:`cayu.cli._output`); otherwise the flags on ``arguments`` say. A reader
    that went away never changes the command's exit status (:func:`_write_notice`).
    """

    try:
        target = sys.stderr if stream is None else stream
        if version_check_disabled(environ) or in_ci(environ):
            return False
        if output is None:
            output = (
                "jsonl"
                if requests_json_lines(arguments)
                else "json"
                if requests_json_output(arguments)
                else "text"
            )
        if output == "jsonl":
            # A stream of records gets nothing added, even on stderr.
            return False
        json_output = output == "json"
        if target is None:
            return False
        found = install_method()
        if found == "source":
            return False
        path = notice_cache_path()
        if path is None:
            return False
        if not _writable_directory(path.parent):
            # Neither the answer nor the claim could be kept, so asking PyPI
            # would cost every command a lookup and could never show a notice.
            return False
        newer = newer_release(installed_release(), environ=environ)
        if newer is None:
            return False
        session = notice_session(environ, stream=target)
        recent = _recent_notices(path, now=time.time())
        if _notified(recent, session=session, latest=newer.latest):
            return False
        if not claim_notice(path, session=session, latest=newer.latest):
            return False
        if sys.stdout is not None:
            sys.stdout.flush()
        if json_output:
            # An agent or script reading JSON gets one machine-readable line on
            # stderr, so stdout stays exactly what the command's contract says.
            text = json.dumps({"cayu_notice": newer_release_notice(newer, found)})
        else:
            text = f"{describe_newer_release(newer)}\n{upgrade_hint(found)}"
        return _write_notice(target, text)
    except (Exception, KeyboardInterrupt):
        return False
