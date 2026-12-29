from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from scripts.ci_shard_plan import (
    StoreVariant,
    deselected_store_variants,
    keeps_every_store,
    store_mode,
    store_slot,
)

from cayu.cli import _release_check as release_check
from cayu.releases import RELEASE_ID_ENV, RELEASE_SNAPSHOT_ROOT_ENV
from tests.exit_cleanup_isolation import isolated_interpreter_exit_cleanup
from tests.external_agent_sdk import REQUIRE_CODEX_SDK_ENV, codex_sdk_required
from tests.sqlite_resources import SQLiteResourceScope


@pytest.fixture(autouse=True)
def _no_ambient_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a Release stated by the surrounding environment out of every test."""
    monkeypatch.delenv(RELEASE_ID_ENV, raising=False)
    monkeypatch.delenv(RELEASE_SNAPSHOT_ROOT_ENV, raising=False)


@pytest.fixture(autouse=True)
def _one_worker_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run `cayu worker` in one process unless a test asks for more.

    By default it starts one process per CPU, which on a test host would multiply
    every worker a test starts.
    """
    monkeypatch.setenv("CAYU_WORKER_PROCESSES", "1")


@pytest.fixture(autouse=True)
def _isolated_interpreter_exit_cleanup() -> Iterator[None]:
    """Keep runners a test leaves registered away from the real exit hooks."""
    with isolated_interpreter_exit_cleanup():
        yield


@pytest.fixture(autouse=True)
def _no_sandbox_left_bound(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail the test that leaves a fake broker's sandbox bound, not the ones after it.

    Every fake broker starts at the same sandbox id, so a claim left on it refuses the
    first bind of every later test in this process.
    """
    yield
    bindings = sys.modules.get("cayu.environments.bindings")
    if bindings is None or not (owners := bindings._SYNC_RESOURCE_OWNERS):
        return
    # ("runner", (kind of sandbox, broker, application, sandbox id), directory)
    left = [key for key in tuple(owners) if "cayu-cloud-sandbox" in str(key[1:2])]
    for key in left:
        owners.pop(key, None)
    if left:
        pytest.fail(
            f"{request.node.nodeid} left a sandbox bound: finalize or abandon its binding. {left}"
        )


@pytest.fixture(autouse=True)
def _no_release_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep `cayu new` and the after-command notice away from PyPI and the user's cache, and
    connector tools' catalogs out of the user's cache."""
    monkeypatch.setattr(release_check, "fetch_latest_release", lambda etag=None: None)
    monkeypatch.setattr(release_check, "release_cache_path", lambda: None)
    monkeypatch.setattr(release_check, "user_cache_directory", lambda: None)


@pytest.fixture(autouse=True)
def _cloud_config_kept_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Keep `cayu cloud`'s config, selected context and saved logins out of the home directory.

    Without this, a test that sets only `CAYU_CLOUD_AUTH` still reads the context the person
    running it selected, so `cayu cloud logout` deletes that context's real login, and `login`
    writes install contexts beside it. Each test gets its own empty config directory; the login
    defaults to `auth.json` in it. A test that needs another layout sets these itself.
    """

    config = tmp_path_factory.getbasetemp() / "cayu-cloud" / secrets.token_hex(8) / "config.json"
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(config))
    monkeypatch.delenv("CAYU_CLOUD_AUTH", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)


@pytest.fixture
def sqlite_resources(
    tmp_path: Path, request: pytest.FixtureRequest
) -> Iterator[SQLiteResourceScope]:
    """Enter inside asyncio.run so work and teardown share the same loop."""
    scope = SQLiteResourceScope(tmp_path, request.node.nodeid)
    yield scope
    scope.assert_finished()


_DOCKER_SKIP_REASON = "Docker is unavailable; skipping Postgres store tests."
_DSN_ENV_VAR = "CAYU_TEST_POSTGRES_DSN"
_REQUIRE_POSTGRES_ENV_VAR = "CAYU_REQUIRE_POSTGRES_TESTS"
# The runtime flag makes every Cayu SQLite store refuse to open; it is not the
# test-tier requirement above.
_RUNTIME_REQUIRE_POSTGRES_ENV_VAR = "CAYU_REQUIRE_POSTGRES"
_REQUIRE_CURRENT_TEST_DURATIONS_ENV_VAR = "CAYU_REQUIRE_CURRENT_TEST_DURATIONS"
# Pinned by digest, as the PostgreSQL 18 image below is: the tag moves to each new
# pgvector release, and the vector tests assert the index behaviour of the release
# they were written against (this digest is pgvector 0.8.7).
_POSTGRES_CONTAINER_IMAGE = (
    "pgvector/pgvector:pg16@sha256:484e838076e04939d27d3e176e91c86eea96236126023be8d3059761122e579f"
)
# CAYU_TEST_POSTGRES_VERSION runs the Postgres tests on another supported major
# version and fails them if the server is a different one. CI's postgres-18 lane
# sets 18: PostgreSQL 18 records NOT NULL constraints in pg_constraint.
_POSTGRES_VERSION_ENV_VAR = "CAYU_TEST_POSTGRES_VERSION"
_POSTGRES_VERSION_IMAGES = {
    "18": (
        "pgvector/pgvector:pg18"
        "@sha256:38681dc6eaf55308e2a4c6de392d131652dcfac70e1263e35cd9b5ea3fe39782"
    ),
}
_IMAGE_PULL_ATTEMPTS = 3
_TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}
_MAX_UNKNOWN_DURATION_FRACTION = 0.05
_CI_FAILURE_LOGGING = False
# Bounds each piece of text the CI progress and failure lines print. It is the cap the
# failure text has always had: CI logs keep lines of about 10 KB intact, but a step's
# saved GitHub Actions log ends at a 64 KiB line, hiding every later test. Some
# parametrized node ids are far longer than that.
_CI_LOG_TEXT_CHARS = 16384


def _codex_sdk_skip_reason(report: pytest.CollectReport | pytest.TestReport) -> str | None:
    if not report.skipped or hasattr(report, "wasxfail"):
        return None
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        reason = str(longrepr[2])
    else:
        reason = report.longreprtext
    lowered = reason.lower()
    if "openai_codex" in lowered or "openai-codex" in lowered:
        return reason
    return None


class _RequireCodexSdkPlugin:
    """Fail the pytest session if any module or test skips for a missing Codex SDK."""

    def __init__(self) -> None:
        self._skips: dict[tuple[str, str], str] = {}

    def _record(self, report: pytest.CollectReport | pytest.TestReport) -> None:
        reason = _codex_sdk_skip_reason(report)
        if reason is None:
            return
        location = report.nodeid or str(getattr(report, "fspath", "<unknown>"))
        self._skips.setdefault((location, reason), reason)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        self._record(report)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        self._record(report)

    def pytest_sessionfinish(
        self, session: pytest.Session, exitstatus: int | pytest.ExitCode
    ) -> None:
        del exitstatus
        if not self._skips:
            return
        if session.exitstatus in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(
        self,
        terminalreporter: pytest.TerminalReporter,
        exitstatus: int | pytest.ExitCode,
        config: pytest.Config,
    ) -> None:
        del exitstatus, config
        if not self._skips:
            return
        terminalreporter.write_sep(
            "=",
            f"{REQUIRE_CODEX_SDK_ENV}=1 rejected skipped Codex SDK test(s)",
            red=True,
        )
        for location, reason in sorted(self._skips):
            terminalreporter.write_line(f"  {location}: {reason}")


def pytest_configure(config: pytest.Config) -> None:
    global _CI_FAILURE_LOGGING
    if os.environ.get(_RUNTIME_REQUIRE_POSTGRES_ENV_VAR, "").strip() not in {"", "0"}:
        raise pytest.UsageError(
            f"{_RUNTIME_REQUIRE_POSTGRES_ENV_VAR} makes every Cayu SQLite store refuse to "
            "open, so the SQLite tests cannot run. Unset it; set "
            f"{_REQUIRE_POSTGRES_ENV_VAR}=1 to require the Postgres test tier."
        )
    try:
        store_mode()
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from exc
    _postgres_container_image()
    if codex_sdk_required() and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_RequireCodexSdkPlugin(), name="cayu_require_codex_sdk")
    if os.environ.get("GITHUB_ACTIONS") != "true" or not (
        config.getoption("splits", None) or config.getoption("ci_shard", None)
    ):
        return
    owner = os.environ.setdefault("CAYU_CI_REPORT_OWNER_PID", str(os.getpid()))
    _CI_FAILURE_LOGGING = owner == str(os.getpid())


def _ci_node_label(nodeid: str) -> str:
    if len(nodeid) <= _CI_LOG_TEXT_CHARS:
        return nodeid
    # The digest tells apart long ids that share their printed start.
    digest = hashlib.sha256(nodeid.encode()).hexdigest()
    return f"{nodeid[:_CI_LOG_TEXT_CHARS]}... ({len(nodeid)} characters, sha256 {digest})"


def pytest_runtest_logstart(nodeid: str, location: tuple[str, int | None, str]) -> None:
    if _CI_FAILURE_LOGGING:
        print(f"\nCI test started: {_ci_node_label(nodeid)}", file=sys.stderr, flush=True)


def pytest_runtest_logfinish(nodeid: str, location: tuple[str, int | None, str]) -> None:
    if _CI_FAILURE_LOGGING:
        print(f"\nCI test finished: {_ci_node_label(nodeid)}", file=sys.stderr, flush=True)


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _CI_FAILURE_LOGGING and report.failed:
        # Preserve failure evidence if a deadline prevents pytest's final summary.
        # Only the controller emits it; no separate diagnostic archive is needed.
        print(
            f"\nCI failure: {_ci_node_label(report.nodeid)} [{report.when}]\n"
            f"{report.longreprtext[:_CI_LOG_TEXT_CHARS]}",
            file=sys.stderr,
            flush=True,
        )


class ProviderCredentialCanaries:
    """Generated host-only values with a deliberately content-free repr."""

    __slots__ = ("auth_home", "host_env", "positive_env", "values")

    def __init__(
        self,
        *,
        values: dict[str, str],
        host_env: dict[str, str],
        auth_home: Path,
        positive_env: dict[str, str],
    ) -> None:
        self.values = values
        self.host_env = host_env
        self.auth_home = auth_home
        self.positive_env = positive_env

    def __repr__(self) -> str:
        return "ProviderCredentialCanaries(configured=True)"


@pytest.fixture
def provider_credential_canaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> ProviderCredentialCanaries:
    """Install generated provider-authority canaries in the trusted host only."""

    def canary(label: str) -> str:
        return f"cayu-{label}-{secrets.token_urlsafe(24)}"

    values = {
        "openai_api_key": canary("openai"),
        "anthropic_api_key": canary("anthropic"),
        "gemini_api_key": canary("gemini"),
        "aws_access_key_id": canary("aws-access"),
        "aws_secret_access_key": canary("aws-secret"),
        "aws_session_token": canary("aws-session"),
        "aws_profile": canary("aws-profile"),
        "oauth_access_token": canary("access"),
        "oauth_refresh_token": canary("refresh"),
        "account_id": canary("account"),
        "authorization_header": f"Bearer {canary('header')}",
    }
    auth_home = tmp_path / "provider-auth-home"
    auth_home.mkdir()
    values["auth_store_path"] = str(auth_home)
    aws_credentials_path = auth_home / "aws-credentials"
    aws_config_path = auth_home / "aws-config"
    google_credentials_path = auth_home / "google-application-credentials.json"
    values["aws_credentials_path"] = str(aws_credentials_path)
    values["aws_config_path"] = str(aws_config_path)
    values["google_application_credentials_path"] = str(google_credentials_path)
    values["google_private_key"] = canary("google-private-key")
    (auth_home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "openai_subscription": {
                        "access_token": values["oauth_access_token"],
                        "refresh_token": values["oauth_refresh_token"],
                        "account_id": values["account_id"],
                        "expires_at": 2_000_000_000,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (auth_home / "auth.json").chmod(0o600)
    aws_credentials_path.write_text(
        "[default]\n"
        f"aws_access_key_id={values['aws_access_key_id']}\n"
        f"aws_secret_access_key={values['aws_secret_access_key']}\n"
        f"aws_session_token={values['aws_session_token']}\n",
        encoding="utf-8",
    )
    aws_config_path.write_text("[default]\nregion=us-east-1\n", encoding="utf-8")
    google_credentials_path.write_text(
        json.dumps(
            {
                "type": "service_account",
                "private_key": values["google_private_key"],
                "client_email": "credential-canary@example.invalid",
            }
        ),
        encoding="utf-8",
    )
    host_env = {
        "OPENAI_API_KEY": values["openai_api_key"],
        "ANTHROPIC_API_KEY": values["anthropic_api_key"],
        "GEMINI_API_KEY": values["gemini_api_key"],
        "AWS_ACCESS_KEY_ID": values["aws_access_key_id"],
        "AWS_SECRET_ACCESS_KEY": values["aws_secret_access_key"],
        "AWS_SESSION_TOKEN": values["aws_session_token"],
        "AWS_PROFILE": values["aws_profile"],
        "AWS_CONFIG_FILE": values["aws_config_path"],
        "AWS_SHARED_CREDENTIALS_FILE": values["aws_credentials_path"],
        "GOOGLE_APPLICATION_CREDENTIALS": values["google_application_credentials_path"],
        "CAYU_HOME": str(auth_home),
        "OPENAI_AUTHORIZATION": values["authorization_header"],
    }
    for name, value in host_env.items():
        monkeypatch.setenv(name, value)
    positive_env = {
        "CAYU_PROBE_VISIBLE": canary("operational-control"),
        "CAYU_WORKLOAD_TOKEN": canary("workload-control"),
    }
    return ProviderCredentialCanaries(
        values=values,
        host_env=host_env,
        auth_home=auth_home,
        positive_env=positive_env,
    )


def _docker_available() -> bool:
    try:
        import docker
    except Exception:
        return False
    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


def _pull_image(image: str) -> None:
    """Pull an image unless Docker has it, retrying a failed registry request.

    A single failed pull from Docker Hub would otherwise fail every Postgres test
    in the shard.
    """
    import docker

    client = docker.from_env()
    try:
        client.images.get(image)
        return
    except docker.errors.ImageNotFound:
        pass
    for attempt in range(1, _IMAGE_PULL_ATTEMPTS + 1):
        try:
            client.images.pull(image)
            return
        except docker.errors.APIError:
            if attempt == _IMAGE_PULL_ATTEMPTS:
                raise
            time.sleep(5 * attempt)


def _postgres_version() -> str | None:
    return os.environ.get(_POSTGRES_VERSION_ENV_VAR, "").strip() or None


def _postgres_container_image() -> str:
    version = _postgres_version()
    if version is None:
        return _POSTGRES_CONTAINER_IMAGE
    if version not in _POSTGRES_VERSION_IMAGES:
        raise pytest.UsageError(
            f"{_POSTGRES_VERSION_ENV_VAR}={version} has no test image; "
            f"choose one of {', '.join(sorted(_POSTGRES_VERSION_IMAGES))} or unset it."
        )
    return _POSTGRES_VERSION_IMAGES[version]


def _check_postgres_version(dsn: str) -> None:
    """Fail when CAYU_TEST_POSTGRES_VERSION names a major version the server isn't."""

    version = _postgres_version()
    if version is None:
        return
    import psycopg

    with psycopg.connect(dsn) as connection:
        row = connection.execute("SHOW server_version_num").fetchone()
    major = int(row[0]) // 10000
    if str(major) != version:
        pytest.fail(
            f"{_POSTGRES_VERSION_ENV_VAR}={version}, but the test server runs PostgreSQL {major}."
        )


def _postgres_required() -> bool:
    return os.environ.get(_REQUIRE_POSTGRES_ENV_VAR, "").strip().lower() in _TRUTHY_ENV_VALUES


def _skip_or_fail_postgres_unavailable(reason: str) -> None:
    if _postgres_required():
        pytest.fail(reason)
    pytest.skip(reason)


def _requests_postgres(item: pytest.Item) -> bool:
    if {"postgres_dsn", "postgres_test_dsn"} & set(item.fixturenames):
        return True
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    return any(isinstance(value, str) and value == "postgres" for value in callspec.params.values())


def _require_current_test_durations(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    # The collection gate checks the full selection. Reapplying its percentage
    # to one shard's smaller scope can reject valid shards.
    if config.getoption("ci_shard", None):
        return
    setting = os.environ.get(_REQUIRE_CURRENT_TEST_DURATIONS_ENV_VAR, "").strip().lower()
    report_only = setting == "report"
    required = report_only or setting in _TRUTHY_ENV_VALUES
    if not required or not items:
        return
    snapshot_path = Path(config.rootpath) / ".test_durations"
    try:
        stored = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise pytest.UsageError(f"invalid test-duration snapshot: {exc}") from exc
    if not isinstance(stored, dict):
        raise pytest.UsageError("test-duration snapshot must be a JSON object")
    unknown = sorted(item.nodeid for item in items if item.nodeid not in stored)
    allowed = max(1, int(len(items) * _MAX_UNKNOWN_DURATION_FRACTION))
    if len(unknown) <= allowed:
        return
    examples = ", ".join(unknown[:5])
    stale = (
        ".test_durations is stale: "
        f"{len(unknown)} of {len(items)} collected tests lack timings "
        f"(maximum {allowed}); merge CI timings with "
        "`python3 scripts/merge_test_durations.py --run <run-id>`. "
        f"First missing tests: {examples}"
    )
    if not report_only:
        raise pytest.UsageError(stale)
    # GitHub Actions shows a line that starts this way on the run's page. Collection
    # captures a plain print.
    config.get_terminal_writer().line(f"::warning title=Stale test timings::{stale}")


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Route Postgres consumers to their CI lane and apply the store switch."""

    for item in items:
        if item.nodeid.startswith("tests/qualification/"):
            item.add_marker(pytest.mark.qualification)
        if _requests_postgres(item):
            item.add_marker(pytest.mark.postgres)
    _select_store_variants(config, items)
    _require_current_test_durations(config, items)


def _comparable_parameter(callspec, name: str) -> object:
    value = callspec.params[name]
    simple = (str, int, float, bool, type(None))
    if isinstance(value, simple) or (
        isinstance(value, tuple) and all(isinstance(element, simple) for element in value)
    ):
        return value
    # Objects compare by parameter position. Values from one multi-argument
    # parameter set never match across store variants, so those stay selected.
    return ("index", callspec.indices.get(name))


def _store_variant(position: int, item: pytest.Item) -> StoreVariant:
    function = f"{item.parent.nodeid}::{getattr(item, 'originalname', item.name)}"
    protected = item.get_closest_marker("store_semantics") is not None or keeps_every_store(
        item.nodeid
    )
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return StoreVariant(position, (function, ()), None, protected)
    names = tuple(sorted(callspec.params))
    values = tuple(_comparable_parameter(callspec, name) for name in names)
    store, masked = store_slot(values)
    if store is None:
        # A bool or None value can select the backend (durable=False/True with
        # ids memory/sqlite); its parameter IDs then name the store. Every
        # other value stays in the group, so cases that differ in anything but
        # that selector are never twins.
        id_store, id_masked = store_slot(tuple(getattr(callspec, "_idlist", ())))
        if id_store is not None:
            fixed = tuple(
                (name, value)
                for name, value in zip(names, values, strict=True)
                if value is not None and type(value) is not bool
            )
            return StoreVariant(position, (function, "ids", id_masked, fixed), id_store, protected)
    return StoreVariant(position, (function, names, masked), store, protected)


def _select_store_variants(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Under ``CAYU_TEST_STORES=sqlite``, skip memory/Postgres twins of SQLite variants."""

    skipped = deselected_store_variants(
        (_store_variant(position, item) for position, item in enumerate(items)), store_mode()
    )
    if not skipped:
        return
    config.hook.pytest_deselected(
        items=[item for position, item in enumerate(items) if position in skipped]
    )
    items[:] = [item for position, item in enumerate(items) if position not in skipped]


@pytest.fixture(scope="session")
def _postgres_server_dsn() -> str:
    """Session-scoped Postgres DSN for the store parity tests.

    Resolution order:

    1. ``CAYU_TEST_POSTGRES_DSN`` — point the tests at an already-running Postgres
       (a CI service container, or a local instance). Used as-is.
    2. A Dockerized pgvector-capable Postgres via testcontainers: PostgreSQL 16, or
       the pinned image for ``CAYU_TEST_POSTGRES_VERSION``.

    Skips the whole module when neither is available, unless
    ``CAYU_REQUIRE_POSTGRES_TESTS`` is set. CI sets that flag so a lost Postgres tier
    fails loudly instead of disappearing behind a green check.
    Tests own their schema and ``DROP TABLE`` between runs, so the target database
    must be disposable — never point this at a database with data you care about.
    """
    env_dsn = os.environ.get(_DSN_ENV_VAR)
    if env_dsn and env_dsn.strip():
        _check_postgres_version(env_dsn.strip())
        yield env_dsn.strip()
        return

    if not _docker_available():
        _skip_or_fail_postgres_unavailable(_DOCKER_SKIP_REASON)

    try:
        from testcontainers.postgres import PostgresContainer
    except Exception as exc:  # pragma: no cover - dependency guard
        _skip_or_fail_postgres_unavailable(f"testcontainers unavailable: {exc}")

    image = _postgres_container_image()
    _pull_image(image)
    container = PostgresContainer(image)
    container.start()
    try:
        url = container.get_connection_url()
        # testcontainers returns a SQLAlchemy-style URL; normalize to a psycopg DSN.
        dsn = url.replace("postgresql+psycopg2://", "postgresql://").replace(
            "postgresql+psycopg://", "postgresql://"
        )
        _check_postgres_version(dsn)
        yield dsn
    finally:
        container.stop()


def _disposable_postgres_database(server_dsn: str, encoding: str | None = None):
    """A database of its own on the shared disposable server, dropped afterwards."""
    from uuid import uuid4

    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    database = f"cayu_test_{uuid4().hex}"
    if encoding is None:
        create_statement = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database))
    else:
        create_statement = sql.SQL(
            "CREATE DATABASE {} ENCODING {} LOCALE 'C' TEMPLATE template0"
        ).format(sql.Identifier(database), sql.Literal(encoding))
    with psycopg.connect(server_dsn, autocommit=True) as connection:
        connection.execute(create_statement)
    try:
        yield make_conninfo(server_dsn, dbname=database)
    finally:
        with psycopg.connect(server_dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )


@pytest.fixture(scope="module")
def postgres_dsn(_postgres_server_dsn: str) -> str:
    """Give each test module its own database on the shared disposable server.

    Module-specific schema revisions and alias keyrings must not become the
    deployment configuration observed by another module. An externally supplied
    test DSN therefore needs permission to create disposable databases.
    """
    yield from _disposable_postgres_database(_postgres_server_dsn)


@pytest.fixture
def postgres_test_dsn(_postgres_server_dsn: str) -> str:
    """A database for this test alone, for tests that leave theirs at an old schema revision."""
    yield from _disposable_postgres_database(_postgres_server_dsn)


@pytest.fixture(scope="module")
def postgres_url(postgres_dsn: str) -> str:
    """The module database as the ``postgresql://`` URL ``CAYU_DATABASE_URL`` requires."""
    from urllib.parse import quote

    from psycopg.conninfo import conninfo_to_dict

    params = conninfo_to_dict(postgres_dsn)
    credentials = quote(str(params.get("user", "")), safe="")
    password = params.get("password")
    if password:
        credentials += ":" + quote(str(password), safe="")
    host = params.get("host", "localhost")
    port = params.get("port", 5432)
    database = quote(str(params["dbname"]), safe="")
    return f"postgresql://{credentials}@{host}:{port}/{database}"


@pytest.fixture(scope="module")
def migrated_postgres_url(postgres_dsn: str, postgres_url: str) -> str:
    """The module database URL after Cayu's schema was created in it."""
    import asyncio

    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    async def create_schema() -> None:
        creator = PostgresSessionStore(postgres_dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

    asyncio.run(create_schema())
    return postgres_url
