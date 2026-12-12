"""`cayu cloud database`: snapshot, dump, restore and query an Agent's database through Cloud."""

from __future__ import annotations

import io
import json
import os
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiError, _rejection

AGENT = "my-agent"
BASE = f"/v1/applications/{AGENT}"
ADMIN_BASE = f"/v1/admin/organizations/org_other/applications/{AGENT}"
EXPORT_ID = "exp_0123456789abcdef01234567"
SAFETY_ID = "exp_fedcba9876543210fedcba98"
IMPORT_ID = "imp_0123456789abcdef01234567"
STATEMENT_ID = "dbs_0123456789abcdef01234567"
RELEASE_ID = "dep_0123456789abcdef"
STORAGE_URL = "https://storage.example.com/archive?signature=abc"
DATABASE = b"PGDMP" + os.urandom(200_000)
FILES = os.urandom(8 * 1024 * 1024)


def archive_bytes(database: bytes = DATABASE, files: bytes = FILES) -> bytes:
    """An export archive as Cloud writes it: manifest, then the database, then the files."""

    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, data in (
            ("manifest.json", b'{"format": "cayu.agent-data-export/v1"}'),
            ("database.pgdump", database),
            ("files.tar.gz", files),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return out.getvalue()


ARCHIVE = archive_bytes()


def refusal(status: int, code: str, message: str = "Refused.", **extra: object) -> CloudApiError:
    detail = {"code": code, "message": message, **extra}
    return _rejection(httpx.Response(status, json={"detail": detail}))


class FakeCloud:
    """Cayu Cloud's Agent, export, import, service and database routes."""

    timeout_seconds = 30.0

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, object] | None]] = []
        self.answers: dict[tuple[str, str], list[object]] = {}
        self.download: dict[str, Any] = {
            "export_id": EXPORT_ID,
            "size_bytes": len(ARCHIVE),
            "database_bytes": len(DATABASE),
            "format": "cayu.agent-data-export/v1",
            "database_member": "database.pgdump",
            "download": {"url": STORAGE_URL, "method": "GET", "headers": {}},
            "expires_at": "2026-01-01T00:00:00Z",
            "expires_in_seconds": 3600,
        }

    def on(self, method: str, path: str, *answers: object) -> None:
        """Answer the next requests to ``path`` in order (the last one repeats); an exception
        is raised."""

        self.answers[(method, path)] = list(answers)

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, object] | None = None,
        query: dict[str, str] | None = None,
        **_: object,
    ) -> dict[str, Any]:
        self.requests.append((method, path, payload if query is None else {"query": query}))
        if (method, path) == ("GET", "/v1/applications"):
            return {"items": [{"id": AGENT, "name": "Support Agent"}]}
        queued = self.answers.get((method, path))
        if queued is None:
            raise AssertionError(f"unexpected {method} {path}")
        answer = queued.pop(0) if len(queued) > 1 else queued[0]
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, dict)
        return answer

    def routes(self) -> list[tuple[str, str]]:
        return [(method, path) for method, path, _ in self.requests if path != "/v1/applications"]


def export(status: str) -> dict[str, Any]:
    return {
        "id": EXPORT_ID,
        "kind": "export",
        "status": status,
        "error": None,
        "size_bytes": len(ARCHIVE),
        "database_bytes": len(DATABASE),
    }


def restore_record(status: str, **fields: object) -> dict[str, Any]:
    return {
        "id": IMPORT_ID,
        "kind": "import",
        "status": status,
        "error": None,
        "source_export_id": EXPORT_ID,
        "overwrite": True,
        "snapshot_export_id": SAFETY_ID if status == "succeeded" else None,
        **fields,
    }


class Storage:
    """The install's storage serving the archive in parts, counting what it sent."""

    def __init__(self, body: bytes = ARCHIVE, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.sent = 0
        self.headers: dict[str, str] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.headers = dict(request.headers)
        storage = self

        class Parts(httpx.SyncByteStream):
            def __iter__(self) -> Iterator[bytes]:
                for start in range(0, len(storage.body), 64 * 1024):
                    part = storage.body[start : start + 64 * 1024]
                    storage.sent += len(part)
                    yield part

        return httpx.Response(self.status, stream=Parts())

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


def parse(*argv: str):
    return cloud_cli._build_parser().parse_args(["database", *argv])


def run(
    cloud: FakeCloud, *argv: str, storage: Storage | None = None, clock: list[float] | None = None
) -> dict[str, Any]:
    ticks = iter(clock or [0.0] * 200)
    return cloud_cli._database(
        parse(*argv),
        client=cloud,  # ty: ignore[invalid-argument-type]
        sleep=lambda _: None,
        monotonic=lambda: next(ticks),
        http=None if storage is None else storage.client(),
    )


def failure(exc: BaseException, capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    assert isinstance(exc, CloudApiError)
    assert cloud_cli._cloud_failure(exc) == 2
    return json.loads(capsys.readouterr().out)["error"]


def test_snapshot_takes_an_export_and_waits_until_it_is_stored() -> None:
    cloud = FakeCloud()
    cloud.on("POST", f"{BASE}/data-exports", export("queued"))
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}", export("running"), export("succeeded"))

    result = run(cloud, "snapshot", "--application", "Support Agent")

    assert result == {"operation": "database.snapshot", "result": export("succeeded")}
    assert cloud.routes() == [
        ("POST", f"{BASE}/data-exports"),
        ("GET", f"{BASE}/data-exports/{EXPORT_ID}"),
        ("GET", f"{BASE}/data-exports/{EXPORT_ID}"),
    ]
    rendered = parse("snapshot", "--application", AGENT)._cloud_render(result)
    assert rendered == (
        f"Snapshot {EXPORT_ID}: succeeded, database {len(DATABASE)} bytes, archive "
        f"{len(ARCHIVE)} bytes."
    )


def test_snapshots_lists_newest_first_and_deleting_one_names_it() -> None:
    cloud = FakeCloud()
    cloud.on("GET", f"{BASE}/data-exports", {"items": [export("succeeded")]})
    cloud.on("DELETE", f"{BASE}/data-exports/{EXPORT_ID}", {})

    listed = run(cloud, "snapshots", "--application", AGENT, "--limit", "5")
    deleted = run(cloud, "delete-snapshot", EXPORT_ID, "--application", AGENT)

    assert listed["result"]["items"] == [export("succeeded")]
    assert cloud.requests[1] == ("GET", f"{BASE}/data-exports", {"query": {"limit": "5"}})
    assert deleted == {"operation": "database.delete-snapshot", "result": {"deleted": EXPORT_ID}}
    assert cloud.routes()[-1] == ("DELETE", f"{BASE}/data-exports/{EXPORT_ID}")
    table = parse("snapshots", "--application", AGENT)._cloud_render(listed)
    assert table.splitlines()[0].split() == ["ID", "STATUS", "REQUESTED", "DATABASE", "ARCHIVE"]
    assert EXPORT_ID in table


def test_dump_streams_the_archive_and_stops_after_the_database(tmp_path: Path) -> None:
    cloud = FakeCloud()
    cloud.on("POST", f"{BASE}/data-exports", export("queued"))
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}", export("succeeded"))
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}/download", cloud.download)
    storage = Storage()
    output = tmp_path / "agent.pgdump"

    result = run(cloud, "dump", "--application", AGENT, "--output", str(output), storage=storage)

    assert output.read_bytes() == DATABASE
    assert result["result"] == {
        "snapshot_id": EXPORT_ID,
        "snapshot_taken": True,
        "output": str(output),
        "content": "database",
        "bytes": len(DATABASE),
    }
    # The files after the database were never downloaded.
    assert len(DATABASE) < storage.sent < len(DATABASE) + len(FILES) // 2
    # The link is signed: no Cloud credential goes to the storage.
    assert "authorization" not in storage.headers
    assert [path for _, path in cloud.routes()][-1].endswith("/download")


def test_dump_of_a_named_snapshot_with_its_files_writes_the_whole_archive(
    tmp_path: Path,
) -> None:
    cloud = FakeCloud()
    cloud.on("GET", f"{ADMIN_BASE}/data-exports/{EXPORT_ID}/download", cloud.download)
    output = tmp_path / "agent.tar"

    result = run(
        cloud,
        "dump",
        "--application",
        AGENT,
        "--organization",
        "org_other",
        "--snapshot",
        EXPORT_ID,
        "--include-files",
        "-o",
        str(output),
        storage=Storage(),
    )

    assert output.read_bytes() == ARCHIVE
    assert result["result"]["content"] == "archive"
    assert result["result"]["snapshot_taken"] is False
    assert cloud.routes() == [("GET", f"{ADMIN_BASE}/data-exports/{EXPORT_ID}/download")]


@pytest.mark.parametrize("include_files", [False, True])
def test_a_dump_whose_size_differs_from_clouds_record_writes_nothing(
    tmp_path: Path, include_files: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud = FakeCloud()
    # A database shorter than Cloud recorded, in an archive cut short.
    short = archive_bytes(database=DATABASE[:-10])[:-4096]
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}/download", cloud.download)
    output = tmp_path / "agent.pgdump"
    argv = ["dump", "--application", AGENT, "--snapshot", EXPORT_ID, "-o", str(output)]

    with pytest.raises(CloudApiError) as raised:
        run(cloud, *argv, *(["--include-files"] if include_files else []), storage=Storage(short))

    assert failure(raised.value, capsys)["category"] == "database_dump_incomplete"
    assert list(tmp_path.iterdir()) == []


def test_dump_refuses_an_existing_file_before_taking_a_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud = FakeCloud()
    output = tmp_path / "agent.pgdump"
    output.write_bytes(b"keep")

    with pytest.raises(cloud_cli.CloudCommandError) as raised:
        run(cloud, "dump", "--application", AGENT, "-o", str(output))

    assert raised.value.category == "output_exists"
    assert cloud.routes() == []
    assert output.read_bytes() == b"keep"


def test_a_storage_refusal_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud = FakeCloud()
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}/download", cloud.download)
    output = tmp_path / "agent.pgdump"

    with pytest.raises(CloudApiError) as raised:
        run(
            cloud,
            "dump",
            "--application",
            AGENT,
            "--snapshot",
            EXPORT_ID,
            "-o",
            str(output),
            storage=Storage(b"<Error><Code>AccessDenied</Code></Error>", status=403),
        )

    error = failure(raised.value, capsys)
    assert error["category"] == "database_download_failed"
    assert "HTTP 403" in error["message"]
    assert list(tmp_path.iterdir()) == []


def test_restore_of_a_running_agent_passes_clouds_refusal_with_the_way_on(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on(
        "POST",
        f"{BASE}/data-imports",
        refusal(409, "target_not_stopped", "Stop the Agent's service first."),
    )

    with pytest.raises(CloudApiError) as raised:
        run(cloud, "restore", "--application", AGENT, "--snapshot", EXPORT_ID)

    error = failure(raised.value, capsys)
    assert error["code"] == "target_not_stopped"
    assert "Stop the Agent's service first." in error["message"]
    assert "Pass --stop" in error["message"]
    assert cloud.requests[-1][2] == {"export_id": EXPORT_ID, "overwrite": True}


def test_restore_stop_stops_the_agent_restores_and_starts_it_again(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on(
        "POST",
        f"{BASE}/data-imports",
        refusal(409, "target_not_stopped", "Stop the Agent's service first."),
        restore_record("queued"),
    )
    cloud.on("DELETE", f"{BASE}/service", {"status": "deleting"})
    cloud.on("GET", f"{BASE}/data-imports/{IMPORT_ID}", restore_record("succeeded"))
    cloud.on("GET", BASE, {"id": AGENT, "current_deployment_id": RELEASE_ID})
    cloud.on("PUT", f"{BASE}/service", {"status": "deploying", "deployment_id": RELEASE_ID})
    cloud.on(
        "GET",
        f"{BASE}/service",
        {"status": "stopped"},
        {"status": "deploying", "deployment_id": RELEASE_ID},
        {"status": "running", "deployment_id": RELEASE_ID},
    )
    cloud.on("GET", f"{BASE}/deployments/{RELEASE_ID}", {"id": RELEASE_ID, "status": "promoted"})

    result = run(cloud, "restore", "--application", AGENT, "--snapshot", EXPORT_ID, "--stop")

    routes = cloud.routes()
    assert routes[:5] == [
        ("POST", f"{BASE}/data-imports"),
        ("DELETE", f"{BASE}/service"),
        ("GET", f"{BASE}/service"),
        ("POST", f"{BASE}/data-imports"),
        ("GET", f"{BASE}/data-imports/{IMPORT_ID}"),
    ]
    # Started again only once the restore succeeded, on its selected Release.
    assert routes[5:7] == [("GET", BASE), ("PUT", f"{BASE}/service")]
    assert routes[-1] == ("GET", f"{BASE}/service")
    assert result["result"]["safety_snapshot_id"] == SAFETY_ID
    assert result["result"]["stopped"] is True
    assert result["result"]["service"]["status"] == "running"
    assert SAFETY_ID in capsys.readouterr().err
    text = parse("restore", "--application", AGENT, "--snapshot", EXPORT_ID)._cloud_render(result)
    assert f"before: {SAFETY_ID}" in text


def test_a_failed_restore_after_stop_leaves_the_agent_stopped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on(
        "POST",
        f"{BASE}/data-imports",
        refusal(409, "target_not_stopped", "Stop the Agent's service first."),
        restore_record("queued"),
    )
    cloud.on("DELETE", f"{BASE}/service", {"status": "stopped"})
    failed = restore_record(
        "failed", error={"code": "database_restore_failed", "message": "pg_restore failed."}
    )
    cloud.on("GET", f"{BASE}/data-imports/{IMPORT_ID}", failed)

    with pytest.raises(CloudApiError) as raised:
        run(cloud, "restore", "--application", AGENT, "--snapshot", EXPORT_ID, "--stop")

    assert ("PUT", f"{BASE}/service") not in cloud.routes()
    assert "service redeploy --application my-agent" in capsys.readouterr().err
    assert failure(raised.value, capsys)["code"] == "database_restore_failed"


def test_restore_stop_is_refused_for_another_organizations_agent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()

    with pytest.raises(CloudApiError) as raised:
        run(
            cloud,
            "restore",
            "--application",
            AGENT,
            "--organization",
            "org_other",
            "--snapshot",
            EXPORT_ID,
            "--stop",
        )

    assert failure(raised.value, capsys)["category"] == "invalid_input"
    assert cloud.requests == []


def test_query_prints_the_rows_as_a_table() -> None:
    cloud = FakeCloud()
    answer = {
        "statement_id": STATEMENT_ID,
        "mode": "read",
        "command": "SELECT 2",
        "columns": [{"name": "id", "type": "text"}, {"name": "note", "type": "text"}],
        "rows": [["s1", "first"], ["s2", None]],
        "row_count": 2,
        "truncated": True,
        "statement_timeout_ms": 29990,
        "max_bytes": 1000,
    }
    cloud.on("POST", f"{BASE}/database/query", answer)
    sql = "SELECT id, note FROM cayu_sessions"

    result = run(cloud, "query", "--application", AGENT, sql, "--max-bytes", "1000")

    assert cloud.requests[-1][2] == {"sql": sql, "write": False, "max_bytes": 1000}
    assert result == {"operation": "database.query", "result": answer}
    text = parse("query", "--application", AGENT, sql)._cloud_render(result)
    assert text.splitlines() == [
        "id  note",
        "s1  first",
        "s2  NULL",
        "(2 rows; SELECT 2)",
        "Cut at 1000 bytes: only the first rows are shown.",
    ]


def test_a_write_needs_its_confirmation_and_says_it_is_recorded(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    sql = "DELETE FROM app_notes WHERE id = 's1'"

    with pytest.raises(CloudApiError) as raised:
        run(cloud, "query", "--application", AGENT, sql, "--write")
    assert failure(raised.value, capsys)["category"] == "invalid_input"
    with pytest.raises(CloudApiError):
        run(cloud, "query", "--application", AGENT, sql, "--yes-write")
    assert cloud.routes() == []

    answer = {
        "statement_id": STATEMENT_ID,
        "mode": "write",
        "command": "DELETE 1",
        "columns": [],
        "rows": [],
        "row_count": 1,
        "truncated": False,
    }
    cloud.on("POST", f"{BASE}/database/query", answer)
    result = run(cloud, "query", "--application", AGENT, sql, "--write", "--yes-write")

    assert cloud.requests[-1][2] == {"sql": sql, "write": True}
    assert "records it" in capsys.readouterr().err
    text = parse("query", "--application", AGENT, sql)._cloud_render(result)
    assert f"Committed; Cayu Cloud recorded it as {STATEMENT_ID}." in text


def test_a_refused_statement_names_its_record_and_sqlstate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on(
        "POST",
        f"{BASE}/database/query",
        refusal(
            400,
            "read_only",
            "cannot execute DELETE in a read-only transaction",
            sqlstate="25006",
            statement_id=STATEMENT_ID,
        ),
    )

    with pytest.raises(CloudApiError) as raised:
        run(cloud, "query", "--application", AGENT, "DELETE FROM app_notes")

    error = failure(raised.value, capsys)
    assert (error["code"], error["sqlstate"], error["statement_id"]) == (
        "read_only",
        "25006",
        STATEMENT_ID,
    )
    assert "read-only transaction" in error["message"]


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "read_only"),
        (400, "statement_failed"),
        (400, "statement_invalid"),
        (400, "statement_not_supported"),
        (400, "statement_timeout"),
        (409, "builtin_agent"),
        (409, "export_in_use"),
        (409, "export_not_finished"),
        (503, "agent_database_queries_unavailable"),
        (503, "agent_database_unavailable"),
        (503, "statement_not_recorded"),
        (504, "statement_timeout"),
    ],
)
def test_the_database_routes_refusals_keep_their_code_and_message(status: int, code: str) -> None:
    error = refusal(status, code, "Cloud's own reason.")

    assert error.code == code
    assert "Cloud's own reason." in str(error)


@pytest.mark.parametrize(
    ("argv", "method", "path", "status"),
    [
        (["query", "SELECT 1"], "POST", f"{BASE}/database/query", 404),
        (["statements"], "GET", f"{BASE}/database/statements", 404),
        (["delete-snapshot", EXPORT_ID], "DELETE", f"{BASE}/data-exports/{EXPORT_ID}", 405),
    ],
)
def test_a_cloud_without_the_routes_says_so(
    argv: list[str], method: str, path: str, status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud = FakeCloud()
    cloud.on(method, path, _rejection(httpx.Response(status, json={"detail": "Not Found"})))

    with pytest.raises(CloudApiError) as raised:
        run(cloud, *argv, "--application", AGENT)

    error = failure(raised.value, capsys)
    assert error["category"] == "database_commands_unsupported"
    assert error["message"].startswith("This Cayu Cloud can't")


def test_statements_lists_the_record() -> None:
    cloud = FakeCloud()
    item = {
        "id": STATEMENT_ID,
        "mode": "read",
        "statement": "SELECT id\n  FROM cayu_sessions",
        "requested_by": "user:usr_example",
        "authority": "organization_admin",
        "requested_at": "2026-01-01T00:00:00Z",
        "outcome": "succeeded",
    }
    cloud.on("GET", f"{BASE}/database/statements", {"items": [item]})

    result = run(cloud, "statements", "--application", AGENT)

    assert result == {"operation": "database.statements", "result": {"items": [item]}}
    assert cloud.routes() == [("GET", f"{BASE}/database/statements")]
    text = parse("statements", "--application", AGENT)._cloud_render(result)
    assert "SELECT id FROM cayu_sessions" in text


@pytest.mark.parametrize("argv", [["query", "SELECT 1"], ["statements"]])
def test_query_and_statements_take_no_other_organization(
    argv: list[str],
) -> None:
    with pytest.raises(cloud_cli.CloudCommandError) as raised:
        parse(*argv, "--application", AGENT, "--organization", "org_other")

    assert str(raised.value) == "unrecognized arguments: --organization org_other"


@pytest.mark.parametrize(
    "argv",
    [
        ["snapshot"],
        ["snapshots"],
        ["delete-snapshot", EXPORT_ID],
        ["dump", "-o", "agent.pgdump"],
        ["restore", "--snapshot", EXPORT_ID],
    ],
)
def test_the_other_commands_still_name_another_organizations_agent(argv: list[str]) -> None:
    arguments = parse(*argv, "--application", AGENT, "--organization", "org_other")

    assert arguments.organization == "org_other"


def test_a_refused_restore_after_stop_names_how_to_start_the_agent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on(
        "POST",
        f"{BASE}/data-imports",
        refusal(409, "target_not_stopped", "Stop the Agent's service first."),
        refusal(409, "target_not_stopped", "Stop the Agent's service first."),
    )
    cloud.on("DELETE", f"{BASE}/service", {"status": "stopped"})

    with pytest.raises(CloudApiError) as raised:
        run(cloud, "restore", "--application", AGENT, "--snapshot", EXPORT_ID, "--stop")

    assert "service redeploy --application my-agent" in capsys.readouterr().err
    error = failure(raised.value, capsys)
    assert "still stopping" in error["message"]
    assert "Pass --stop" not in error["message"]


def test_a_wait_that_runs_out_names_the_command_that_follows_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud = FakeCloud()
    cloud.on("POST", f"{BASE}/data-exports", export("queued"))
    cloud.on("GET", f"{BASE}/data-exports/{EXPORT_ID}", export("running"))
    arguments = parse(
        "snapshot", "--application", AGENT, "--wait-seconds", "2", "--poll-seconds", "1"
    )

    with pytest.raises(CloudApiError) as raised:
        cloud_cli._database(
            arguments,
            client=cloud,  # ty: ignore[invalid-argument-type]
            sleep=lambda _: None,
            monotonic=iter([0.0, 1.0, 3.0]).__next__,
        )

    assert cloud_cli._cloud_failure(raised.value, render=arguments._cloud_render_failure) == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"Follow it with: cayu cloud applications export-status {AGENT} {EXPORT_ID}"
    )
