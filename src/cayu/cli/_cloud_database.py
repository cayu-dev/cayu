"""`cayu cloud database`: snapshot, dump, restore and query an Agent's database through Cloud.

A snapshot is one of the Agent's data exports (`cayu cloud applications export`): its
PostgreSQL database, dumped by Cayu Cloud as the Agent's own role, and its ``/data`` files, in
one archive in the install's storage, kept until it is deleted. ``snapshot`` takes one and
waits until it is stored, ``snapshots`` lists them and ``delete-snapshot`` removes one.

``dump`` takes a snapshot (or uses ``--snapshot``), asks Cloud for a short-lived link to its
archive and streams it, writing only the database member (a ``pg_dump --format=custom`` file
for ``pg_restore``) to ``--output``. The archive holds its manifest, then the database, then
the files, so the download stops once the database is written and the files are never fetched;
``--include-files`` writes the whole archive instead. Each size is checked against what Cloud
recorded.

``restore`` imports a snapshot into the Agent with ``overwrite``; Cloud first takes a snapshot
of what the Agent holds (``snapshot_export_id`` on the import), so restoring that one undoes
it. Cloud restores only a stopped Agent (``target_not_stopped``): ``--stop`` deletes its
service the way `cayu cloud service destroy` does, restores, and publishes its selected Release
again once the restore succeeded.

``query`` runs one SQL statement through Cloud as the Agent's role, read-only; ``--write`` with
``--yes-write`` runs it read-write and commits it. Cloud records every statement and who ran
it, which ``statements`` lists. No database credential reaches this machine.

An Organization admin works on its own Agents; a Cayu platform administrator names any
Organization's Agent with ``--organization``, except for ``query`` and ``statements``, which
Cloud serves only in the Agent's own Organization. Cloud's refusals come through with their code
and message, a query's with its ``statement_id`` and ``sqlstate``; a Cloud without these routes
is reported as ``database_commands_unsupported``.
"""

from __future__ import annotations

import argparse
import io
import re
import shlex
import sys
import tarfile
import time
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from cayu.cli._cloud_api import (
    _DOWNLOAD_CHUNK_BYTES,
    CloudApiClient,
    CloudApiError,
    _is_loopback,
    _transport_error,
)
from cayu.cli._cloud_data import _refuse_existing, _write
from cayu.cli._cloud_data_transfers import (
    _DEFAULT_POLL_SECONDS,
    _DEFAULT_WAIT_SECONDS,
    Kind,
    _items,
    _transfer,
    agent_path,
    wait_for_transfer,
)
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

# The archive Cloud's download serves, and the member that holds the database dump.
ARCHIVE_FORMAT = "cayu.agent-data-export/v1"
_MANIFEST_MEMBER = "manifest.json"
_DATABASE_MEMBER = "database.pgdump"
_STATEMENT_ID = re.compile(r"dbs_[0-9a-f]{24}")
_SQLSTATE = re.compile(r"[0-9A-Z]{5}")
_STATEMENT_SHOWN = 80
_ORGANIZATION_HELP = (
    "The Agent's Organization, for a Cayu platform administrator working on another "
    "Organization's Agent (the exact Agent slug then). Without it, the selected Organization's."
)


class DatabaseRefusalError(CloudApiError):
    """Cloud's refusal, with what it says about the statement and the next step."""

    def __init__(
        self, refusal: CloudApiError, *, details: dict[str, str], hint: str | None
    ) -> None:
        super().__init__(
            refusal.category,
            str(refusal) if hint is None else f"{refusal} {hint}",
            status_code=refusal.status_code,
            detail=refusal.detail,
            code=refusal.code,
            body=refusal.body,
        )
        self.details: dict[str, object] = dict(details)


def add_database_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    seconds: Callable[[str], float],
) -> None:
    database = commands.add_parser(
        "database",
        help="Snapshot, dump, restore and query an Agent's database.",
        description=(
            "Snapshot, dump, restore and query the Agent's PostgreSQL database (the Runtime's "
            "tables and its own) through Cayu Cloud, with no database credential on this "
            "machine. Needs an organization administrator, or a platform administrator with "
            "--organization (not for query and statements)."
        ),
    )
    actions = database.add_subparsers(dest="database_command", required=True)

    def agent(
        parser: argparse.ArgumentParser, render: Callable[..., str], *, organization: bool
    ) -> None:
        parser.add_argument("--application", required=True, help=APPLICATION_HELP)
        if organization:
            parser.add_argument("--organization", help=_ORGANIZATION_HELP)
        else:
            # Cloud serves these only in the Agent's own Organization.
            parser.set_defaults(organization=None)
        add_output_argument(parser, render, failure=render_failure)
        parser.set_defaults(_cloud_preflight=_check_agent_home)

    def waits(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--poll-seconds", type=seconds, default=_DEFAULT_POLL_SECONDS)
        parser.add_argument("--wait-seconds", type=seconds, default=_DEFAULT_WAIT_SECONDS)

    snapshot = actions.add_parser(
        "snapshot",
        description=(
            "Take a snapshot of the Agent's database and /data files, kept in the install's "
            "storage until deleted, and wait until it is stored. A snapshot of a running Agent "
            "is consistent within its database; files written meanwhile may be newer or older."
        ),
    )
    agent(snapshot, render_snapshot, organization=True)
    snapshot.add_argument("--no-wait", action="store_true", help="Return once queued.")
    waits(snapshot)
    snapshots = actions.add_parser(
        "snapshots",
        description=(
            "List the Agent's snapshots, newest first, including the ones a restore took first."
        ),
    )
    agent(snapshots, render_snapshots, organization=True)
    snapshots.add_argument(
        "--limit", type=_positive, help="At most this many (Cloud's default and bound)."
    )
    delete = actions.add_parser(
        "delete-snapshot",
        description="Delete a finished snapshot that no restore is using, archive and record.",
    )
    delete.add_argument("snapshot_id", metavar="SNAPSHOT_ID")
    agent(delete, render_deleted, organization=True)
    dump = actions.add_parser(
        "dump",
        description=(
            "Take a snapshot (or use --snapshot) and write its database to --output as a "
            "pg_dump custom-format file for pg_restore. Only the database is downloaded; "
            "--include-files writes the whole archive (manifest, database and /data files)."
        ),
    )
    agent(dump, render_dump, organization=True)
    dump.add_argument("--output", "-o", type=Path, required=True, help="The file to write.")
    dump.add_argument("--snapshot", metavar="SNAPSHOT_ID", help="Dump this snapshot.")
    dump.add_argument(
        "--include-files", action="store_true", help="Write the whole archive, /data included."
    )
    dump.add_argument("--force", action="store_true", help="Replace an existing file.")
    waits(dump)
    restore = actions.add_parser(
        "restore",
        description=(
            "Replace the Agent's database and /data files with a snapshot's. Cloud first takes "
            "a snapshot of what the Agent holds (safety_snapshot_id); restoring it undoes this. "
            "Cloud restores only a stopped Agent: --stop deletes its service (as `service "
            "destroy` does), restores, and publishes its selected Release again."
        ),
    )
    agent(restore, render_restore, organization=True)
    restore.add_argument("--snapshot", required=True, metavar="SNAPSHOT_ID")
    restore.add_argument(
        "--stop",
        action="store_true",
        help="Stop a running Agent first and start it again after the restore.",
    )
    waits(restore)
    query = actions.add_parser(
        "query",
        description=(
            "Run one SQL statement on the Agent's database as its own role, read-only, and "
            "print the rows. Cayu Cloud records every statement and who ran it (`database "
            "statements`). --write with --yes-write runs it read-write and commits it."
        ),
    )
    query.add_argument("sql", metavar="SQL", help="One statement.")
    agent(query, render_query, organization=False)
    query.add_argument(
        "--max-bytes",
        type=_positive,
        help="Return at most this many bytes of rows (Cloud's own bound by default).",
    )
    query.add_argument(
        "--write",
        action="store_true",
        help="Break glass: run the statement read-write and commit it. Needs --yes-write.",
    )
    query.add_argument(
        "--yes-write",
        action="store_true",
        help="Confirm --write: the statement changes the Agent's database for good.",
    )
    statements = actions.add_parser(
        "statements",
        description="List the statements run on the Agent's database, newest first.",
    )
    agent(statements, render_statements, organization=False)
    statements.add_argument(
        "--limit", type=_positive, help="At most this many (Cloud's default and bound)."
    )


def database_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    stop_service: Callable[[], object],
    start_service: Callable[[], dict[str, Any]],
    validate_wait: Callable[[float, float], None],
    transient: Callable[[CloudApiError], bool],
    recovery_arguments: Sequence[str] = (),
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    http: httpx.Client | None = None,
) -> dict[str, Any]:
    """``stop_service`` and ``start_service`` stop and start the Agent for ``restore --stop``;
    ``http`` is the client the archive is downloaded with (a new one by default)."""

    action = str(arguments.database_command)
    run = _Run(
        arguments=arguments,
        client=client,
        application_id=application_id,
        base=agent_path(application_id, arguments.organization),
        validate_wait=validate_wait,
        transient=transient,
        recovery_arguments=tuple(recovery_arguments),
        sleep=sleep,
        monotonic=monotonic,
    )
    operation = f"database.{action}"
    if action == "snapshot":
        return {"operation": operation, "result": run.snapshot(wait=not arguments.no_wait)}
    if action == "snapshots":
        listed = run.send("GET", run.exports, "list an Agent's snapshots", query=_page(arguments))
        return {"operation": operation, "result": _items(listed)}
    if action == "delete-snapshot":
        run.send("DELETE", run.export(arguments.snapshot_id), "delete an Agent's snapshot")
        return {"operation": operation, "result": {"deleted": arguments.snapshot_id}}
    if action == "dump":
        return {"operation": operation, "result": run.dump(http)}
    if action == "restore":
        return {"operation": operation, "result": run.restore(stop_service, start_service)}
    if action == "query":
        return {"operation": operation, "result": run.query()}
    listed = run.send(
        "GET",
        f"{run.base}/database/statements",
        "list an Agent's statements",
        query=_page(arguments),
    )
    items = listed.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError("api_response_invalid", "The statement list is invalid.")
    return {"operation": operation, "result": {"items": items}}


@dataclass(frozen=True)
class _Run:
    arguments: argparse.Namespace
    client: CloudApiClient
    application_id: str
    base: str
    validate_wait: Callable[[float, float], None]
    transient: Callable[[CloudApiError], bool]
    recovery_arguments: tuple[str, ...]
    sleep: Callable[[float], None]
    monotonic: Callable[[], float]

    @property
    def exports(self) -> str:
        return f"{self.base}/data-exports"

    def export(self, export_id: str) -> str:
        return f"{self.exports}/{quote(export_id, safe='')}"

    def send(
        self,
        method: str,
        path: str,
        what: str,
        *,
        payload: dict[str, object] | None = None,
        query: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        try:
            return self.client.request(method, path, payload=payload, query=query)
        except CloudApiError as exc:
            raise _refusal(exc, what, self.hint(exc)) from None

    def hint(self, exc: CloudApiError) -> str | None:
        if exc.code != "target_not_stopped":
            return None
        if self.arguments.organization:
            return "Stop it in its Organization (`cayu cloud service destroy`) and restore again."
        if self.arguments.stop:
            return "Its service is still stopping; run the command again in a minute."
        return "Pass --stop to stop it, restore, and start it again."

    def status_command(self, kind: Kind, transfer_id: str) -> list[str]:
        organization = self.arguments.organization
        return [
            "cayu",
            "cloud",
            *self.recovery_arguments,
            "applications",
            f"{kind}-status",
            self.application_id,
            transfer_id,
            *(("--organization", organization) if organization else ()),
        ]

    def wait(self, kind: Kind, path: str, transfer: dict[str, Any]) -> dict[str, Any]:
        return wait_for_transfer(
            self.client,
            path,
            transfer,
            kind=kind,
            status_command=self.status_command(kind, str(transfer["id"])),
            poll_seconds=self.arguments.poll_seconds,
            wait_seconds=self.arguments.wait_seconds,
            transient=self.transient,
            sleep=self.sleep,
            monotonic=self.monotonic,
        )

    def snapshot(self, *, wait: bool) -> dict[str, Any]:
        if wait:
            self.validate_wait(self.arguments.poll_seconds, self.arguments.wait_seconds)
        created = _transfer(self.send("POST", self.exports, "snapshot an Agent's database"))
        if not wait:
            return created
        return self.wait("export", self.export(str(created["id"])), created)

    def dump(self, http: httpx.Client | None) -> dict[str, Any]:
        arguments = self.arguments
        output: Path = arguments.output
        _refuse_existing(output, force=arguments.force)
        snapshot_id = arguments.snapshot
        if snapshot_id is None:
            snapshot_id = str(self.snapshot(wait=True)["id"])
        link = _Link.read(
            self.send("GET", f"{self.export(snapshot_id)}/download", "download an Agent's snapshot")
        )
        chunks = _streamed(link, http, timeout=self.client.timeout_seconds)
        parts = _whole(link, chunks) if arguments.include_files else _database(link, chunks)
        written = _write(output, parts, force=arguments.force)
        return {
            "snapshot_id": snapshot_id,
            "snapshot_taken": arguments.snapshot is None,
            "output": str(output),
            "content": "archive" if arguments.include_files else "database",
            "bytes": written,
        }

    def restore(
        self, stop_service: Callable[[], object], start_service: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        arguments = self.arguments
        if arguments.stop and arguments.organization:
            raise CloudApiError(
                "invalid_input",
                "--stop works on your own Organization's Agents; stop another Organization's "
                "Agent in that Organization first.",
            )
        self.validate_wait(arguments.poll_seconds, arguments.wait_seconds)
        imports = f"{self.base}/data-imports"
        payload: dict[str, object] = {"export_id": arguments.snapshot, "overwrite": True}
        stopped = False
        try:
            try:
                created = self.client.request("POST", imports, payload=payload)
            except CloudApiError as exc:
                if exc.code != "target_not_stopped" or not arguments.stop:
                    raise _refusal(exc, "restore an Agent's snapshot", self.hint(exc)) from None
                _notice("The Agent is running; deleting its service to restore it.")
                # From here on the Agent may be down, whatever fails.
                stopped = True
                stop_service()
                created = self.send("POST", imports, "restore an Agent's snapshot", payload=payload)
            created = _transfer(created)
            restored = self.wait(
                "import", f"{imports}/{quote(str(created['id']), safe='')}", created
            )
        except CloudApiError:
            if stopped:
                _notice(
                    "The Agent stays stopped. Once the restore is sorted out, start it with "
                    f"`{self.start_command()}`."
                )
            raise
        result: dict[str, Any] = {
            "import": restored,
            "safety_snapshot_id": restored.get("snapshot_export_id"),
            "stopped": stopped,
        }
        if stopped:
            _notice(
                f"Restored snapshot {arguments.snapshot}; Cloud's snapshot of what the Agent "
                f"held first is {result['safety_snapshot_id']}. Starting the Agent again."
            )
            result["service"] = start_service()
        return result

    def start_command(self) -> str:
        return shlex.join(
            [
                "cayu",
                "cloud",
                *self.recovery_arguments,
                "service",
                "redeploy",
                "--application",
                self.application_id,
            ]
        )

    def query(self) -> dict[str, Any]:
        arguments = self.arguments
        if arguments.write != arguments.yes_write:
            raise CloudApiError(
                "invalid_input",
                "--write commits the statement to the Agent's database for good; pass "
                "--yes-write with it to confirm."
                if arguments.write
                else "--yes-write confirms --write; pass both to write.",
            )
        payload: dict[str, object] = {"sql": arguments.sql, "write": bool(arguments.write)}
        if arguments.max_bytes is not None:
            payload["max_bytes"] = arguments.max_bytes
        if arguments.write:
            _notice(
                "Break-glass write: the statement runs read-write and commits. Cayu Cloud "
                "records it and who ran it."
            )
        answer = self.send(
            "POST", f"{self.base}/database/query", "query an Agent's database", payload=payload
        )
        columns = answer.get("columns")
        rows = answer.get("rows")
        if (
            not isinstance(columns, list)
            or not all(isinstance(column, dict) for column in columns)
            or not isinstance(rows, list)
            or not all(isinstance(row, list) and len(row) == len(columns) for row in rows)
        ):
            raise CloudApiError("api_response_invalid", "The query's answer is invalid.")
        return answer


@dataclass(frozen=True)
class _Link:
    """Cloud's answer to a download: where the archive is and the sizes it recorded."""

    url: str
    headers: dict[str, str]
    size_bytes: int
    database_bytes: int

    @classmethod
    def read(cls, answer: Mapping[str, Any]) -> _Link:
        archive_format = answer.get("format")
        if archive_format != ARCHIVE_FORMAT or answer.get("database_member") != _DATABASE_MEMBER:
            raise CloudApiError(
                "database_dump_unsupported",
                f"Cayu Cloud serves a snapshot archive this CLI can't read "
                f"({_cell(archive_format)}); update Cayu and try again.",
            )
        download = answer.get("download")
        download = download if isinstance(download, Mapping) else {}
        url, headers = download.get("url"), download.get("headers", {})
        size_bytes, database_bytes = answer.get("size_bytes"), answer.get("database_bytes")
        if (
            download.get("method") != "GET"
            or not isinstance(url, str)
            or not _fetchable(url)
            or not isinstance(headers, Mapping)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items())
            or type(size_bytes) is not int
            or type(database_bytes) is not int
            or not 0 <= database_bytes <= size_bytes
        ):
            raise CloudApiError("api_response_invalid", "The snapshot's download is invalid.")
        return cls(url, dict(headers), size_bytes, database_bytes)


def _fetchable(url: str) -> bool:
    parsed = urlsplit(url)
    return bool(parsed.netloc) and (
        parsed.scheme == "https" or (parsed.scheme == "http" and _is_loopback(parsed.hostname))
    )


def _streamed(
    link: _Link, http: httpx.Client | None, *, timeout: float
) -> Generator[bytes, None, None]:
    """The archive's bytes as they arrive. The link is signed: no Cloud credential is sent.
    Closing this stops the download."""

    owned = http is None
    client = httpx.Client(timeout=timeout, follow_redirects=False) if http is None else http
    try:
        with client.stream("GET", link.url, headers=link.headers) as response:
            if not 200 <= response.status_code < 300:
                raise CloudApiError(
                    "database_download_failed",
                    f"The install's storage answered the snapshot's download with HTTP "
                    f"{response.status_code}; nothing was written. Run the command again for "
                    "a new link.",
                    status_code=response.status_code,
                )
            yield from response.iter_bytes(_DOWNLOAD_CHUNK_BYTES)
    except httpx.RequestError as exc:
        raise CloudApiError(
            "database_download_failed",
            "The snapshot's download from the install's storage failed "
            f"({_transport_error(exc).replace('_', ' ')}); nothing was written.",
            transport_error=_transport_error(exc),
        ) from None
    finally:
        if owned:
            client.close()


def _whole(link: _Link, chunks: Iterator[bytes]) -> Iterator[bytes]:
    written = 0
    for chunk in chunks:
        written += len(chunk)
        if written > link.size_bytes:
            raise _size_mismatch("archive", link.size_bytes)
        yield chunk
    if written != link.size_bytes:
        raise _size_mismatch("archive", link.size_bytes)


def _database(link: _Link, chunks: Generator[bytes, None, None]) -> Iterator[bytes]:
    """The database member's bytes, read from the streamed archive, which is then closed:
    the files after it are never downloaded."""

    try:
        with tarfile.open(fileobj=_Body(chunks), mode="r|") as archive:
            manifest, member = archive.next(), archive.next()
            if (
                manifest is None
                or manifest.name != _MANIFEST_MEMBER
                or member is None
                or member.name != _DATABASE_MEMBER
                or not member.isfile()
            ):
                raise CloudApiError(
                    "database_dump_invalid",
                    "The snapshot's archive doesn't start with its manifest and database; "
                    "nothing was written.",
                )
            if member.size != link.database_bytes:
                raise _size_mismatch("database", link.database_bytes)
            body = archive.extractfile(member)
            if body is None:
                raise _size_mismatch("database", link.database_bytes)
            written = 0
            while chunk := body.read(_DOWNLOAD_CHUNK_BYTES):
                written += len(chunk)
                yield chunk
            if written != link.database_bytes:
                raise _size_mismatch("database", link.database_bytes)
    except tarfile.TarError:
        raise CloudApiError(
            "database_dump_invalid", "The snapshot's archive can't be read; nothing was written."
        ) from None
    finally:
        chunks.close()


class _Body(io.RawIOBase):
    """The streamed archive as the file `tarfile` reads, pulling parts only as it needs them."""

    def __init__(self, chunks: Iterator[bytes]) -> None:
        self._chunks = chunks
        self._pending = b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        while not self._pending:
            part = next(self._chunks, None)
            if part is None:
                return 0
            self._pending = part
        size = min(len(buffer), len(self._pending))
        buffer[:size] = self._pending[:size]
        self._pending = self._pending[size:]
        return size


def _size_mismatch(what: str, expected: int) -> CloudApiError:
    return CloudApiError(
        "database_dump_incomplete",
        f"The snapshot's {what} isn't the {expected} bytes Cayu Cloud recorded; nothing was "
        "written. Run the command again.",
    )


def _refusal(exc: CloudApiError, what: str, hint: str | None) -> CloudApiError:
    """Cloud's refusal, with a route this Cloud doesn't serve said plainly."""

    if exc.category != "api_request_rejected":
        return exc
    if exc.status_code == 405 or (exc.status_code == 404 and exc.code is None):
        # The Agent was resolved first, so a 404 without Cloud's code means no such route.
        return CloudApiError(
            "database_commands_unsupported",
            f"This Cayu Cloud can't {what} yet.",
            status_code=exc.status_code,
        )
    body = exc.body if isinstance(exc.body, Mapping) else {}
    details = {
        key: value
        for key, pattern in (("statement_id", _STATEMENT_ID), ("sqlstate", _SQLSTATE))
        if isinstance(value := body.get(key), str) and pattern.fullmatch(value)
    }
    if not details and hint is None:
        return exc
    return DatabaseRefusalError(exc, details=details, hint=hint)


def _notice(message: str) -> None:
    print(f"cayu cloud: {message}", file=sys.stderr, flush=True)


def _page(arguments: argparse.Namespace) -> dict[str, str] | None:
    return None if arguments.limit is None else {"limit": str(arguments.limit)}


def _positive(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return number


def render_failure(error: Mapping[str, Any]) -> str:
    """The error's message, and the command that follows what Cloud still runs."""

    lines = [f"Error: {error['message']}"]
    commands = error.get("commands")
    if isinstance(commands, Mapping):
        lines.extend(
            f"Follow it with: {command}"
            for command in commands.values()
            if isinstance(command, str)
        )
    return "\n".join(lines)


def _check_agent_home(arguments: argparse.Namespace) -> None:
    """A command that changes the Agent, or takes its data out, is checked against where this
    machine knows the Agent deploys, as `service destroy` is; a platform administrator naming
    another Organization's Agent acts on that one and is not."""

    action = arguments.database_command
    changes = action in {"snapshot", "delete-snapshot", "dump", "restore"} or (
        action == "query" and arguments.write
    )
    arguments._cloud_change = "agent" if changes and not arguments.organization else None


def render_snapshot(output: Mapping[str, Any]) -> str:
    snapshot = output["result"]
    return f"Snapshot {_cell(snapshot['id'])}: {_snapshot_state(snapshot)}."


def render_snapshots(output: Mapping[str, Any]) -> str:
    rows = [
        (
            _cell(item["id"]),
            _cell(item.get("status")),
            _cell(item.get("requested_at")),
            _bytes(item.get("database_bytes")),
            _bytes(item.get("size_bytes")),
        )
        for item in output["result"]["items"]
    ]
    if not rows:
        return "No snapshots."
    return "\n".join(_table(("ID", "STATUS", "REQUESTED", "DATABASE", "ARCHIVE"), rows))


def render_deleted(output: Mapping[str, Any]) -> str:
    return f"Deleted snapshot {_cell(output['result']['deleted'])}."


def render_dump(output: Mapping[str, Any]) -> str:
    dump = output["result"]
    return (
        f"Wrote {_cell(dump['output'], limit=1024)} ({dump['bytes']} bytes): the "
        f"{dump['content']} of snapshot {_cell(dump['snapshot_id'])}."
    )


def render_restore(output: Mapping[str, Any]) -> str:
    restored = output["result"]
    lines = [
        f"Restored snapshot {_cell(restored['import'].get('source_export_id'))}.",
        f"Cloud's snapshot of what the Agent held before: {_cell(restored['safety_snapshot_id'])} "
        "(restore it to undo).",
    ]
    if restored["stopped"]:
        lines.append(f"The Agent's service: {_cell(restored['service'].get('status'))}.")
    return "\n".join(lines)


def render_query(output: Mapping[str, Any]) -> str:
    answer = output["result"]
    header = [_cell(column.get("name")) for column in answer["columns"]]
    rows = [["NULL" if value is None else _cell(value) for value in row] for row in answer["rows"]]
    lines = _table(header, rows) if header else []
    count = len(answer["rows"])
    lines.append(f"({count} row{'' if count == 1 else 's'}; {_cell(answer.get('command'))})")
    if answer.get("truncated"):
        lines.append(
            f"Cut at {_cell(answer.get('max_bytes'))} bytes: only the first rows are shown."
        )
    if answer.get("mode") == "write":
        lines.append(f"Committed; Cayu Cloud recorded it as {_cell(answer.get('statement_id'))}.")
    return "\n".join(lines)


def render_statements(output: Mapping[str, Any]) -> str:
    rows = [
        (
            _cell(item.get("requested_at")),
            _cell(item.get("mode")),
            _cell(item.get("outcome")),
            _cell(item.get("requested_by")),
            _cell(" ".join(str(item.get("statement", "")).split()), limit=_STATEMENT_SHOWN),
        )
        for item in output["result"]["items"]
    ]
    if not rows:
        return "No statements."
    return "\n".join(_table(("REQUESTED", "MODE", "OUTCOME", "BY", "STATEMENT"), rows))


def _snapshot_state(snapshot: Mapping[str, Any]) -> str:
    status = _cell(snapshot.get("status"))
    if snapshot.get("status") != "succeeded":
        return status
    return (
        f"{status}, database {_bytes(snapshot.get('database_bytes'))} bytes, archive "
        f"{_bytes(snapshot.get('size_bytes'))} bytes"
    )


def _bytes(value: object) -> str:
    return str(value) if type(value) is int else "-"
