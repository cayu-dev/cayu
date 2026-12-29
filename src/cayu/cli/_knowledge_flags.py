"""`cayu knowledge flags`, `confirm` and `edit`: review knowledge flags and settle them.

A knowledge flag says one exact revision of an entry may be out of date, and why
(``cayu.knowledge.flags``). These commands read flags beside the entries they name, from a
local store (``--sqlite``/``--postgres``, read-only) or a running agent's or Cayu Cloud
Agent's API, and settle them through the agent or on a local store:

- ``cayu knowledge flags list`` lists the flags that still need a person, oldest first;
- ``cayu knowledge flags show ENTRY_ID`` shows an entry's flags with the flagged revision's
  text beside the current one;
- ``cayu knowledge flags summary`` counts them in one call, for a status digest;
- ``cayu knowledge confirm ENTRY_ID --revision N`` says that revision is still correct;
- ``cayu knowledge edit ENTRY_ID --revision N`` publishes a new revision;
- ``cayu knowledge archive ENTRY_ID --reason TEXT`` retires the entry.

A flag on a revision that was edited or archived reads as settled at once; its notice stays
until whoever raised it resolves it, since each check owns its reason codes. Confirm and edit
follow the server's rules on a local store too (``cayu.knowledge._flag_settlement``).
An edit there resolves the question a recheck that couldn't tell asked about the revision
it leaves (``recheck_cannot_tell``) in the notice store.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Protocol, cast
from urllib.parse import quote

from cayu.cli._output import (
    OutputRefused,
    add_output_options,
    output_destination,
    print_table,
    terminal_safe,
)
from cayu.cli._read_targets import ReadTarget, add_read_target_options, run_read_command
from cayu.cli.knowledge import _bounded_int
from cayu.cli.store_targets import SessionStoreTarget
from cayu.knowledge._flag_views import MAX_LISTED_KNOWLEDGE_FLAGS

SCHEMA_VERSION = "1"
_OLDER_CAYU = "runs a Cayu without knowledge flags; deploy it with a newer Cayu."


def add_knowledge_flag_parsers(commands: Any) -> None:
    """Register ``flags``, ``confirm`` and ``edit`` under ``cayu knowledge``."""

    from cayu.cli._control_plane_actions import add_action_target_options
    from cayu.cli.knowledge import _revision

    flags = commands.add_parser(
        "flags",
        help="List, count and show knowledge flags: revisions that may be out of date.",
        description=(
            "A flag says one revision of a knowledge entry may be out of date, and why. "
            "Read flags from a local store (--sqlite, --postgres, or the project's store) or "
            "an agent (--server-url, --application NAME). Settle one with `cayu knowledge "
            "confirm` (still correct), `cayu knowledge edit` (a new revision) or `cayu "
            "knowledge archive` (retired). A flag on a revision that was edited or archived "
            "reads as settled at once."
        ),
    )
    flag_commands = flags.add_subparsers(dest="flags_command", required=True)

    listing = flag_commands.add_parser(
        "list",
        help="List the flags that still need a person, oldest first.",
        description=(
            "List open flags, oldest first: the entry and revision, the reason code, the "
            "flag's title and when it was raised. --include-confirmed adds the ones people "
            "confirmed, --include-settled every settled one (confirmed, about an edited, "
            "archived or removed entry, or resolved by whoever raised it)."
        ),
    )
    listing.add_argument("--namespace", help="Only flags on entries in this namespace.")
    listing.add_argument(
        "--entry",
        action="append",
        default=[],
        metavar="ENTRY_ID",
        help="Only flags on this entry; repeat for several.",
    )
    listing.add_argument(
        "--reason-code",
        action="append",
        default=[],
        metavar="CODE",
        help="Only flags with this reason code; repeat for several.",
    )
    listing.add_argument(
        "--include-confirmed", action="store_true", help="Also list confirmed flags."
    )
    listing.add_argument(
        "--include-settled", action="store_true", help="Also list every settled flag."
    )
    listing.add_argument(
        "--limit",
        type=_limit,
        default=100,
        help=f"Most flags to list, 1-{MAX_LISTED_KNOWLEDGE_FLAGS} (default: 100).",
    )
    add_read_target_options(listing)
    add_output_options(listing, formats=("table", "json"), default="table")

    show = flag_commands.add_parser(
        "show",
        help="Show an entry's flags, with the flagged revision's text beside the current one.",
        description=(
            "Show every flag on one entry, settled ones too: its reason, the check that raised "
            "it (when the agent registers that check), its title, text and evidence, when it "
            "was raised and who confirmed it, then the text of each flagged revision beside "
            "the current revision's. A flag about a revision that is no longer current says so."
        ),
    )
    show.add_argument("entry_id")
    show.add_argument("--revision", type=_revision, help="Only flags on this revision.")
    show.add_argument(
        "--reason-code",
        action="append",
        default=[],
        metavar="CODE",
        help="Only flags with this reason code; repeat for several.",
    )
    add_read_target_options(show)
    add_output_options(show, formats=("table", "json"), default="table")

    summary = flag_commands.add_parser(
        "summary",
        help="Count open flags and give the oldest one's age, in one call.",
        description=(
            "Count the flags that need a person and say when the oldest was raised and how "
            "long ago, with the confirmed ones and those settled by an edit or archive whose "
            "notice is not resolved yet. --json gives one document for a status digest."
        ),
    )
    summary.add_argument("--namespace", help="Only flags on entries in this namespace.")
    add_read_target_options(summary)
    add_output_options(summary, formats=("table", "json"), default="table")

    confirm = commands.add_parser(
        "confirm",
        help="Confirm a flagged knowledge entry is still correct.",
        description=(
            "Confirm revision --revision of the entry is still correct: record a confirmation "
            "of it in your name at the agent's (or this command's) time, and acknowledge its "
            "flags (or only those of --reason-code) with --reason. An entry with no flag is "
            "confirmed too. A confirmed flag stays confirmed when its check raises it again. "
            "Inspect it first with `cayu knowledge flags show ENTRY_ID`. Goes through the "
            "running agent's review permissions, or writes a local store (--sqlite, "
            "--postgres) as local:<your user name>."
            " `cayu knowledge show ENTRY_ID` then names you as last_confirmed_by."
        ),
    )
    confirm.add_argument("entry_id")
    confirm.add_argument(
        "--reason-code",
        action="append",
        default=[],
        metavar="CODE",
        help="Confirm only the flag with this reason code; repeat for several.",
    )
    confirm.add_argument(
        "--revision",
        type=_revision,
        required=True,
        help="The revision you read and confirm; refused once the entry moved past it.",
    )
    confirm.add_argument("--reason", help="Why it is still correct, recorded with it.")
    add_action_target_options(confirm)
    _add_local_store_options(confirm)

    edit = commands.add_parser(
        "edit",
        help="Publish a new revision of a kept knowledge entry.",
        description=(
            "Publish a new revision of a kept entry with new text, title, kind, basis or "
            "valid-until date, or with metadata keys set or removed (an application's check exemptions can read the "
            "kind and metadata; `cayu knowledge show` says whether the entry is exempt). "
            "--revision is the revision you read (`cayu knowledge show`): the edit applies "
            "only while the entry is still at it, and running the same edit again after it "
            "applied replays it. Every other field carries over. Flags on the old revision "
            "then read as settled. Needs full access, or writes a local store (--sqlite, "
            "--postgres) as local:<your user name>. Prints the result as JSON."
            " An edit the entry already has makes no new revision and touches no flag: it "
            "succeeds with changed false, and says so on stderr."
            " An edit that keeps the text, or gives the text the entry already has, is "
            "refused while the revision has an open flag, except "
            "that --valid-until or --remove-valid-until answers the flag for a passed date."
        ),
    )
    edit.add_argument("entry_id")
    text_source = edit.add_mutually_exclusive_group()
    text_source.add_argument(
        "text",
        nargs="?",
        help="The entry's new text, right after ENTRY_ID (before any option).",
    )
    text_source.add_argument(
        "--file",
        type=Path,
        metavar="PATH",
        help="Read the new text from this UTF-8 file; - reads standard input.",
    )
    edit.add_argument(
        "--revision", type=_revision, required=True, help="The revision you are editing."
    )
    edit.add_argument("--title", help="A new title.")
    edit.add_argument("--kind", help="A new kind, such as policy or faq.")
    edit.add_argument(
        "--metadata",
        action="append",
        default=[],
        type=_metadata_value,
        metavar="KEY=VALUE",
        help=(
            "Set this metadata key to this text; repeat for several. Keys Cayu writes "
            "(cayu:..., cayu_..., and who wrote the entry) can't be changed."
        ),
    )
    edit.add_argument(
        "--remove-metadata",
        action="append",
        default=[],
        metavar="KEY",
        help="Remove this metadata key; repeat for several.",
    )
    edit.add_argument(
        "--basis",
        action="append",
        nargs="+",
        default=[],
        metavar=("KIND REFERENCE", "FINGERPRINT"),
        help=(
            "Something the entry rests on, as `cayu knowledge add --basis` takes it; repeat "
            "for several. They replace all the sources the entry has now."
        ),
    )
    date = edit.add_mutually_exclusive_group()
    date.add_argument(
        "--valid-until",
        metavar="TIME",
        help=(
            "A new date until when the entry is expected to hold (ISO 8601 with a timezone). "
            "Without this the entry keeps the date it has, also with new text."
        ),
    )
    date.add_argument(
        "--remove-valid-until",
        action="store_true",
        help="Leave the entry without a date, so it is never out of date by one.",
    )
    add_action_target_options(edit, output_format="json")
    _add_local_store_options(edit)


def _add_local_store_options(parser: argparse.ArgumentParser) -> None:
    local = parser.add_argument_group("a local store, instead of an agent")
    local.add_argument("--sqlite", metavar="PATH", help="Write this SQLite database.")
    local.add_argument("--postgres", metavar="DSN", help="Write this Postgres database.")


def run_knowledge_flags(args: argparse.Namespace) -> int:
    if args.knowledge_command in {"confirm", "edit"}:
        return _run_mutation(args)
    return run_read_command(
        args, _run_read, error_code="KNOWLEDGE_FLAGS_FAILED", schema_version=SCHEMA_VERSION
    )


# Reads --------------------------------------------------------------------------------


class _FlagReader(Protocol):
    source: dict[str, Any]

    async def list_flags(self, args: argparse.Namespace) -> dict[str, Any]: ...

    async def summary(self, namespace: str | None) -> dict[str, Any]: ...

    async def show(
        self, entry_id: str, revision: int | None, reasons: list[str]
    ) -> dict[str, Any] | None: ...

    async def close(self) -> None: ...


class _StoreFlagReader:
    """Flags and entries read from one local database, read-only, seeing every entry."""

    def __init__(self, knowledge: Any, notices: Any, *, scope: Any, source: dict[str, Any]):
        self._knowledge = knowledge
        self._notices = notices
        self._scope = scope
        self.source = source

    async def _load(self, entry_id: str, revision: int | None):
        return await self._knowledge.get_entry(
            entry_id, revision=revision, access_scope=self._scope
        )

    async def list_flags(self, args: argparse.Namespace) -> dict[str, Any]:
        from cayu.cli.session import _redact_sensitive
        from cayu.knowledge._flag_views import list_reviewed_knowledge_flags

        return await list_reviewed_knowledge_flags(
            self._notices,
            self._load,
            entry_ids=args.entry or None,
            reasons=args.reason_code or None,
            namespace=_namespace(args.namespace),
            include_confirmed=args.include_confirmed,
            include_settled=args.include_settled,
            limit=args.limit,
            redact=_redact_sensitive,
        )

    async def summary(self, namespace: str | None) -> dict[str, Any]:
        from cayu.knowledge._flag_views import summarize_knowledge_flags

        return await summarize_knowledge_flags(self._notices, self._load, namespace=namespace)

    async def show(
        self, entry_id: str, revision: int | None, reasons: list[str]
    ) -> dict[str, Any] | None:
        from cayu.cli.session import _redact_sensitive
        from cayu.knowledge._flag_views import knowledge_flag_detail

        return await knowledge_flag_detail(
            self._notices,
            self._load,
            entry_id,
            revision=revision,
            reasons=reasons or None,
            redact=_redact_sensitive,
        )

    async def close(self) -> None:
        for store in (self._notices, self._knowledge):
            close = getattr(store, "close", None)
            if close is not None:
                await close()


class _ApiFlagReader:
    """Flags read through a Cayu server's knowledge flag routes."""

    def __init__(self, api: Any, *, source: dict[str, Any]) -> None:
        self._api = api
        self.source = source

    def _get(self, path: str, query: dict[str, Any] | None = None) -> Any:
        from cayu.cli._cloud_agent_api import CayuApiError, CayuApiNotFound
        from cayu.cli._knowledge_readers import _NO_KNOWLEDGE_STORE
        from cayu.knowledge._flag_views import NO_KNOWLEDGE_FLAGS

        try:
            body = self._api.get(path, query=query, resource="knowledge flags")
        except CayuApiNotFound as exc:
            if str(exc) == _NO_KNOWLEDGE_STORE:
                raise CayuApiError(
                    "unsupported", f"{self._api.description} has no knowledge store."
                ) from None
            if str(exc) == NO_KNOWLEDGE_FLAGS:
                raise CayuApiError(
                    "unsupported",
                    f"{self._api.description} keeps no knowledge flags: it has no notice store.",
                ) from None
            if str(exc) == "Not Found":
                raise CayuApiError(
                    "unsupported", f"{self._api.description} {_OLDER_CAYU}"
                ) from None
            raise
        if not isinstance(body, dict):
            raise _invalid(self._api)
        return body

    async def list_flags(self, args: argparse.Namespace) -> dict[str, Any]:
        query: dict[str, Any] = {"limit": str(args.limit)}
        namespace = _namespace(args.namespace)
        if namespace is not None:
            query["namespace"] = namespace
        if args.entry:
            query["entry_id"] = list(args.entry)
        if args.reason_code:
            query["reason"] = list(args.reason_code)
        if args.include_confirmed:
            query["include_confirmed"] = "true"
        if args.include_settled:
            query["include_settled"] = "true"
        body = self._get("/knowledge/flags", query)
        if not isinstance(body.get("flags"), list):
            raise _invalid(self._api)
        return body

    async def summary(self, namespace: str | None) -> dict[str, Any]:
        body = self._get(
            "/knowledge/flags/summary", None if namespace is None else {"namespace": namespace}
        )
        if type(body.get("open")) is not int:
            raise _invalid(self._api)
        return body

    async def show(
        self, entry_id: str, revision: int | None, reasons: list[str]
    ) -> dict[str, Any] | None:
        from cayu.cli._cloud_agent_api import CayuApiNotFound

        query: dict[str, Any] = {}
        if revision is not None:
            query["revision"] = str(revision)
        if reasons:
            query["reason"] = list(reasons)
        try:
            body = self._get(f"/knowledge/{quote(entry_id, safe='')}/flags", query or None)
        except CayuApiNotFound:
            return None
        if not isinstance(body.get("flags"), list) or not isinstance(body.get("revisions"), list):
            raise _invalid(self._api)
        return body

    async def close(self) -> None:
        self._api.close()


def _invalid(api: Any) -> Exception:
    from cayu.cli._cloud_agent_api import CayuApiError

    return CayuApiError("not_cayu", f"{api.description} returned an invalid knowledge flag answer.")


async def _open_reader(target: ReadTarget) -> _FlagReader:
    if target.store is not None:
        return await _open_store_reader(target)
    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        api = CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
        return _ApiFlagReader(api, source={"kind": "server", "url": target.server_url})
    assert target.application is not None
    from cayu.cli._cloud_agent_api import open_cloud_agent_api

    api = open_cloud_agent_api(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
        offers_wake_option=True,
    )
    return _ApiFlagReader(api, source={"kind": "cayu_cloud", "application": target.application})


async def _open_store_reader(target: ReadTarget) -> _StoreFlagReader:
    assert target.store is not None
    knowledge, notices, scope, source = await _open_local_stores(target.store, read_only=True)
    return _StoreFlagReader(knowledge, notices, scope=scope, source=source)


async def _open_local_stores(
    store_target: SessionStoreTarget, *, read_only: bool
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """The knowledge and notice stores in one local database, seeing every entry, with
    the scope they were opened in and the source to report."""

    from cayu.cli.store_targets import SessionStoreBackend
    from cayu.knowledge.scopes import KnowledgeAccessScope
    from cayu.storage import migrations as schema

    scope = KnowledgeAccessScope.privileged()
    if store_target.backend is SessionStoreBackend.SQLITE:
        path = store_target.sqlite_path
        if path is None:
            raise AssertionError("Resolved SQLite target has no path.")
        if not path.is_file():
            raise ValueError(f"No SQLite database exists at {path}.")
        from cayu.storage import SQLiteKnowledgeStore
        from cayu.storage.notices_sqlite import SQLiteNoticeStore

        knowledge = SQLiteKnowledgeStore(
            path, schema_mode=schema.SchemaMode.VALIDATE, access_scope=scope, read_only=read_only
        )
        try:
            notices = SQLiteNoticeStore(
                path, schema_mode=schema.SchemaMode.VALIDATE, read_only=read_only
            )
        except BaseException:
            await knowledge.close()
            raise
        return knowledge, notices, scope, {"kind": "sqlite", "path": str(path)}
    if store_target.postgres_dsn is None:
        raise AssertionError("Resolved Postgres target has no DSN.")
    from cayu.storage import PostgresKnowledgeStore
    from cayu.storage.notices_postgres import PostgresNoticeStore

    knowledge = PostgresKnowledgeStore(
        store_target.postgres_dsn,
        schema_mode=schema.SchemaMode.VALIDATE,
        read_only=read_only,
        access_scope=scope,
    )
    notices = PostgresNoticeStore(
        store_target.postgres_dsn, schema_mode=schema.SchemaMode.VALIDATE, read_only=read_only
    )
    return knowledge, notices, scope, {"kind": "postgres"}


async def _run_read(args: argparse.Namespace, target: ReadTarget) -> int:
    reader = await _open_reader(target)
    try:
        if args.flags_command == "list":
            return _print_list(args, reader.source, await reader.list_flags(args))
        if args.flags_command == "summary":
            return _print_summary(
                args, reader.source, await reader.summary(_namespace(args.namespace))
            )
        detail = await reader.show(args.entry_id, args.revision, list(args.reason_code))
        if detail is None:
            raise ValueError(f"Knowledge entry not found: {args.entry_id}")
        return _print_detail(args, reader.source, detail)
    finally:
        await reader.close()


def _payload(source: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "source": source, **body}


def _print_json(payload: dict[str, Any]) -> None:
    from cayu.cli.session import _redact_sensitive

    print(json.dumps(_redact_sensitive(payload), ensure_ascii=False, sort_keys=True))


def _print_list(args: argparse.Namespace, source: dict[str, Any], body: dict[str, Any]) -> int:
    if args.output_format == "json":
        _print_json(_payload(source, body))
        return 0
    rows = body.get("flags") or []
    if rows:
        print_table(
            ("entry_id", "revision", "reason", "state", "raised_at", "title"),
            [
                {
                    "entry_id": row.get("entry_id"),
                    "revision": row.get("revision"),
                    "reason": row.get("reason"),
                    "state": _state_label(row),
                    "raised_at": row.get("raised_at"),
                    "title": row.get("title"),
                }
                for row in rows
            ],
        )
    else:
        print(
            "No knowledge flags." if args.include_settled else "No knowledge flags need a person."
        )
    if body.get("truncated"):
        print("More flags exist than this listing shows; raise --limit or narrow the filters.")
    return 0


def _state_label(row: dict[str, Any]) -> str:
    state = str(row.get("state"))
    current = row.get("current_revision")
    if state == "edited" and current is not None:
        return f"edited (now r{current})"
    return state


def _print_summary(args: argparse.Namespace, source: dict[str, Any], body: dict[str, Any]) -> int:
    if args.output_format == "json":
        _print_json(_payload(source, body))
        return 0
    oldest = body.get("oldest_open_raised_at")
    rows = [
        {"field": "open", "value": body.get("open")},
        {
            "field": "oldest_open",
            "value": (
                None
                if oldest is None
                else f"{oldest} ({_age(body.get('oldest_open_age_seconds'))} ago)"
            ),
        },
        {"field": "confirmed", "value": body.get("confirmed")},
        {"field": "settled_unresolved", "value": body.get("settled_unresolved")},
    ]
    print_table(("field", "value"), rows)
    if body.get("complete") is False:
        print("More flags exist than one summary reads; the counts are a lower bound.")
    return 0


def _age(seconds: object) -> str:
    if type(seconds) is not int:
        return "?"
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if seconds >= size:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def _print_detail(args: argparse.Namespace, source: dict[str, Any], body: dict[str, Any]) -> int:
    from cayu.cli.session import _redact_sensitive

    if args.output_format == "json":
        _print_json(_payload(source, body))
        return 0
    body = _redact_sensitive(body)
    current = body.get("current_revision")
    print_table(
        ("field", "value"),
        [
            {"field": name, "value": body.get(key)}
            for name, key in (
                ("entry_id", "entry_id"),
                ("current_revision", "current_revision"),
                ("status", "entry_status"),
                ("namespace", "namespace"),
                ("title", "entry_title"),
            )
            if body.get(key) is not None
        ],
    )
    flags = body.get("flags") or []
    if not flags:
        print("\nNo flags on this entry.")
    for flag in flags:
        revision = flag.get("revision")
        print(f"\nFlag {flag.get('reason')} on revision {revision}: {_state_label(flag)}")
        check = flag.get("check") if isinstance(flag.get("check"), dict) else None
        evidence = flag.get("evidence") if isinstance(flag.get("evidence"), dict) else None
        details = [
            (
                "check",
                None
                if check is None
                else " ".join(str(part) for part in (check.get("id"), check.get("title")) if part),
            ),
            ("title", flag.get("title")),
            ("evidence_source", None if evidence is None else evidence.get("source")),
            ("evidence", None if evidence is None else evidence.get("summary")),
            ("severity", flag.get("severity")),
            ("raised_at", flag.get("raised_at")),
            ("confirmed_by", flag.get("confirmed_by")),
            ("confirmed_at", flag.get("confirmed_at")),
            ("confirmed_reason", flag.get("confirmed_reason")),
            ("resolved_at", flag.get("resolved_at")),
            ("inbox_item", flag.get("inbox_item")),
        ]
        print_table(
            ("field", "value"),
            [{"field": name, "value": value} for name, value in details if value is not None],
        )
        if flag.get("text"):
            print(terminal_safe(str(flag["text"]), keep_lines=True))
        _print_correction(flag.get("correction"))
        if current is None:
            print("The entry is gone; this flag is about a revision that no longer exists.")
        elif revision != current:
            print(
                f"This flag is about revision {revision}; the entry is now at revision "
                f"{current}, so the flag no longer applies to what search finds."
            )
    for view in body.get("revisions") or []:
        marks = [
            mark
            for mark, applies in (
                ("current", view.get("current")),
                ("flagged", any(flag.get("revision") == view.get("revision") for flag in flags)),
            )
            if applies
        ]
        label = f" ({', '.join(marks)})" if marks else ""
        print(f"\nRevision {view.get('revision')}{label}, {view.get('status') or 'unavailable'}")
        if view.get("text"):
            print(terminal_safe(str(view["text"]), keep_lines=True))
            if view.get("text_truncated"):
                print("[Text cut; `cayu knowledge show` prints the current revision whole.]")
        elif view.get("status") == "archived":
            print("[An archived revision retires the one before it.]")
        elif not view.get("available"):
            print("[This revision can't be read.]")
    return 0


def _print_correction(correction: object) -> None:
    """Where the correction a check proposed for a flag stands, and how to get to it."""

    if not isinstance(correction, dict):
        return
    found = cast("dict[str, Any]", correction)
    if found.get("state") == "applied":
        print(
            f"A check ({terminal_safe(str(found.get('check_id')))}) corrected it without "
            f"review: its correction is revision {terminal_safe(str(found.get('revision')))} "
            "of the entry. `cayu knowledge edit` changes it like any revision."
        )
        return
    if not isinstance(found.get("entry_id"), str):
        return
    entry_id = terminal_safe(found["entry_id"])
    state = found.get("state")
    if state == "pending":
        print(
            f"A check proposed a correction, {entry_id}, which waits for review: read it with "
            f"`cayu knowledge show {entry_id}`, then `cayu knowledge keep` it to replace this "
            "revision or `cayu knowledge drop` it to leave the flag as it is."
        )
    elif state == "kept":
        print(
            f"A check proposed a correction, {entry_id}, which was kept: it is the entry's "
            "next revision."
        )
        print("A person reviewed and kept it.")
    elif state == "dropped":
        print(
            f"A check proposed a correction, {entry_id}, which was dropped; it isn't proposed "
            "again for this revision."
        )


# Mutations ----------------------------------------------------------------------------


def _confirm_body(args: argparse.Namespace) -> dict[str, Any]:
    from cayu._validation import require_durable_nonblank
    from cayu.knowledge.flags import knowledge_flag_reason

    body: dict[str, Any] = {}
    if args.reason_code:
        body["reasons"] = [knowledge_flag_reason(code) for code in dict.fromkeys(args.reason_code)]
    if args.revision is not None:
        body["expected_revision"] = args.revision
    if args.reason is not None:
        body["reason"] = require_durable_nonblank(args.reason, "--reason")
    return body


def _edit_body(args: argparse.Namespace) -> dict[str, Any]:
    from cayu._validation import require_durable_clean_nonblank
    from cayu.cli._control_plane_actions import (
        knowledge_basis_items,
        knowledge_valid_until,
        read_knowledge_text,
    )
    from cayu.knowledge.records import MAX_KNOWLEDGE_BASIS_ITEMS

    body: dict[str, Any] = {"expected_revision": args.revision}
    if args.text is not None or args.file is not None:
        body["text"] = read_knowledge_text(args.file, args.text)
    for name in ("title", "kind"):
        value = getattr(args, name)
        if value is not None:
            body[name] = require_durable_clean_nonblank(value, f"--{name}")
    metadata: dict[str, str | None] = {}
    for key, value in args.metadata:
        if key in metadata:
            raise ValueError(f"--metadata names {key!r} twice.")
        metadata[key] = value
    for key in args.remove_metadata:
        key = require_durable_clean_nonblank(key, "--remove-metadata")
        if metadata.get(key) is not None:
            raise ValueError(f"--metadata and --remove-metadata both name {key!r}.")
        metadata[key] = None
    if metadata:
        body["metadata"] = metadata
    basis = knowledge_basis_items(args.basis)
    if basis:
        if len(basis) > MAX_KNOWLEDGE_BASIS_ITEMS:
            raise ValueError(
                f"--basis can be given at most {MAX_KNOWLEDGE_BASIS_ITEMS} times, not {len(basis)}."
            )
        body["basis"] = basis
    if args.valid_until is not None:
        body["valid_until"] = knowledge_valid_until(args.valid_until)
    elif args.remove_valid_until:
        body["remove_valid_until"] = True
    if len(body) == 1:
        raise ValueError(
            "Give what to change: the new text (or --file), --title, --kind, --metadata, "
            "--remove-metadata, --basis, --valid-until or --remove-valid-until."
        )
    return body


def _settle_locally(args: argparse.Namespace, body: dict[str, Any]) -> dict[str, Any]:
    """Confirm or edit on the local store ``--sqlite``/``--postgres`` names, by the rules
    the server's routes follow, as ``local:<user name>``."""

    import asyncio
    from datetime import datetime

    from cayu.cli.session import _redact_sensitive, _safe_error
    from cayu.cli.store_targets import resolve_session_store_target
    from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
    from cayu.knowledge._flag_settlement import (
        KnowledgeSettlementRefused,
        confirm_knowledge_entry,
        observed_basis,
        revise_knowledge_entry,
    )

    target = resolve_session_store_target(sqlite=args.sqlite, postgres=args.postgres)
    by = _local_person()

    async def settle() -> dict[str, Any]:
        knowledge, notices, scope, _ = await _open_local_stores(target, read_only=False)
        try:
            entry = await knowledge.get_entry(args.entry_id, access_scope=scope)
            if entry is None:
                raise KnowledgeSettlementRefused("not_found", "Knowledge entry not found.")
            if args.knowledge_command == "confirm":
                return await confirm_knowledge_entry(
                    knowledge,
                    notices,
                    notices,
                    entry,
                    by=by,
                    expected_revision=body["expected_revision"],
                    reasons=body.get("reasons"),
                    reason=body.get("reason"),
                    access_scope=scope,
                    redact=_redact_sensitive,
                )
            basis, valid_until = body.get("basis"), body.get("valid_until")
            return await revise_knowledge_entry(
                knowledge,
                entry,
                text=body.get("text"),
                title=body.get("title"),
                kind=body.get("kind"),
                metadata=body.get("metadata"),
                basis=None if basis is None else observed_basis(basis),
                valid_until=(None if valid_until is None else datetime.fromisoformat(valid_until)),
                remove_valid_until=body.get("remove_valid_until", False),
                expected_revision=body["expected_revision"],
                by=by,
                access_scope=scope,
                redact=_redact_sensitive,
                notices=notices,
                # No app here: the store is the writer, and a waiting session wakes when
                # a worker next reconciles its wakes.
                settle=cannot_tell_settlement(notices),
            )
        finally:
            await notices.close()
            await knowledge.close()

    try:
        return asyncio.run(settle())
    except (KnowledgeSettlementRefused, ValueError, TypeError, OSError):
        raise
    except Exception as exc:
        # A store's own failure: its message, without a DSN, and never a traceback.
        raise ValueError(_safe_error(str(exc), args.postgres)) from None


def _local_person() -> str:
    """Who a local confirmation or edit is recorded as, as `cayu inbox` records you."""

    import getpass

    try:
        return f"local:{getpass.getuser()}"
    except (KeyError, OSError):
        raise ValueError("Can't tell your user name to record the change as yours.") from None


def _checked_result(args: argparse.Namespace, result: Any, body: dict[str, Any]) -> dict[str, Any]:
    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli.session import _redact_sensitive

    invalid = CayuApiError("outcome_unknown", "The mutation returned an unusable receipt.")
    if (
        not isinstance(result, dict)
        or result.get("entry_id") != args.entry_id
        or type(result.get("revision")) is not int
        or result["revision"] < 1
        or type(result.get("replayed")) is not bool
    ):
        raise invalid
    if args.knowledge_command == "confirm" and (
        result.get("status") != "confirmed" or not isinstance(result.get("flags"), list)
    ):
        raise invalid
    if args.knowledge_command == "edit" and (
        type(result.get("previous_revision")) is not int
        or type(result.get("changed", True)) is not bool
        or not _edit_applied(body, result)
    ):
        raise invalid
    return _redact_sensitive(result)


def _edit_applied(body: dict[str, Any], result: dict[str, Any]) -> bool:
    """Whether the receipt shows the kind, metadata, basis and date the edit asked for, so a
    server that dropped one is never taken for one that applied it."""

    if "kind" in body and result.get("kind") != body["kind"]:
        return False
    if "valid_until" in body and not _same_time(result.get("valid_until"), body["valid_until"]):
        return False
    if "remove_valid_until" in body and result.get("valid_until", "") is not None:
        return False
    if "basis" in body:
        # Only how many: a reference may come back redacted.
        basis = result.get("basis")
        if not isinstance(basis, list) or len(basis) != len(body["basis"]):
            return False
    if "metadata" not in body:
        return True
    metadata, removed = result.get("metadata"), result.get("removed_metadata")
    if not isinstance(metadata, dict) or not isinstance(removed, list):
        return False
    # Whether each key is set or removed; a set value may come back redacted.
    return all(
        key in removed if value is None else key in metadata and key not in removed
        for key, value in body["metadata"].items()
    )


def _same_time(answered: object, sent: str) -> bool:
    """Whether both are one instant, however each writes it."""

    from datetime import datetime

    try:
        return datetime.fromisoformat(str(answered)) == datetime.fromisoformat(sent)
    except ValueError:
        return False


def _unchanged_note(entry_id: str, body: dict[str, Any]) -> str:
    """What a person reads when the entry already had the edit: the parts the edit sent."""

    parts = [name for name in ("text", "title", "kind", "metadata", "basis") if name in body]
    if "valid_until" in body:
        parts.append("valid-until date")
    if not parts:
        return f"No change: entry {entry_id} already has no date. No new revision was made."
    named = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    if "remove_valid_until" in body:
        named += " and no date"
    return f"No change: entry {entry_id} already has this {named}. No new revision was made."


def _run_mutation(args: argparse.Namespace) -> int:
    from cayu.cli._cloud_agent_api import CayuApiError
    from cayu.cli._control_plane_actions import _output_aliases_input, open_action_api
    from cayu.cli.session import _safe_error
    from cayu.knowledge._flag_settlement import KnowledgeSettlementRefused

    api = None
    try:
        # Before the destination is opened, which would empty an input it names.
        if _output_aliases_input(args):
            print("error: output must not refer to an input file.", file=sys.stderr)
            return 1
        with output_destination(args.output, database=getattr(args, "sqlite", None)):
            try:
                if args.knowledge_command == "confirm":
                    action, body = "confirm", _confirm_body(args)
                else:
                    action, body = "revise", _edit_body(args)
                if args.sqlite is not None or args.postgres is not None:
                    if args.server_url is not None or args.application is not None:
                        raise ValueError(
                            "--sqlite and --postgres write a local store; they can't be "
                            "combined with --server-url or --application."
                        )
                    payload = {
                        "schema_version": SCHEMA_VERSION,
                        "result": _checked_result(args, _settle_locally(args, body), body),
                    }
                else:
                    api = open_action_api(args)
                    path = f"/knowledge/{quote(args.entry_id, safe='')}/{action}"
                    try:
                        result = api.mutate(path, body, resource="knowledge")
                    except CayuApiError as exc:
                        if exc.status_code == 404 and exc.detail == "Not Found":
                            raise CayuApiError(
                                "unsupported", f"{api.description} {_OLDER_CAYU}"
                            ) from None
                        if _maybe_older_edit(exc, body):
                            older = (
                                _OLDER_DATE_EDIT
                                if not body.keys().isdisjoint(_DATE_EDIT_FIELDS)
                                else _OLDER_EDIT
                            )
                            detail = f"{exc.detail} {older}"
                            raise CayuApiError(
                                exc.category,
                                detail,
                                status_code=exc.status_code,
                                detail=detail,
                                code=exc.code,
                            ) from None
                        raise
                    payload = {
                        "schema_version": SCHEMA_VERSION,
                        "result": _checked_result(args, result, body),
                    }
                    try:
                        api.ensure_safe_output(payload)
                    except CayuApiError:
                        raise CayuApiError(
                            "outcome_unknown", "The mutation returned an unsafe receipt."
                        ) from None
                text = json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=None if args.output_format == "json" else 2,
                )
                print(
                    text if args.output_format == "json" else terminal_safe(text, keep_lines=True)
                )
                # An Agent older than unchanged edits sends no `changed`: it applied the edit.
                if action == "revise" and payload["result"].get("changed") is False:
                    print(terminal_safe(_unchanged_note(args.entry_id, body)), file=sys.stderr)
                return 0
            except (
                CayuApiError,
                KnowledgeSettlementRefused,
                ValueError,
                TypeError,
                OSError,
            ) as exc:
                error: dict[str, Any] = {}
                if isinstance(exc, KnowledgeSettlementRefused):
                    message = f"Refused ({exc.kind}): {exc}"
                    error = {"category": exc.kind}
                elif not isinstance(exc, CayuApiError):
                    message = _safe_error(str(exc), args.postgres)
                elif exc.category == "outcome_unknown":
                    message = (
                        "Mutation outcome is unknown; inspect the entry with `cayu knowledge "
                        "flags show` before retrying."
                    )
                else:
                    message = (
                        f"Server refused the request ({exc.category}, HTTP {exc.status_code})"
                        + (f": {exc.detail}" if exc.detail else ".")
                        + (f" ({exc.code})" if exc.code else "")
                    )
                    error = {
                        "category": exc.category,
                        "status_code": exc.status_code,
                        **({"detail": exc.detail} if exc.detail else {}),
                        **({"code": exc.code} if exc.code else {}),
                    }
                if args.output_format == "json":
                    print(
                        json.dumps(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "error": {"message": message, **error},
                            }
                        )
                    )
                else:
                    print(f"error: {terminal_safe(message)}", file=sys.stderr)
                return 1
    except OutputRefused as exc:
        print(f"error: could not write output: {exc}", file=sys.stderr)
        return 1
    except OSError:
        print(
            "error: could not write command output; inspect the entry before retrying.",
            file=sys.stderr,
        )
        return 1
    finally:
        if api is not None:
            api.close()


# What a Cayu server answers (422) for any request body its model refuses, naming no field
# (``invalid_request_detail`` in ``cayu.server.routes``).
_INVALID_BODY = "Invalid control-plane request."
# Fields an edit didn't always have.
_DATE_EDIT_FIELDS = ("basis", "valid_until", "remove_valid_until")
_ADDED_EDIT_FIELDS = ("kind", "metadata", *_DATE_EDIT_FIELDS)
_OLDER_EDIT = (
    "The agent may run a Cayu whose `cayu knowledge edit` needs new text and changes only "
    "the text and title; deploy it with a newer Cayu to change the kind or metadata."
)
_OLDER_DATE_EDIT = (
    "The agent may run a Cayu whose `cayu knowledge edit` can't change the basis or the "
    "valid-until date; deploy it with a newer Cayu to change them."
)


def _maybe_older_edit(exc: Any, body: dict[str, Any]) -> bool:
    """Whether a refused edit may have met a Cayu older than the fields it sends: one that
    refuses them, or that requires the text. Its refusal names no field, so this
    can't be certain; a newer Cayu answers the same for a body it refuses for another
    reason."""

    return (
        exc.status_code == 422
        and exc.detail == _INVALID_BODY
        and ("text" not in body or not body.keys().isdisjoint(_ADDED_EDIT_FIELDS))
    )


# Arguments ----------------------------------------------------------------------------


def _metadata_value(value: str) -> tuple[str, str]:
    key, separator, text = value.partition("=")
    if not separator or not key.strip() or key != key.strip():
        raise argparse.ArgumentTypeError("give KEY=VALUE, such as recheck=never")
    return key, text


def _namespace(value: str | None) -> str | None:
    return None if value is None else value.strip() or None


_limit = _bounded_int(MAX_LISTED_KNOWLEDGE_FLAGS)
