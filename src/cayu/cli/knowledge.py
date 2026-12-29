"""`cayu knowledge`: read, add and review knowledge entries, locally or on a Cayu Cloud Agent."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cayu.cli._knowledge_merges import merged_note_rows
from cayu.cli._knowledge_readers import MAX_KNOWLEDGE_PAGE
from cayu.cli._output import (
    add_output_options,
    note,
    print_table,
    terminal_safe,
)
from cayu.cli._read_targets import ReadTarget, add_read_target_options, run_read_command
from cayu.knowledge.records import KnowledgeStatus
from cayu.storage.knowledge_review import MAX_KNOWLEDGE_CLUSTER_ENTRIES as MAX_GROUPED_PROPOSALS

if TYPE_CHECKING:
    from cayu.cli._knowledge_readers import KnowledgeListRequest, KnowledgeReader

CLI_SCHEMA_VERSION = "1"
_PREVIEW_CHARS = 60
_LISTED_STATUSES = (KnowledgeStatus.ACTIVE, KnowledgeStatus.PENDING, KnowledgeStatus.ARCHIVED)


def add_knowledge_parser(subparsers: Any) -> None:
    """Register the ``cayu knowledge`` command group."""

    from cayu.storage.knowledge_review import (
        DEFAULT_KNOWLEDGE_CLUSTER_ENTRIES as DEFAULT_GROUPED_PROPOSALS,
    )

    knowledge = subparsers.add_parser(
        "knowledge",
        help=(
            "Inspect and add knowledge, keep or drop proposals, archive kept entries, and "
            "prune expired ones."
        ),
        description=(
            "Read knowledge entries from a local store (--sqlite, --postgres, or the "
            "project's store) or from a Cayu Cloud Agent (--application NAME). Start with "
            "`cayu knowledge list`."
        ),
    )
    commands = knowledge.add_subparsers(dest="knowledge_command", required=True)

    from cayu.cli._control_plane_actions import add_action_target_options

    for name, summary, detail in (
        (
            "keep",
            "Keep a pending knowledge proposal.",
            "Keep a pending knowledge proposal, so knowledge search finds it.",
        ),
        (
            "drop",
            "Drop a pending knowledge proposal.",
            "Drop a pending knowledge proposal: it's archived, never used.",
        ),
        (
            "archive",
            "Archive a kept knowledge entry, with the reason.",
            "Archive a kept (active) knowledge entry that is stale or wrong, so knowledge "
            "search no longer finds it. The archived entry records the reason and who "
            "archived it.",
        ),
    ):
        action = commands.add_parser(
            name,
            help=summary,
            description=(
                f"{detail} Inspect it first with `cayu knowledge show ENTRY_ID`. "
                "Mutations use the running agent's review permissions."
            ),
        )
        action.add_argument("entry_id")
        action.add_argument(
            "--operation-id",
            # Keep has always required one; drop and archive take one to make a retry safe.
            required=name == "keep",
            help=(
                "Retain this ID to retry the same operation: a retry replays it instead of "
                "reporting a conflict."
            ),
        )
        action.add_argument(
            "--reason",
            required=name == "archive",
            help=(
                "Why the entry is archived, recorded with it."
                if name == "archive"
                else f"Why you {name} it, recorded with the decision."
            ),
        )
        action.add_argument(
            "--revision",
            type=_revision,
            help=(
                f"{name.capitalize()} only if the entry is still at this revision (from "
                "`cayu knowledge show`)."
            ),
        )
        add_action_target_options(action)

    prune = commands.add_parser(
        "prune",
        help="Remove knowledge entries past their expiry, or count them with --dry-run.",
        description=(
            "Remove the knowledge entries whose expires_at has passed, from a running agent "
            "(--server-url) or a Cayu Cloud Agent (--application NAME). Search already hides "
            "them; pruning frees their storage. Only entries the agent's knowledge scope "
            "reaches are removed, and it needs full access. --dry-run prints how many it "
            "would remove and changes nothing."
        ),
    )
    mode = prune.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Count them; change nothing.")
    mode.add_argument("--apply", action="store_true", help="Remove them.")
    add_action_target_options(prune, output_format="json")

    add_parser = commands.add_parser(
        "add",
        help="Add a knowledge entry, kept or for review.",
        description=(
            "Add one knowledge entry to a running agent (--server-url) or a Cayu Cloud "
            "Agent (--application NAME), through the same store rules as the library. The "
            "entry is kept (active) at once, so knowledge search finds it; with --pending it "
            "is a proposal that someone else keeps or drops (`cayu knowledge keep`/`drop`), "
            "since whoever adds a proposal can't keep it too (a server without "
            "authentication refuses --pending for that reason). When the agent's knowledge "
            "scope pins knowledge to a conversation's labels (session_label_keys, such as "
            "`organization`), the entry must carry each one: pass --label organization=ID. "
            "Adding the same text, kind and labels again returns the entry it added "
            '("created": false). Prints the entry as one JSON document.'
        ),
    )
    text_source = add_parser.add_mutually_exclusive_group(required=True)
    text_source.add_argument("text", nargs="?", help="The entry's text.")
    text_source.add_argument(
        "--file",
        type=Path,
        metavar="PATH",
        help="Read the entry's text from this UTF-8 file; - reads standard input.",
    )
    add_parser.add_argument(
        "--kind", help="What the entry is, such as policy or faq (default: fact)."
    )
    add_parser.add_argument("--title", help="A short title, shown in lists.")
    add_parser.add_argument(
        "--namespace",
        help=(
            "The namespace to add to (default: the agent's review namespace, or its only "
            "allowed one)."
        ),
    )
    add_parser.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="A label on the entry, such as organization=ID; repeat for several.",
    )
    add_parser.add_argument("--source-uri", help="Where the text comes from, recorded with it.")
    add_parser.add_argument(
        "--basis",
        action="append",
        nargs="+",
        default=[],
        metavar=("KIND REFERENCE", "FINGERPRINT"),
        help=(
            "Something the entry rests on, so it can be rechecked: a kind (such as file, "
            "symbol or reference_row), a reference, and optionally the version seen (a "
            "commit, hash or updated-at value). Repeat for several, e.g. --basis file "
            "src/billing/invoice.py 3f2a9c1d."
            " Required when the agent's knowledge store requires a basis "
            "(KnowledgeBasisRequirement)."
        ),
    )
    add_parser.add_argument(
        "--valid-until",
        metavar="TIME",
        help=(
            "Until when the entry is expected to hold (ISO 8601 with a timezone). It isn't "
            "hidden after it; it is rechecked."
        ),
    )
    add_parser.add_argument(
        "--pending",
        action="store_true",
        help="Add it as a proposal for review instead of keeping it at once.",
    )
    add_action_target_options(add_parser, output_format="json")

    duplicates = commands.add_parser(
        "drop-duplicates",
        help="Drop pending proposals as duplicates of one entry, in one step.",
        description=(
            "Decide a cluster of similar proposals (from `cayu knowledge list --status "
            "pending --group`): keep one with --keep and drop the rest as its duplicates, "
            "or drop them all as duplicates of an entry already kept with --of. Each entry "
            "is kept or dropped on its own, recording the reviewer and its reason "
            '("Duplicate of ENTRY_ID." and --reason). Run the same command again to '
            "finish after a failure: decisions already made replay."
        ),
    )
    duplicates.add_argument("entry_ids", nargs="+", metavar="ENTRY_ID", help="Proposals to drop.")
    target = duplicates.add_mutually_exclusive_group(required=True)
    target.add_argument("--keep", metavar="ENTRY_ID", help="Keep this proposal first.")
    target.add_argument("--of", metavar="ENTRY_ID", help="The kept entry they duplicate.")
    duplicates.add_argument("--reason", help="Why, recorded with every decision.")
    duplicates.add_argument(
        "--operation-id",
        required=True,
        help="Retain this ID to retry: the same command replays decisions already made.",
    )
    add_action_target_options(duplicates)

    list_parser = commands.add_parser(
        "list",
        help="List knowledge entries.",
        description=(
            "List knowledge entries with a short preview: an entry's title, or the start "
            "of its text when it has none. `--json` gives both, as `title` and "
            "`text_preview` (the start of the text). `--full` adds each entry's whole "
            "text; `cayu knowledge show ENTRY_ID` prints one with its text, and "
            "`cayu knowledge export` writes every entry with its text."
        ),
    )
    list_parser.add_argument(
        "--status",
        choices=tuple(status.value for status in _LISTED_STATUSES),
        default=KnowledgeStatus.ACTIVE.value,
        help=(
            "Kept (active, the default), pending proposals, or archived entries (kept "
            "entries archived and proposals dropped; from an Agent, with full access)."
        ),
    )
    list_parser.add_argument(
        "--dropped",
        action="store_true",
        help="With --status archived: only the proposals a reviewer dropped.",
    )
    list_parser.add_argument("--namespace", help="Only entries in this namespace.")
    list_parser.add_argument(
        "--kind",
        action="append",
        default=[],
        help="Only entries of this kind; repeat for any of several kinds.",
    )
    list_parser.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Only entries with this label; repeat to require several.",
    )
    list_parser.add_argument(
        "--limit",
        type=_page_limit,
        default=50,
        help=f"Entries per page, 1-{MAX_KNOWLEDGE_PAGE} (default: 50).",
    )
    list_parser.add_argument("--cursor", help="Continue from a listing's next_cursor.")
    list_parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Add each entry's whole text, redacted as `show` redacts it, with what it rests "
            "on (basis, valid_until, last_confirmed_at) and expires_at. A page ends before "
            "the entry whose text would take it past 1 MiB. From an Agent, one whose text "
            "alone does is read from its detail route; a row whose text can't be read now "
            "(changed since it was listed) comes with text_omitted."
        ),
    )
    list_parser.add_argument(
        "--group",
        action="store_true",
        help=(
            "With --status pending: group similar proposals, each group with the kept "
            "entries it resembles, the groups with the most sources first. Reads up to "
            "--max-proposals; grouping only orders them."
        ),
    )
    list_parser.add_argument(
        "--max-proposals",
        type=_group_limit,
        default=DEFAULT_GROUPED_PROPOSALS,
        help=(
            f"With --group, how many proposals to read, 1-{MAX_GROUPED_PROPOSALS} "
            f"(default: {DEFAULT_GROUPED_PROPOSALS})."
        ),
    )
    add_read_target_options(list_parser)
    add_output_options(list_parser, formats=("table", "json", "jsonl"), default="table")

    export = commands.add_parser(
        "export",
        help="Write every knowledge entry with its whole text, as JSON Lines.",
        description=(
            "Write the entries `cayu knowledge list --full` lists, every page of them, one "
            "JSON document per line: id, revision, kind, title, labels, the whole text "
            "(redacted as `show` redacts it), timestamps, what it rests on (basis, "
            "valid_until, last_confirmed_at) and, for kept entries, lookups and "
            "last_used_at. It reads what `list` and `show` read, with the same access. It "
            "reads page by page, so an entry changed during the export may be missed. On a "
            "failure it prints a JSON error on stderr and exits 1, and the output is "
            "incomplete."
        ),
    )
    export.add_argument(
        "--status",
        choices=tuple(status.value for status in _LISTED_STATUSES),
        default=KnowledgeStatus.ACTIVE.value,
        help="Kept (active, the default), pending proposals, or archived entries.",
    )
    export.add_argument("--namespace", help="Only entries in this namespace.")
    export.add_argument(
        "--kind",
        action="append",
        default=[],
        help="Only entries of this kind; repeat for any of several kinds.",
    )
    export.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Only entries with this label; repeat to require several.",
    )
    add_read_target_options(export)
    add_output_options(export, formats=("jsonl",), default="jsonl")

    show_parser = commands.add_parser(
        "show",
        help="Show one knowledge entry with its text.",
        description=(
            "Show one knowledge entry, whatever its status, with its text and chunks, when it "
            "was last confirmed, and the open flags on its current revision (reason and when "
            "raised; `cayu knowledge flags show ENTRY_ID` shows them in full)."
            " last_confirmed_by says who or what made that confirmation: a person, the "
            "registered checks (with the ids of those that passed; model when an agent's "
            "recheck was one), or nothing when it was written with the revision or no one "
            "was named."
            " Through an agent, checks says whether its registered checks exempt a kept "
            "entry (on every trigger, or only at use) and which of them apply to its current "
            "revision; a local store has no application to ask, and says so."
        ),
    )
    show_parser.add_argument("entry_id")
    add_read_target_options(show_parser)
    add_output_options(show_parser, formats=("table", "json"), default="table")

    lookups = commands.add_parser(
        "lookups",
        help="Check the stored knowledge lookup counts.",
        description=(
            "Knowledge lists show each entry's lookups and last lookup time from counts "
            "the session store keeps beside its events. `cayu knowledge lookups check` "
            "recomputes every count from the retained knowledge.lookup events and lists "
            "any entry whose stored count differs; it exits 1 when one does."
        ),
    )
    lookup_commands = lookups.add_subparsers(dest="lookups_command", required=True)
    check_parser = lookup_commands.add_parser(
        "check",
        help="Recompute lookup counts from events and compare them with the stored ones.",
        description=(
            "Read a local session store (--sqlite, --postgres, or the project's store) "
            "read-only. Run it while the store isn't taking lookups, since a lookup "
            "recorded between the two reads shows up as a difference."
        ),
    )
    store_target = check_parser.add_mutually_exclusive_group()
    store_target.add_argument("--sqlite", metavar="PATH", help="Check this SQLite database.")
    store_target.add_argument("--postgres", metavar="DSN", help="Check this Postgres database.")
    check_parser.set_defaults(
        application=None,
        server_url=None,
        context=None,
        authorization_env="CAYU_API_AUTHORIZATION",
        timeout_seconds=30.0,
        wake_timeout_seconds=180.0,
    )
    add_output_options(check_parser, formats=("table", "json"), default="table")

    from cayu.cli._knowledge_changes import add_knowledge_change_parser
    from cayu.cli._knowledge_erasure import add_knowledge_delete_parser
    from cayu.cli._knowledge_flags import add_knowledge_flag_parsers
    from cayu.cli._knowledge_outcomes import add_knowledge_outcome_parsers

    add_knowledge_flag_parsers(commands)
    add_knowledge_outcome_parsers(commands)
    add_knowledge_change_parser(commands)
    add_knowledge_delete_parser(commands)


def run_knowledge(args: argparse.Namespace) -> int:
    if args.knowledge_command in {"flags", "confirm", "edit"}:
        from cayu.cli._knowledge_flags import run_knowledge_flags

        return run_knowledge_flags(args)
    if args.knowledge_command == "delete":
        from cayu.cli._knowledge_erasure import run_knowledge_delete

        return run_knowledge_delete(args)
    if args.knowledge_command == "outcomes":
        from cayu.cli._knowledge_outcomes import run_knowledge_outcomes

        return run_knowledge_outcomes(args)
    if args.knowledge_command == "changed":
        from cayu.cli._knowledge_changes import run_knowledge_changed

        return run_knowledge_changed(args)
    if args.knowledge_command == "drop-duplicates":
        from cayu.cli._knowledge_duplicates import run_drop_duplicates

        return run_drop_duplicates(args)
    if args.knowledge_command in {"add", "keep", "drop", "archive", "prune"}:
        from cayu.cli._control_plane_actions import run_action

        return run_action(args)
    return run_read_command(
        args,
        _run_knowledge_command,
        error_code="KNOWLEDGE_INSPECTION_FAILED",
        schema_version=CLI_SCHEMA_VERSION,
        # An export's output is entries only, so its error goes beside it.
        errors_on_stderr=args.knowledge_command == "export",
    )


async def _run_knowledge_command(args: argparse.Namespace, target: ReadTarget) -> int:
    if args.knowledge_command == "lookups":
        return await _check_lookups(args, target)
    reader = open_knowledge_reader(target)
    try:
        if args.knowledge_command == "list":
            return await _list_entries(args, reader)
        if args.knowledge_command == "export":
            return await _export_entries(args, reader)
        return await _show_entry(args, reader)
    finally:
        await reader.close()


def open_knowledge_reader(target: ReadTarget) -> KnowledgeReader:
    """The knowledge reader for a resolved ``--sqlite``/``--postgres``/``--application``."""

    from cayu.cli._knowledge_readers import ApiKnowledgeReader, open_store_knowledge_reader

    if target.server_url is not None:
        from cayu.cli._cloud_agent_api import CayuApi
        from cayu.cli.diagnostics import read_authorization

        api = CayuApi(
            target.server_url,
            authorization=read_authorization(target.authorization_env),
            timeout_seconds=target.timeout_seconds,
        )
        return ApiKnowledgeReader(api, source={"kind": "server", "url": target.server_url})
    if target.store is not None:
        return open_store_knowledge_reader(target.store)
    assert target.application is not None
    from cayu.cli._cloud_agent_api import open_cloud_agent_api

    api = open_cloud_agent_api(
        target.application,
        context=target.context,
        timeout_seconds=target.timeout_seconds,
        wake_timeout_seconds=target.wake_timeout_seconds,
        offers_wake_option=True,
    )
    return ApiKnowledgeReader(api, source={"kind": "cayu_cloud", "application": target.application})


def _list_request(args: argparse.Namespace, **page: Any) -> KnowledgeListRequest:
    from cayu.cli._knowledge_readers import KnowledgeListRequest
    from cayu.cli.session import _parse_labels

    namespace = None if args.namespace is None else args.namespace.strip() or None
    return KnowledgeListRequest(
        status=KnowledgeStatus(args.status),
        namespace=namespace,
        kinds=tuple(dict.fromkeys(kind.strip() for kind in args.kind if kind.strip())),
        labels=_parse_labels(args.label),
        dropped=getattr(args, "dropped", False),
        **page,
    )


async def _list_entries(args: argparse.Namespace, reader: KnowledgeReader) -> int:
    from cayu.cli.session import _redact_sensitive

    if args.dropped and args.status != KnowledgeStatus.ARCHIVED.value:
        raise ValueError("--dropped lists archived entries; add --status archived.")
    if args.group:
        if args.full:
            raise ValueError("--group lists previews; it takes no --full.")
        return await _list_clusters(args, reader)
    page = await reader.list_entries(
        _list_request(args, limit=args.limit, cursor=args.cursor, text=args.full)
    )
    payload = _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "status": args.status,
            "entries": page.entries,
            "next_cursor": page.next_cursor,
            "has_more": page.next_cursor is not None or page.truncated,
        }
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    elif args.output_format == "jsonl":
        for entry in payload["entries"]:
            print(json.dumps(entry, ensure_ascii=False, sort_keys=True))
    else:
        if payload["entries"] and args.full:
            _print_full(payload["entries"])
        elif payload["entries"]:
            print_table(
                ("entry_id", "kind", "namespace", "labels", "updated_at", "preview"),
                [_table_row(entry) for entry in payload["entries"]],
            )
        else:
            print(
                "No knowledge entries on this page."
                if page.next_cursor
                else "No knowledge entries."
            )
        if page.next_cursor is not None:
            print(f"More entries follow; add --cursor {terminal_safe(page.next_cursor)}")
        elif page.truncated:
            print("More entries exist than this page shows; narrow the filters.")
    return 0


def _print_full(entries: list[dict[str, Any]]) -> None:
    """Each entry's heading line, then its whole text."""

    for entry in entries:
        heading = " ".join(
            _display(entry.get(name)) for name in ("entry_id", "kind", "namespace", "labels")
        )
        title = entry.get("title")
        print(terminal_safe(f"== {heading}" + (f" | {title}" if title else "")))
        text = entry.get("text")
        if isinstance(text, str):
            print(terminal_safe(text, keep_lines=True))
        else:
            print(
                f"(text not available here; `cayu knowledge show {_display(entry.get('entry_id'))}`)"
            )
        print()


async def _export_entries(args: argparse.Namespace, reader: KnowledgeReader) -> int:
    from cayu.cli.session import _redact_sensitive

    """Every page of the listing, each entry with its text, one JSON line each."""

    cursor: str | None = None
    # Pages follow a cursor, so an entry edited during the export can come round again.
    written: set[str] = set()
    while True:
        page = await reader.list_entries(
            _list_request(args, limit=MAX_KNOWLEDGE_PAGE, cursor=cursor, text=True)
        )
        for entry in page.entries:
            if entry["entry_id"] in written:
                continue
            if not isinstance(entry.get("text"), str):
                # Changed since it was listed, or unreadable: an export never leaves text out.
                raise ValueError(
                    f"Couldn't read the text of knowledge entry {entry['entry_id']}; it may "
                    "have changed during the export. Run the export again."
                )
            written.add(entry["entry_id"])
            row = {key: value for key, value in entry.items() if key != "text_preview"}
            print(json.dumps(_redact_sensitive(row), ensure_ascii=False, sort_keys=True))
        sys.stdout.flush()
        if page.next_cursor is None:
            if page.truncated:
                raise ValueError(
                    "More entries exist than the export can reach; narrow the filters."
                )
            break
        cursor = page.next_cursor
    note(f"Exported {len(written)} knowledge entries.")
    return 0


async def _list_clusters(args: argparse.Namespace, reader: KnowledgeReader) -> int:
    from cayu.cli.session import _redact_sensitive

    if args.status != KnowledgeStatus.PENDING.value:
        raise ValueError("--group lists pending proposals: add --status pending.")
    if args.cursor is not None:
        raise ValueError("--group reads one bounded set of proposals; it takes no --cursor.")
    grouped = await reader.list_clusters(_list_request(args, limit=args.max_proposals))
    payload = _redact_sensitive(
        {"schema_version": CLI_SCHEMA_VERSION, "source": reader.source, **grouped}
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    if args.output_format == "jsonl":
        for cluster in payload["clusters"]:
            print(json.dumps(cluster, ensure_ascii=False, sort_keys=True))
        return 0
    rows = []
    for number, cluster in enumerate(payload["clusters"], start=1):
        for role, entries in (("proposal", cluster["members"]), ("kept", cluster["similar_kept"])):
            rows.extend(
                {
                    "group": number,
                    "role": role,
                    "sources": entry.get("sources"),
                    **_table_row(entry),
                }
                for entry in entries
            )
    if rows:
        print_table(("group", "role", "sources", "entry_id", "kind", "preview"), rows)
    else:
        print("No pending knowledge proposals.")
    if payload["truncated"]:
        print(
            "More proposals exist than were grouped; raise --max-proposals or narrow the filters."
        )
    return 0


async def _show_entry(args: argparse.Namespace, reader: KnowledgeReader) -> int:
    from cayu.cli.session import _redact_sensitive

    entry = await reader.load_entry(args.entry_id)
    if entry is None:
        raise ValueError(f"Knowledge entry not found: {args.entry_id}")
    checks = _check_standing(reader.source, entry)
    entry = {
        **{key: value for key, value in entry.items() if key != "checks"},
        **_source_fields(entry.get("metadata")),
    }
    # The open flags on the current revision; None where no flags are kept.
    flags = await reader.open_flags(args.entry_id)
    payload = _redact_sensitive(
        {
            "schema_version": CLI_SCHEMA_VERSION,
            "source": reader.source,
            "entry": entry,
            "open_flags": flags,
            "checks": checks,
        }
    )
    if args.output_format == "json":
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    entry = payload["entry"]
    fields = (
        "entry_id",
        "revision",
        "status",
        "namespace",
        "kind",
        "title",
        "labels",
        "visibility",
        "source_type",
        "source_id",
        "source_uri",
        "created_by",
        "created_at",
        "updated_at",
        "expires_at",
        "valid_until",
        "last_confirmed_at",
        "source_count",
    )
    rows = [
        {"field": name, "value": _display(entry.get(name))}
        for name in fields
        if entry.get(name) not in (None, {}, [])
    ]
    confirmer = entry.get("last_confirmed_by")
    if isinstance(confirmer, dict):
        rows.append({"field": "last_confirmed_by", "value": _confirmer_display(confirmer)})
    rows.extend(
        {
            "field": "corroborated_by",
            "value": " ".join(
                part
                for part in (
                    _display(source.get("session_id")),
                    _display(source.get("recorded_at")),
                    _display(source.get("reason")),
                )
                if part
            ),
        }
        for source in entry.get("corroborations") or ()
    )
    rows.extend(
        {
            "field": "rests_on",
            "value": " ".join(
                part
                for part in (
                    _display(item.get("kind")),
                    _display(item.get("reference")),
                    _display(item.get("fingerprint")),
                    _display(item.get("observed_at")),
                )
                if part
            ),
        }
        for item in entry.get("basis") or ()
        if isinstance(item, dict)
    )
    rows.extend(_confidence_rows(entry))
    rows.extend(_evidence_rows(entry))
    rows.extend(_review_rows(entry.get("metadata")))
    dropped = entry.get("dropped_before")
    if isinstance(dropped, dict):
        rows.extend(
            {"field": f"dropped_before_{name}", "value": _display(dropped.get(field))}
            for name, field in (("by", "decided_by"), ("at", "decided_at"), ("reason", "reason"))
            if isinstance(dropped.get(field), str)
        )
    rows.extend(_correction_rows(entry.get("metadata")))
    rows.extend(_applied_correction_rows(entry.get("metadata"), entry.get("revision")))
    flags = payload["open_flags"]
    if flags is not None:
        rows.append({"field": "open_flags", "value": str(len(flags))})
        rows.extend(
            {
                "field": "flag",
                "value": " ".join(
                    _display(part)
                    for part in (flag.get("reason"), flag.get("raised_at"), flag.get("title"))
                    if part
                ),
            }
            for flag in flags
        )
    rows.extend(_check_rows(payload["checks"]))
    print_table(("field", "value"), rows)
    text = entry.get("text")
    if isinstance(text, str) and text:
        print("\nText")
        print(terminal_safe(text, keep_lines=True))
    for heading, merged_text in merged_note_rows(entry.get("merges") or ()):
        print("\n" + terminal_safe(heading))
        if merged_text:
            print(terminal_safe(merged_text, keep_lines=True))
    chunks = entry.get("chunks")
    if isinstance(chunks, list) and len(chunks) > 1:
        print(f"\n{len(chunks)} chunks; --json prints each.")
    return 0


def _evidence_rows(entry: dict[str, Any]) -> list[dict[str, str]]:
    """What speaks for and against the entry, or why that isn't known."""

    if "evidence" not in entry:
        known = "unknown (the agent runs a Cayu that doesn't report it)"
    elif entry["evidence"] is None:
        known = "unknown (its store can't say)"
    else:
        known = "none"
    parts = ("source_type", "source_id", "source_uri", "source_revision", "created_at")
    return [
        {
            "field": f"{item.get('role')}_evidence",
            "value": " ".join(_display(item[part]) for part in parts if item.get(part)),
        }
        for item in entry.get("evidence") or ()
        if isinstance(item, dict)
    ] or [{"field": "evidence", "value": known}]


def _check_standing(source: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """Where the entry stands with the agent's registered checks, as its server decided,
    or why that isn't known here (``available`` false, with the ``reason``)."""

    if source.get("kind") in {"sqlite", "postgres"}:
        return {
            "available": False,
            "reason": (
                "A local store has no running application, so there are no registered "
                "checks to ask; show the entry through its agent (--server-url or "
                "--application) to see them."
            ),
        }
    if entry.get("status") != KnowledgeStatus.ACTIVE.value:
        return {"available": False, "reason": "Checks judge kept entries only."}
    standing = entry.get("checks")
    if not isinstance(standing, dict):
        return {
            "available": False,
            "reason": (
                "This agent runs a Cayu that doesn't report its checks; deploy it with a "
                "newer Cayu."
            ),
        }
    return {"available": True, **standing}


def _check_rows(checks: dict[str, Any]) -> list[dict[str, Any]]:
    """The entry's standing with the registered checks, as table rows."""

    if not checks.get("available"):
        return [{"field": "checks", "value": _display(checks.get("reason"))}]
    if not checks.get("registered"):
        return [{"field": "checks", "value": "The agent registers no knowledge checks."}]
    if checks.get("exempt"):
        standing = "exempt: no registered check runs on it"
    elif checks.get("exempt_at_use"):
        standing = "exempt at use only: checked on a schedule and on change"
    else:
        standing = "not exempt"
    rows = [{"field": "checks", "value": standing}]
    for check in checks.get("applying") or ():
        triggers = ", ".join(str(trigger) for trigger in check.get("triggers") or ())
        rows.append({"field": "check", "value": f"{_check_name(check)} ({triggers})"})
    rows.extend(
        {
            "field": "check",
            "value": f"{_check_name(check)} (couldn't say whether it applies; counts as applying)",
        }
        for check in checks.get("undecided") or ()
    )
    if len(rows) == 1:
        rows.append({"field": "check", "value": "none applies to this revision"})
    return rows


def _check_name(check: dict[str, Any]) -> str:
    return " ".join(_display(part) for part in (check.get("id"), check.get("title")) if part)


def _source_fields(metadata: object) -> dict[str, Any]:
    """The entry's source count and the sessions that corroborate it, from its metadata."""

    from cayu.knowledge.corroboration import knowledge_corroborations_in_metadata

    recorded = cast("dict[str, Any]", metadata) if isinstance(metadata, dict) else {}
    sources = knowledge_corroborations_in_metadata(recorded)
    return {
        "source_count": 1 + len(sources),
        "corroborations": [source.metadata_value() for source in sources],
    }


def _confidence_rows(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The entry's confidence, and the one its writer asked for when the evidence limited it."""

    from cayu.knowledge.evidence_confidence import KNOWLEDGE_CONFIDENCE_METADATA_KEY

    confidence = entry.get("confidence")
    if confidence is None:
        return []
    rows = [{"field": "confidence", "value": _display(confidence)}]
    metadata = entry.get("metadata")
    recorded = (
        cast("dict[str, Any]", metadata).get(KNOWLEDGE_CONFIDENCE_METADATA_KEY)
        if isinstance(metadata, dict)
        else None
    )
    if isinstance(recorded, dict):
        rows.append(
            {
                "field": "confidence_asked_for",
                "value": (
                    f"{_display(recorded.get('requested'))} (at most "
                    f"{_display(recorded.get('highest'))} when it was written; cited sources "
                    f"that counted: {_display(recorded.get('supporting'))} for, "
                    f"{_display(recorded.get('contradicting'))} against)"
                ),
            }
        )
    return rows


# Where an archived revision records the reviewed drop or archive that wrote it.
_REVIEW_METADATA = (("cayu:review_archive", "archived"), ("cayu:review_rejection", "dropped"))


def _review_rows(metadata: object) -> list[dict[str, Any]]:
    """Who archived or dropped the entry and why, as its archived revision records it."""

    if not isinstance(metadata, dict):
        return []
    recorded = cast("dict[str, Any]", metadata)
    for key, verb in _REVIEW_METADATA:
        decision = recorded.get(key)
        if not isinstance(decision, dict):
            continue
        return [
            {"field": f"{verb}_{name}", "value": _display(decision.get(field))}
            for name, field in (("by", "reviewer_identity"), ("reason", "reason"))
            if isinstance(decision.get(field), str)
        ]
    return []


def _correction_rows(metadata: object) -> list[dict[str, Any]]:
    """What a correction a knowledge check proposed corrects, and the check's evidence."""

    from cayu.knowledge._change_evidence import evidence_change_note
    from cayu.knowledge.corrections import (
        KNOWLEDGE_CORRECTION_METADATA_KEY,
        KNOWLEDGE_RETIREMENT,
    )

    if not isinstance(metadata, dict):
        return []
    recorded = cast("dict[str, Any]", metadata).get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return []
    recorded = cast("dict[str, Any]", recorded)
    evidence = recorded.get("evidence")
    evidence = cast("dict[str, Any]", evidence) if isinstance(evidence, dict) else {}
    # A model's correction (``flag_knowledge``) names its tool where a check names itself.
    by_model = recorded.get("proposed_by") == "model"
    by_application = recorded.get("proposed_by") == "application"
    return [
        {"field": name, "value": value}
        for name, value in (
            (
                "retires" if recorded.get("change") == KNOWLEDGE_RETIREMENT else "corrects",
                f"{_display(recorded.get('entry_id'))} revision {_display(recorded.get('revision'))}",
            ),
            ("correction_reason", _display(recorded.get("reason"))),
            (
                ("proposed_by", f"model ({_display(recorded.get('check_id'))})")
                if by_model
                else ("proposed_by", f"application ({_display(recorded.get('proposer'))})")
                if by_application
                else ("proposed_by_check", _display(recorded.get("check_id")))
            ),
            ("session" if by_model else "", _display(recorded.get("session_id"))),
            ("evidence_source", _display(evidence.get("source"))),
            ("evidence", _display(evidence.get("summary"))),
            (
                "evidence_change",
                evidence_change_note(
                    recorded, retires=recorded.get("change") == KNOWLEDGE_RETIREMENT
                ),
            ),
        )
        if name and value
    ]


def _applied_correction_rows(metadata: object, revision: object) -> list[dict[str, Any]]:
    """What a revision a check's correction published without review corrected."""

    from cayu.knowledge._change_evidence import evidence_change_note
    from cayu.knowledge._flag_settlement import KNOWLEDGE_EDIT_METADATA_KEY
    from cayu.knowledge.corrections import KNOWLEDGE_CORRECTION_AUTHOR_PREFIX

    edit = (
        cast("dict[str, Any]", metadata).get(KNOWLEDGE_EDIT_METADATA_KEY)
        if isinstance(metadata, dict)
        else None
    )
    record = edit.get("correction") if isinstance(edit, dict) else None
    if (
        not isinstance(edit, dict)
        or not isinstance(record, dict)
        or record.get("applied_by") not in ("check", "model")
        or type(revision) is not int
        or record.get("revision") != revision - 1
        or edit.get("edited_by") != f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{record.get('check_id')}"
    ):
        return []
    by_model = record.get("applied_by") == "model"
    return [
        {"field": name, "value": value}
        for name, value in (
            (
                ("corrected_by", f"model ({_display(record.get('check_id'))})")
                if by_model
                else ("corrected_by_check", _display(record.get("check_id")))
            ),
            ("corrects", f"revision {_display(record.get('revision'))}"),
            ("correction_reason", _display(record.get("reason"))),
            ("session" if by_model else "recheck_session", _display(record.get("session_id"))),
            ("evidence_change", evidence_change_note(record)),
        )
        if value
    ]


def _table_row(entry: dict[str, Any]) -> dict[str, Any]:
    preview = entry.get("title") or entry.get("text_preview") or ""
    preview = " ".join(str(preview).split())
    if len(preview) > _PREVIEW_CHARS:
        preview = preview[: _PREVIEW_CHARS - 1] + "…"
    return {
        "entry_id": entry.get("entry_id"),
        "kind": entry.get("kind"),
        "namespace": entry.get("namespace"),
        "labels": _display(entry.get("labels")) or None,
        "updated_at": entry.get("updated_at"),
        "preview": preview or None,
    }


def _display(value: object) -> str:
    if isinstance(value, dict):
        return ",".join(f"{key}={item}" for key, item in sorted(value.items()))
    return "" if value is None else str(value)


def _confirmer_display(confirmer: dict[str, Any]) -> str:
    """``identity (type)``, then the checks that found the revision still correct."""

    shown = f"{_display(confirmer.get('identity'))} ({_display(confirmer.get('type'))})"
    checks = confirmer.get("checks") or []
    return f"{shown}: {', '.join(map(str, checks))}" if checks else shown


def _revision(value: str) -> int:
    try:
        revision = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None
    if revision < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return revision


def _bounded_int(maximum: int) -> Callable[[str], int]:
    """An argparse type for an integer from 1 to ``maximum``."""

    def parse(value: str) -> int:
        try:
            limit = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError("must be an integer") from None
        if not 1 <= limit <= maximum:
            raise argparse.ArgumentTypeError(f"must be between 1 and {maximum}")
        return limit

    return parse


_page_limit = _bounded_int(MAX_KNOWLEDGE_PAGE)
_group_limit = _bounded_int(MAX_GROUPED_PROPOSALS)


async def _check_lookups(args: argparse.Namespace, target: ReadTarget) -> int:
    from cayu.cli._task_readers import _session_store
    from cayu.sessions.knowledge_usage import check_knowledge_lookup_totals

    if target.store is None:
        raise ValueError("Lookup counts are checked in a local store: pass --sqlite or --postgres.")
    store = _session_store(target.store)
    close = getattr(store, "close", None)
    try:
        check = await check_knowledge_lookup_totals(store)
    finally:
        if close is not None:
            await close()

    def total(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        return {
            "lookups": value.lookups,
            "sessions": value.sessions,
            "last_lookup_at": value.last_lookup_at.isoformat(),
        }

    rows = [
        {
            "namespace": mismatch.namespace,
            "entry_id": mismatch.entry_id,
            "stored": total(mismatch.stored),
            "recomputed": total(mismatch.recomputed),
        }
        for mismatch in check.mismatches
    ]
    if args.output_format == "json":
        print(
            json.dumps(
                {
                    "schema_version": CLI_SCHEMA_VERSION,
                    "entries_stored": check.entries_stored,
                    "matches": not rows,
                    "mismatches": rows,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    elif rows:
        print_table(
            ("namespace", "entry", "stored", "recomputed"),
            [
                {
                    "namespace": row["namespace"],
                    "entry": row["entry_id"],
                    "stored": _lookup_cell(row["stored"]),
                    "recomputed": _lookup_cell(row["recomputed"]),
                }
                for row in rows
            ],
        )
    else:
        print(f"Lookup counts match the events for {check.entries_stored} entries.")
    return 1 if rows else 0


def _lookup_cell(value: Any) -> str:
    if value is None:
        return "-"
    return f"{value['lookups']} in {value['sessions']} sessions, last {value['last_lookup_at']}"
